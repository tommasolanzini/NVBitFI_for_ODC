#!/usr/bin/env python3
# Markdown report of the final v2 analysis (scripts/v2_final.sh, 2026-12-03). No GPU.
#
#   ~/thesis/venv-ml/bin/python ml/blackwell/final_v2_report.py [date] -> ml/blackwell/reports/final-v2-<date>.md
#                                                            + final-v2-<date>.json (the tables)
# Inputs (ml/blackwell/reports, ml/data):
#   stage1_v2_{pre,final}_allruns.parquet       coverage: pre = pilot + full, final = + top-up
#   train-v2-{pre,final}-<date>.json            stage 1, site split, SHAP (A+xid+v2, final)
#   train-v2-interim-2026-11-30.json            interim stage 1 (same data as pre)
#   quantify-v2-pilot-{pre,final}-<v>-<date>.json   v2 quantification, site as stratum
#   quantify-v2-final-v1-cal150-<date>.json     v1 A+xid, same calibration cap
#   quantify-v2-pilot-interim-<v>-2026-11-30.json   interim v2 (SDC only, draw weights)
#
# Realistic configuration everywhere: split by site, physical proportions with the site
# (bit x time) weights, "site|physical|sites"; intervals: full bootstrap ("full|<method>").

import datetime, json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ML = os.path.dirname(HERE)  # ml/
sys.path.insert(0, ML)  # paths
import paths as P  # noqa: E402
REP = P.REPORTS
DATA = P.DATA
INTERIM = "2026-11-30"
CFG = "site|physical|sites"
METHODS = ("PACC", "EM")
VARIANTS = ("A+xid", "B2+xid", "A+xid+v2", "B2+xid+v2")
FAMILIES = [("final", "final output"), ("stage", "stages"), ("first_wrong_stage", "stages"), ("cnt", "counters"), ("abft", "ABFT"),
	("inputs", "inputs"), ("const", "constants"), ("canary", "canaries"), ("pass2", "second pass"),
	("persist", "persistence"), ("crash_in_rerun", "persistence")]
USELESS = 0.005 # share of the total mean |SHAP| below which a feature "does nothing", in both subsets


def jload(name):
	p = os.path.join(REP, name)
	return json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else None


def family(f):
	s = f[len("f_v2_"):]
	for p, name in FAMILIES:
		if s.startswith(p):
			return name
	return "other"


def f3(x):
	return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else "%.3f" % x


def table(head, rows):
	out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
	out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
	return "\n".join(out)


# ---------------------------------------------------------------- 2. coverage

def coverage(tag):
	a = pd.read_parquet(os.path.join(DATA, "stage1_v2_%s_allruns.parquet" % tag))
	r = a[(a.meta_injector == "reg") & (a.meta_valid == 1) & (a.meta_stratum != "")]
	out = {}
	for (app, st), g in r.groupby(["meta_app", "meta_stratum"]):
		site = g.groupby("meta_site").agg(m=("meta_site_runs", "first"), W=("meta_site_W", "first"))
		Wtot = float(g.meta_stratum_W.iloc[0])
		lw, sdc = g.meta_ss_live_weight.to_numpy(float), (g.meta_outcome_class_for_rates == "sdc").to_numpy()
		crash = g.meta_outcome_class_for_rates.isin(["crash", "timeout"]).to_numpy()
		ess = lambda w: float(w.sum() ** 2 / (w ** 2).sum()) if (w ** 2).sum() > 0 else 0.0
		out["%s|%s" % (app, st)] = {"runs": int(len(g)), "sites_sampled": int(len(site)),
			"w20": float(site.W[site.m >= 20].sum() / Wtot) if Wtot else np.nan,
			"w5": float(site.W[site.m >= 5].sum() / Wtot) if Wtot else np.nan,
			"w_sampled": float(site.W.sum() / Wtot) if Wtot else np.nan,
			"ess": ess(lw), "ess_sdc": ess(lw[sdc]), "ess_crash": ess(lw[crash]),
			"liveness": st != "addr"}
	return out


# ---------------------------------------------------------------- 4. quantification

def quant_summary(R, oc, methods=METHODS):
	"""Mean over the cells of the outcome: TV, group TV, coverage and width (full bootstrap),
	per-class and per-group absolute errors averaged over the cells that have them."""
	if R is None:
		return None
	cells = {k: c for k, c in R["cells"].items() if k.endswith("|" + oc) and CFG in c.get("configs", {})}
	if not cells:
		return None
	s = {"cells": len(cells)}
	for m in methods:
		s[m] = {"tv": float(np.mean([c["configs"][CFG][m]["tv"][0] for c in cells.values()])),
			"group_tv": float(np.mean([c["configs"][CFG][m]["group_tv"][0] for c in cells.values()]))}
		cov = [R["coverage"][k]["full|" + m] for k in cells if k in R.get("coverage", {})]
		s[m]["coverage"] = float(np.mean([x["coverage"] for x in cov])) if cov else None
		s[m]["width"] = float(np.mean([x["mean_width"] for x in cov])) if cov else None
		pc, pg, pcov = {}, {}, {}
		for k, c in cells.items():
			x = c["configs"][CFG][m]
			for cl, v in x["per_class"].items():
				pc.setdefault(cl, []).append(v[0])
			for gr, v in x["per_group"].items():
				pg.setdefault(gr, []).append(v[0])
			if k in R.get("coverage", {}):
				for cl, v in zip(c["support"], R["coverage"][k]["full|" + m]["per_class"]):
					pcov.setdefault(cl, []).append(v)
		s[m]["per_class"] = {cl: (float(np.mean(v)), len(v)) for cl, v in pc.items()}
		s[m]["per_group"] = {gr: (float(np.mean(v)), len(v)) for gr, v in pg.items()}
		s[m]["per_class_coverage"] = {cl: float(np.mean(v)) for cl, v in pcov.items()}
	return s


def cell_rows(R, oc):
	rows = []
	for k in sorted(k for k in R["cells"] if k.endswith("|" + oc)):
		c = R["cells"][k]
		if CFG not in c.get("configs", {}):
			rows.append([k.split("|")[0], len(c["support"]), sum(c["rows"].values()), "skipped"] + [""] * 6)
			continue
		x, cv = c["configs"][CFG], R["coverage"].get(k, {})
		rows.append([k.split("|")[0], len(c["support"]), sum(c["rows"].values()),
			"%s [%s, %s]" % tuple(f3(v) for v in x["EM"]["tv"]), f3(x["PACC"]["tv"][0]),
			f3(x["EM"]["group_tv"][0]), f3(cv.get("full|EM", {}).get("coverage")), f3(cv.get("full|EM", {}).get("mean_width")),
			f3(cv.get("full|PACC", {}).get("coverage")), f3(cv.get("full|PACC", {}).get("mean_width"))])
	return rows


# ---------------------------------------------------------------- 5. SHAP

def shap_v2(W, d):
	"""W: ml/blackwell/shap_v2_within.py output. Shares of the total over all the features, ranks."""
	if W is None:
		return None
	out = {}
	for sub in ("sdc", "crash"):
		x = W["subsets"][sub]
		o = {"rows": x["rows"], "n_features": len(x["within"]), "visible_rows": int((d.f_out_sdc == (1 if sub == "sdc" else 0)).sum())}
		for kind in ("within", "plain"):
			tot = sum(x[kind].values())
			order = sorted(x[kind], key=lambda f: -x[kind][f])
			o[kind] = {f: (x[kind][f] / tot, order.index(f) + 1) for f in x[kind] if f.startswith("f_v2_")}
			o["share_v2_" + kind] = sum(v for v, _ in o[kind].values())
			fam = {}
			for f, (v, _) in o[kind].items():
				fam[family(f)] = fam.get(family(f), 0.0) + v
			o["families_" + kind] = fam
		inf = informative(d, sub)
		inf["f_v2_abft_available"] = False # the workload, not the fault
		o["share_v2_within_informative"] = sum(v for f, (v, _) in o["within"].items() if inf.get(f))
		o["families_within_informative"] = {}
		for f, (v, _) in o["within"].items():
			if inf.get(f):
				o["families_within_informative"][family(f)] = o["families_within_informative"].get(family(f), 0.0) + v
		o["per_class_top_v2"] = x["per_class_top_v2"]
		out[sub] = o
	stats = {}
	for f in [c for c in d.columns if c.startswith("f_v2_")]:
		x = d[f]
		sdc = d.f_out_sdc == 1
		stats[f] = {"defined_sdc": float(x[sdc].notna().mean()), "defined_crash": float(x[~sdc].notna().mean()),
			"nonzero_sdc": float((x[sdc].fillna(0) != 0).mean()), "nonzero_crash": float((x[~sdc].fillna(0) != 0).mean()),
			"minority_sdc": minority(x[sdc]), "minority_crash": minority(x[~sdc])}
	out["data"] = stats
	return out


MIN_MINORITY, MIN_MINORITY_SHARE = 20, 0.005


def minority(x):
	"""Rows of the second most frequent value, NaN counted as a value."""
	v = x.astype(float).fillna(-1e300).value_counts()
	return int(v.iloc[1]) if len(v) > 1 else 0


def informative(d, sub):
	"""A signature can tell classes apart inside the subset only if it takes two values there
	(missing counted as one) on enough rows; otherwise its within-subset SHAP is credit moved
	around by the interactions of the trees, not information of that signature."""
	x = d[d.f_out_sdc == (1 if sub == "sdc" else 0)]
	return {f: minority(x[f]) >= max(MIN_MINORITY, MIN_MINORITY_SHARE * len(x)) for f in x.columns if f.startswith("f_v2_")}


def verdict(f, S):
	x = S["data"][f]
	if f == "f_v2_abft_available":
		return "workload property (defined only on the ABFT kernels, = fw_*)", "not a signature"
	inf = {s: x["minority_" + s] >= max(MIN_MINORITY, MIN_MINORITY_SHARE * S[s]["visible_rows"]) for s in ("sdc", "crash")}
	use = [s for s in ("sdc", "crash") if inf[s] and S[s]["within"][f][0] >= USELESS]
	if not inf["sdc"] and not inf["crash"]:
		return "constant in the FI data (minority value on %d SDC / %d crash rows)" % (x["minority_sdc"], x["minority_crash"]), "no data"
	if use:
		return " + ".join(u.upper() for u in use), "yes"
	if x["nonzero_sdc"] > 0.5 or x["nonzero_crash"] > 0.5:
		return "varies, but redundant with other features", "no"
	return "varies on few rows, no effect", "no"


def oof_metrics(tag, v, sel):
	from sklearn.metrics import accuracy_score, f1_score
	p = os.path.join(REP, "oof_v2-%s_%s.parquet" % (tag, v))
	if not os.path.isfile(p):
		return None
	o = pd.read_parquet(p)
	if sel == "pre":
		o = o[o.meta_campaign != "topup-v2"]
	elif sel == "topup":
		o = o[o.meta_campaign == "topup-v2"]
	cl = [c[2:] for c in o.columns if c.startswith("p_")]
	pred = np.array(cl)[o[["p_" + c for c in cl]].to_numpy().argmax(1)]
	out = {}
	for s, m in (("sdc", (o.f_out_sdc == 1).to_numpy()), ("crash", (o.f_out_sdc == 0).to_numpy())):
		y, pr, w = o.label.to_numpy()[m], pred[m], o.meta_ss_live_weight.fillna(1).to_numpy()[m]
		lab = sorted(set(y))
		out[s] = {"n": int(m.sum()), "f1": float(f1_score(y, pr, labels=lab, average="macro", zero_division=0)), "acc": float(accuracy_score(y, pr)),
			"wf1": float(f1_score(y, pr, labels=lab, average="macro", sample_weight=w, zero_division=0))}
	return out


# ---------------------------------------------------------------- main

def main():
	date = sys.argv[1] if len(sys.argv) > 1 else datetime.date.today().isoformat()
	J = {"date": date}
	md = []
	T = {t: jload("train-v2-%s-%s.json" % (t, date)) for t in ("pre", "final")}
	T["interim"] = jload("train-v2-interim-%s.json" % INTERIM)
	Q = {(t, v): jload("quantify-v2-pilot-%s-%s-%s.json" % (t, v, date)) for t in ("pre", "final") for v in ("A_xid", "A_xid_v2")}
	Q[("interim", "A_xid")] = jload("quantify-v2-pilot-interim-A_xid-%s.json" % INTERIM)
	Q[("interim", "A_xid_v2")] = jload("quantify-v2-pilot-interim-A_xid_v2-%s.json" % INTERIM)
	V1 = jload("quantify-v2-final-v1-cal150-%s.json" % date)
	meta = {t: json.load(open(os.path.join(DATA, "stage1_v2_%s.json" % t), encoding="utf-8")) for t in ("pre", "final")}
	allr = {t: pd.read_parquet(os.path.join(DATA, "stage1_v2_%s_allruns.parquet" % t)) for t in ("pre", "final")}
	cov = {t: coverage(t) for t in ("pre", "final")}
	J["coverage"] = cov

	# ---------------- summary
	def mean_cov(t, key, live_only=True):
		v = [x[key] for x in cov[t].values() if x["liveness"] or not live_only]
		return float(np.nanmean(v))

	def stage1(t, v, sub, m):
		x = T.get(t)
		return x["variants"][v]["subsets"][sub][m] if x and v in x["variants"] else None

	def qs(t, v, oc, m, key):
		s = quant_summary(Q.get((t, v)), oc)
		return s[m][key] if s else None

	def q1(oc, m, key):
		s = quant_summary(V1, oc)
		return s[m][key] if s else None

	cols = ["v1 A+xid", "v2 A+xid pre", "v2 A+xid final", "v2 A+xid+v2 pre", "v2 A+xid+v2 final"]
	srcs = [(None, None), ("pre", "A_xid"), ("final", "A_xid"), ("pre", "A_xid_v2"), ("final", "A_xid_v2")]
	vmap = {"A_xid": "A+xid", "A_xid_v2": "A+xid+v2"}
	summ = []
	for oc, sub in (("sdc", "sdc"), ("crash", "crash_timeout")):
		for lab, m in (("stage 1 macro-F1", "macro_f1"), ("stage 1 accuracy", "accuracy")):
			summ.append(["%s %s" % (oc.upper(), lab), "–"] + [f3(stage1(t, vmap[v], sub, m)) for t, v in srcs[1:]])
		for meth in METHODS:
			for lab, key in (("TV", "tv"), ("group TV", "group_tv"), ("coverage 95%", "coverage"), ("CI width", "width")):
				summ.append(["%s %s %s" % (oc.upper(), meth, lab), f3(q1(oc, meth, key))] + [f3(qs(t, v, oc, meth, key)) for t, v in srcs[1:]])
	cov_rows = [["weight share on sites >= 20 runs (mean over register cells)", f3(mean_cov("pre", "w20")), f3(mean_cov("final", "w20"))],
		["weight share on sites >= 5 runs", f3(mean_cov("pre", "w5")), f3(mean_cov("final", "w5"))],
		["Kish ESS, all valid runs (median over cells)", "%.0f" % np.median([x["ess"] for x in cov["pre"].values()]),
			"%.0f" % np.median([x["ess"] for x in cov["final"].values()])]]
	J["summary"] = {"columns": cols, "rows": summ}

	md.append("# Final v2 analysis: pilot + full campaign + register top-up (%s)\n" % date)
	md.append("CPU only, `scripts/v2_final.sh`. **pre** = pilot + full campaign (the data of the interim analysis "
		"of %s), **final** = pre + register top-up (27,205 runs, 53 cells). Both are weighted the same way: the site "
		"is the stratum, the weight of a run is (W_p / W) / (m_p / M), where W_p is the live bit x time of the site "
		"and m_p is the number of valid runs on that site across all the campaigns (`meta_ss_live_weight`). "
		"The per-instance version is (n_p / N) / (m_p / M) (`meta_ss_weight`). "
		"Before / after therefore isolates the top-up, not the change of weights. v1 is the v1 dataset, unchanged. "
		"Every quantification is capped at 150 calibration runs per class (`QV2_CAL_CAP=150`), as in the interim analysis.\n" % INTERIM)
	md.append("## Data\n")
	rows = []
	for t in ("pre", "final"):
		a = allr[t]
		rows.append([t, " + ".join("%s %d" % (c, n) for c, n in a.groupby("meta_campaign").size().items()), len(a), int((a.meta_valid == 1).sum()),
			meta[t]["rows"], int((a.meta_outcome_class_for_rates == "sdc").sum()), int(a.meta_outcome_class_for_rates.isin(["crash", "timeout"]).sum())])
	md.append(table(["dataset", "runs per campaign", "runs", "valid", "visible rows", "SDC", "crash + timeout"], rows) + "\n")

	md.append("## Summary\n")
	md.append("Realistic configuration: site split, physical proportions with site (bit x time) weights, full bootstrap "
		"(events, calibration runs and sites resampled together). Values are means over the cells. Stage 1 is the "
		"site-split out-of-fold macro-F1 and accuracy over the visible rows of the outcome.\n")
	md.append(table(["register cells", "pre", "final"], cov_rows) + "\n")
	md.append(table([""] + cols, summ) + "\n")

	# ---------------- 2. coverage
	md.append("## 1. Weighted coverage before and after the top-up\n")
	md.append("For each register cell (workload x stratum, valid runs): the share of the stratum's live bit x time (W, "
		"all its sites, sampled or not) carried by sites with >= 20 and >= 5 valid runs, the share on sampled sites, "
		"and the Kish effective sample size (sum w)^2 / sum w^2 of the site weights over all valid runs and over the "
		"SDC and crash runs. addr has no liveness, so its W is the dynamic instances.\n")
	rows = []
	keys = sorted(set(cov["pre"]) | set(cov["final"]))
	for k in keys:
		p, f = cov["pre"].get(k, {}), cov["final"].get(k, {})
		g = lambda x, n, fmt="%.2f": (fmt % x[n]) if n in x and not np.isnan(x[n]) else "–"
		rows.append(k.split("|") + [g(p, "runs", "%d"), g(f, "runs", "%d"), g(p, "w20") + " → " + g(f, "w20"), g(p, "w5") + " → " + g(f, "w5"),
			g(p, "w_sampled") + " → " + g(f, "w_sampled"), g(p, "ess", "%.0f") + " → " + g(f, "ess", "%.0f"),
			g(p, "ess_sdc", "%.0f") + " → " + g(f, "ess_sdc", "%.0f"), g(p, "ess_crash", "%.0f") + " → " + g(f, "ess_crash", "%.0f")])
	md.append(table(["workload", "class", "runs pre", "runs final", "W on >=20", "W on >=5", "W sampled", "ESS", "ESS SDC", "ESS crash"], rows) + "\n")
	by_cls = {}
	for t in ("pre", "final"):
		for k, x in cov[t].items():
			by_cls.setdefault(k.split("|")[1], {}).setdefault(t, []).append(x)
	rows = [[c, len(v.get("final", [])), f3(np.mean([x["w20"] for x in v.get("pre", [])])) + " → " + f3(np.mean([x["w20"] for x in v["final"]])),
		"%.0f → %.0f" % (np.sum([x["ess"] for x in v.get("pre", [])]), np.sum([x["ess"] for x in v["final"]]))] for c, v in sorted(by_cls.items())]
	md.append("Per class (mean over workloads of the W share, sum of the ESS):\n")
	md.append(table(["class", "workloads", "W on >= 20 runs", "ESS (sum)"], rows) + "\n")

	# ---------------- 3. stage 1
	md.append("## 2. Stage 1, site split\n")
	md.append("StratifiedGroupKFold by site, same folds, seed and parameters as `train_v2.py`. *interim* is the "
		"report of %s, *pre* the same data rebuilt now (it should match), *final* with the top-up.\n" % INTERIM)
	rows = []
	for v in VARIANTS:
		r = [v]
		for sub in ("sdc", "crash_timeout"):
			for m in ("macro_f1", "accuracy"):
				r.append(" / ".join(f3(stage1(t, v, sub, m)) for t in ("interim", "pre", "final")))
		rows.append(r)
	md.append(table(["variant", "SDC macro-F1", "SDC accuracy", "crash macro-F1", "crash accuracy"], rows) + "\n")
	md.append("Values are interim / pre / final.\n")
	rows, J["stage1_common_rows"] = [], {}
	for v in ("A_xid", "A_xid_v2"):
		for name, tag, sel in (("pre model, all rows", "pre", None), ("final model, all rows", "final", None),
				("final model, pre rows", "final", "pre"), ("final model, top-up rows", "final", "topup")):
			r = oof_metrics(tag, v, sel)
			if r is None:
				continue
			J["stage1_common_rows"]["%s|%s" % (vmap[v], name)] = r
			rows.append([vmap[v], name] + ["%.3f / %.3f / %.3f (%d)" % (r[s]["f1"], r[s]["acc"], r[s]["wf1"], r[s]["n"]) for s in ("sdc", "crash")])
	if rows:
		md.append("The top-up adds rows on the high-liveness sites, mostly in the hardest classes (int, addr, ld_data, move), so the "
			"macro-F1 over all rows of the two datasets is not on the same test set. Same out-of-fold posteriors, "
			"evaluated on the rows of the pilot + full campaign only and on the top-up rows only; macro-F1 / accuracy / "
			"macro-F1 weighted by the site bit x time weight (rows):\n")
		md.append(table(["variant", "evaluation", "SDC", "crash"], rows) + "\n")
	if T["final"] and T["pre"]:
		rows = []
		for sub in ("sdc", "crash_timeout"):
			fp = T["pre"]["variants"]["A+xid+v2"]["subsets"][sub]["f1_per_class"]
			ff = T["final"]["variants"]["A+xid+v2"]["subsets"][sub]["f1_per_class"]
			for c in sorted(set(fp) | set(ff)):
				rows.append([sub, c, f3(fp.get(c)), f3(ff.get(c)), f3(ff[c] - fp[c]) if c in ff and c in fp else "–",
					T["final"]["rows_by_outcome_class"].get("%s|%s" % ("sdc" if sub == "sdc" else "crash", c), "")])
		md.append("A+xid+v2, F1 per class, pre → final (rows: final, outcome class crash only for the crash rows):\n")
		md.append(table(["subset", "class", "F1 pre", "F1 final", "Δ", "rows final"], rows) + "\n")
		J["stage1"] = {t: {v: T[t]["variants"][v]["subsets"] for v in VARIANTS if v in T[t]["variants"]} for t in ("pre", "final") if T[t]}

	# ---------------- 4. quantification
	md.append("## 3. Realistic quantification\n")
	md.append("Configuration `%s`: calibration and pool share no site, campaigns of N = 1000 events drawn with the "
		"physical proportions of the workload and, inside each class, with the site bit x time weight. TV is the mean "
		"over 200 campaigns, with its 2.5–97.5 percentiles. Coverage and width come from the full bootstrap (20 campaigns x 200 "
		"resamples per cell, nominal 95%%). Crash cells use the a-priori groups of `GROUPS_CRASH`: "
		"*address_computation* = addr + int + ld_const.\n" % CFG)
	J["quant"] = {}
	for oc in ("sdc", "crash"):
		for v in ("A_xid_v2", "A_xid"):
			R = Q.get(("final", v))
			if not R:
				continue
			md.append("### %s cells, v2 %s, final\n" % (oc.upper(), vmap[v]))
			md.append(table(["workload", "classes", "rows", "EM TV [95%]", "PACC TV", "EM group TV", "EM cov.", "EM width", "PACC cov.", "PACC width"], cell_rows(R, oc)) + "\n")
		# per class and per group, mean over cells: v1, pre, final
		ss = {"v1": quant_summary(V1, oc), "pre A+xid+v2": quant_summary(Q.get(("pre", "A_xid_v2")), oc),
			"final A+xid": quant_summary(Q.get(("final", "A_xid")), oc), "final A+xid+v2": quant_summary(Q.get(("final", "A_xid_v2")), oc)}
		J["quant"][oc] = ss
		names = [n for n, s in ss.items() if s]
		for what, key in (("class", "per_class"), ("group", "per_group")):
			labs = sorted({c for n in names for c in ss[n]["EM"][key]})
			rows = []
			for c in labs:
				r = [c]
				for n in names:
					x = ss[n]["EM"][key].get(c)
					cv = ss[n]["EM"]["per_class_coverage"].get(c) if key == "per_class" else None
					r.append("–" if x is None else "%.3f (%d)%s" % (x[0], x[1], "" if cv is None else ", cov %.2f" % cv))
				rows.append(r)
			md.append("%s cells, EM absolute error per %s, mean over the cells that have it (number of cells%s):\n" % (
				oc.upper(), what, ", coverage of its 95% interval" if key == "per_class" else ""))
			md.append(table([what] + names, rows) + "\n")

	# ---------------- 5. SHAP
	md.append("## 4. SHAP on A+xid+v2: which v2 signatures matter\n")
	Wf, Wp = (jload("shap-v2-within-%s-%s.json" % (t, date)) for t in ("final", "pre"))
	S = shap_v2(Wf, pd.read_parquet(os.path.join(DATA, "stage1_v2_final.parquet")))
	Sp = shap_v2(Wp, pd.read_parquet(os.path.join(DATA, "stage1_v2_pre.parquet")))
	J["shap"] = S
	if S:
		md.append("Model of `train_v2.py` (A+xid+v2, all the visible rows of the final dataset, median iterations of the folds), "
			"SHAP on up to 4000 rows of each outcome subset (`ml/blackwell/shap_v2_within.py`). The outcome subset is known before stage 1 "
			"(f_out_sdc), so the measure that counts is the **within-subset** SHAP: mean |phi - mean of phi over the subset|, "
			"summed over the classes. The plain mean |phi| of `train_v2.py` is shown for comparison. On crash rows most v2 "
			"signatures are missing (the process dies before writing its output), so their plain SHAP there is almost "
			"constant: it says \"this is a crash row\", not which class. Shares are of the total over all %d features.\n" % S["sdc"]["n_features"])
		fams = sorted({f for s in ("sdc", "crash") for f in S[s]["families_within"]}, key=lambda f: (-(S["sdc"]["families_within"].get(f, 0) + S["crash"]["families_within"].get(f, 0)), f))
		rows = [["all v2 signatures"] + [f3(S[s][k]) for s in ("sdc", "crash") for k in ("share_v2_within_informative", "share_v2_within", "share_v2_plain")] +
			[f3(Sp[s]["share_v2_within_informative"]) if Sp else "–" for s in ("sdc", "crash")]]
		rows += [[fam] + [f3(S[s][k].get(fam, 0)) for s in ("sdc", "crash") for k in ("families_within_informative", "families_within", "families_plain")] +
			[f3(Sp[s]["families_within_informative"].get(fam, 0)) if Sp else "–" for s in ("sdc", "crash")] for fam in fams]
		md.append("*informative*: within-subset SHAP of the signatures that actually take two values in the subset "
			"(missing counted as a value; the less frequent on >= %d rows and >= %.1f%% of the subset). On crash rows the "
			"stage, counter, input and output signatures are missing on all but 3 of %d rows, so they carry nothing there; "
			"abft_available is excluded everywhere (it encodes the workload).\n" % (MIN_MINORITY, 100 * MIN_MINORITY_SHARE, S["crash"]["visible_rows"]))
		md.append(table(["family", "SDC informative", "SDC within", "SDC plain", "crash informative", "crash within", "crash plain", "pre SDC inf.", "pre crash inf."], rows) + "\n")
		feats = sorted(S["data"], key=lambda f: -S["sdc"]["within"][f][0])
		rows, J["shap_verdict"] = [], {}
		for f in feats:
			x = S["data"][f]
			why, use = verdict(f, S)
			J["shap_verdict"][f] = {"useful": use, "why": why}
			cell = lambda s: "%.3f (#%d, pre #%s)" % (S[s]["within"][f][0], S[s]["within"][f][1], Sp[s]["within"][f][1] if Sp and f in Sp[s]["within"] else "–")
			rows.append([f[5:], family(f), cell("sdc"), cell("crash") if S["data"][f]["minority_crash"] >= max(MIN_MINORITY, MIN_MINORITY_SHARE * S["crash"]["visible_rows"]) else "const.", "%.2f / %.2f" % (x["defined_sdc"], x["defined_crash"]),
				"%.2f / %.2f" % (x["nonzero_sdc"], x["nonzero_crash"]), "**%s**" % use if use != "yes" else use, why])
		md.append("Every v2 signature: within-subset SHAP share (rank among all features; rank in pre), share of visible rows where "
			"it is defined and where it is non-zero (SDC / crash), and the verdict: *yes* when it is informative in a subset "
			"and its within share there is >= %.1f%% (which subset), *no* when it varies but stays below, *no data* when it "
			"is constant in the FI data. *No data* cannot be judged here: it may still fire under beam.\n" % (100 * USELESS))
		md.append(table(["signature", "family", "SDC within", "crash within", "defined", "non-zero", "useful", "why"], rows) + "\n")
		dfin = pd.read_parquet(os.path.join(DATA, "stage1_v2_final.parquet"))
		inf = {sub: informative(dfin, sub) for sub in ("sdc", "crash")}
		rows = [[sub, c, ", ".join("%s %.3f" % (f[5:], v) for f, v in l if inf[sub].get(f) and f != "f_v2_abft_available") or "none informative"]
			for sub in ("sdc", "crash") for c, l in sorted(S[sub]["per_class_top_v2"].items())]
		md.append("Top v2 signatures per class (of the top 3), within-subset SHAP of that class's output on the rows of that class, "
			"informative signatures only:\n")
		md.append(table(["subset", "class", "signatures"], rows) + "\n")

	md.append("## Findings\n\n<!-- FINDINGS -->\n")
	md.append("## Reproduce\n\n```\nscripts/v2_final.sh 150      # STEPS=\"data train shap quant v1 report\", DATE=%s\n```\n"
		"Logs in `logs/final-v2-%s/`, JSON in `ml/blackwell/reports/{train-v2,quantify-v2-pilot}-{pre,final}-*-%s.json`, "
		"`quantify-v2-final-v1-cal150-%s.json`, tables of this report in `final-v2-%s.json`.\n" % (date, date, date, date, date))
	out = os.path.join(P.REPORTS_MD, "final-v2-%s.md" % date)
	old = open(out, encoding="utf-8").read() if os.path.isfile(out) else ""
	text = "\n".join(md)
	if "<!-- FINDINGS -->" not in old and "## Findings" in old: # keep the findings written by hand
		text = text.split("## Findings")[0] + "## Findings" + old.split("## Findings", 1)[1].split("## Reproduce")[0] + "## Reproduce" + text.split("## Reproduce", 1)[1]
	open(out, "w", encoding="utf-8").write(text)
	json.dump(J, open(os.path.join(REP, "final-v2-%s.json" % date), "w", encoding="utf-8"), indent=1, default=float)
	print("->", out)


if __name__ == "__main__":
	main()
