#!/usr/bin/env python3
# How well stage 1 recognises coarse groups of classes, by summing the out-of-fold
# probabilities of the fine classes inside each group. No campaign, no retraining.
#
#   ~/thesis/venv-ml/bin/python ml/blackwell/groups_injector_v2.py [--reuse-quant]
#       -> ml/blackwell/reports/groups-injector-v2.{md,json}
#
# Input: v2 final dataset (pilot + full + register top-up), variant A+xid+v2, site split
# (StratifiedGroupKFold by site, ml/blackwell/train_v2.py): ml/blackwell/reports/oof_v2-final_A_xid_v2.parquet.
#
# Two groupings:
#   INJECTOR    how NVBitFI sees the sites: GPR (every general-purpose destination), PR, UR, UP,
#               ADDR, MEM_G, MEM_S
#   MITIGATION  the a-priori groups of ml/blackwell/quantify_v2.py (GROUPS: datapath, control, uniform,
#               address, mem_global, mem_shared); on crash rows also GROUPS_CRASH, the grouping
#               the quantification actually uses there
#
# 1. Classification: per event, prediction = argmax of the summed probabilities of each group;
#    accuracy, macro-F1 (groups present in the subset), F1 per group, row-normalised confusion,
#    majority baseline; for reference also "argmax of the fine classes, then mapped".
# 2. Quantification (INJECTOR): the realistic protocol of ml/blackwell/final_v2_report.py, rerun on the same
#    posteriors with the same seeds (quantify_v2_pilot.py, QV2_WEIGHTS=site, QV2_CAL_CAP=150,
#    config "site|physical|sites", full bootstrap), with the group matrix of INJECTOR. The fine
#    estimates are identical to the report's (checked: fine TV per cell); EM group TV = TV of the
#    sums of the fine estimates; coverage / width of the 95% intervals of the group shares from
#    the same bootstrap. The MITIGATION group TV is read from the existing report JSON (same
#    fine estimates), its coverage from this bootstrap.
#    --reuse-quant: take part 2 from the existing groups-injector-v2.json (report only).

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # ml/: paths
import paths as P  # noqa: E402
for k, v in {"STAGE1_V2": P.data("stage1_v2_final.parquet"), "V2_TAG": "-final", "QV2_WEIGHTS": "site",
		"QV2_CAL_CAP": "150", "OMP_NUM_THREADS": "1"}.items():
	os.environ[k] = v # the settings of scripts/v2_final.sh for the final quantification

import json, multiprocessing as mp
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
ML = os.path.dirname(HERE)  # ml/
ROOT = os.path.dirname(ML)
os.chdir(ROOT)
sys.path.insert(0, HERE)
import quantify as Q  # noqa: E402
import quantify_v2 as Q2  # noqa: E402
import quantify_v2_pilot as QP  # noqa: E402

REP = P.REPORTS
OOF = P.reports("oof_v2-final_A_xid_v2.parquet")
REF_JSON = "quantify-v2-pilot-final-A_xid_v2-2026-12-03.json" # the final report's quantification
CFG = "site|physical|sites"
OUT = "groups-injector-v2"

INJECTOR = {"GPR": ["fp32", "fp16", "fp64", "int", "move", "ld_data", "ld_const", "tc", "sfu"], "PR": ["pr"],
	"UR": ["ur"], "UP": ["up"], "ADDR": ["addr"], "MEM_G": ["mem_global"], "MEM_S": ["mem_shared"]}
MIT = dict(Q2.GROUPS)
MIT_CRASH = dict(Q2.GROUPS_CRASH)
_groups_mit = Q2.groups_for
# the quantification's group matrix becomes INJECTOR (module level: also in the pool workers)
Q2.groups_for = lambda oc: INJECTOR


def gmatrix(sup, groups):
	of = {c: g for g, cs in groups.items() for c in cs}
	gs = [g for g in groups if any(of[c] == g for c in sup)]
	G = np.zeros((len(sup), len(gs)))
	for i, c in enumerate(sup):
		G[i, gs.index(of[c])] = 1
	return gs, G


# ---------------------------------------------------------------- 1. classification

def classify(o, groups):
	classes = [c[2:] for c in o.columns if c.startswith("p_")]
	of = {c: g for g, cs in groups.items() for c in cs}
	assert set(classes) <= set(of), set(classes) - set(of)
	gs = [g for g in groups if any(of[c] == g for c in classes)]
	P = o[["p_" + c for c in classes]].to_numpy()
	G = np.array([[of[c] == g for g in gs] for c in classes], float)
	pred = np.array(gs)[(P @ G).argmax(1)]
	pred_fine = np.array([of[c] for c in np.array(classes)[P.argmax(1)]])
	out = {}
	for s, m in (("sdc", (o.f_out_sdc == 1).to_numpy()), ("crash", (o.f_out_sdc == 0).to_numpy())):
		y = o.label.map(of).to_numpy()[m]
		pr, pf = pred[m], pred_fine[m]
		lab = [g for g in gs if (y == g).any()]
		cnt = pd.Series(y).value_counts()
		maj = cnt.index[0]
		f1 = f1_score(y, pr, labels=lab, average=None, zero_division=0)
		cols = [g for g in gs if g in lab or (pr == g).any()]
		C = pd.crosstab(pd.Series(y, name="true"), pd.Series(pr, name="pred")).reindex(index=lab, columns=cols, fill_value=0)
		out[s] = {"n": int(m.sum()), "groups": lab, "rows": {g: int(cnt.get(g, 0)) for g in lab},
			"accuracy": float(accuracy_score(y, pr)), "macro_f1": float(f1.mean()),
			"f1": dict(zip(lab, map(float, f1))),
			"baseline": {"group": maj, "accuracy": float(cnt.iloc[0] / cnt.sum()),
				"macro_f1": float(f1_score(y, np.full(len(y), maj), labels=lab, average="macro", zero_division=0))},
			"fine_argmax": {"accuracy": float(accuracy_score(y, pf)),
				"macro_f1": float(f1_score(y, pf, labels=lab, average="macro", zero_division=0))},
			"confusion_columns": cols, "confusion_norm": (C.to_numpy() / C.to_numpy().sum(1, keepdims=True)).tolist(),
			"confusion": C.to_numpy().tolist()}
	return out


# ---------------------------------------------------------------- 2. quantification

def boot_task(args):
	"""quantify_v2.boot_task (same random stream), plus the intervals of the group shares of
	INJECTOR and MITIGATION, from the same bootstrap estimates."""
	cell, props, seed = args
	rng = np.random.default_rng(seed)
	P, y, site, k = cell["P"], cell["y"], cell["site"], len(cell["support"])
	cnts = Q.counts_exact(props, Q2.N)
	true = cnts / Q2.N
	cal, pool = Q2.site_split(y, site, k, rng)
	ctx, C = Q.context(P, y, cal, k)
	idx = Q2.draw(pool, y, cnts, cell["lw"], rng)
	full = {m: [] for m in ["PACC", "EM"]}
	ev_sites = np.unique(site[idx])
	for _ in range(Q2.BOOT["boot"]):
		e = np.concatenate([idx[site[idx] == s] for s in rng.choice(ev_sites, len(ev_sites), replace=True)])
		Q.estimate(P[e], C[e], ctx) # events-only estimate of boot_task: kept for the random stream
		b = Q2.strat_site_resample(cal, y, site, k, rng)
		ctx_b, Cb_all = Q.context(np.vstack([P[b], P[e]]), np.concatenate([y[b], y[e]]),
			np.concatenate([np.ones(len(b), bool), np.zeros(len(e), bool)]), k)
		est = Q.estimate(P[e], Cb_all[len(b):], ctx_b)
		for m in full:
			full[m].append(est[m])
	res = {}
	mit = MIT if cell["oc"] == "sdc" else MIT_CRASH
	for gname, groups in (("fine", None), ("injector", INJECTOR), ("mitigation", mit)):
		G = np.eye(k) if groups is None else gmatrix(cell["support"], groups)[1]
		for m, v in full.items():
			V = np.array(v) @ G
			lo, hi = np.percentile(V, [2.5, 97.5], axis=0)
			t = true @ G
			res["%s|%s" % (gname, m)] = {"hit": ((lo <= t + 1e-12) & (t <= hi + 1e-12)).tolist(), "width": (hi - lo).tolist()}
	return cell["app"] + "|" + cell["oc"], res


def quantify():
	o = QP.load("A_xid_v2", QP.PILOT)
	allruns = pd.read_parquet(QP.STAGE1.replace(".parquet", "_allruns.parquet"))
	classes = [c[2:] for c in o.columns if c.startswith("p_")]
	phys = QP.physical_v2(QP.PILOT, allruns)
	Q2.Q.APPS = QP.APPS
	cells = [QP.cell_data(o, app, sdc, classes) for app in QP.APPS for sdc in Q2.OC_FLAGS]
	R = {"cells": {}, "coverage": {}}
	with mp.Pool(min(16, os.cpu_count())) as pool:
		for key, res in pool.imap_unordered(Q2.cell_task, [(c, phys, 100 + i) for i, c in enumerate(cells)]):
			# keep only what this report uses
			R["cells"][key] = {"support": res["support"], "rows": res["rows"], "configs": {CFG: res["configs"][CFG]} if "configs" in res else {},
				"physical_props": res["physical_props"]}
			print("cell", key, flush=True)
		tasks = []
		for i, c in enumerate(cells):
			if len(c["support"]) < 2:
				continue
			props, _ = Q.physical_props(phys, c["app"], c["oc"], c["support"])
			tasks += [(c, props, 10000 * (i + 1) + j) for j in range(Q2.BOOT["campaigns"])]
		acc = {}
		for key, res in pool.imap_unordered(boot_task, tasks):
			for name, v in res.items():
				a = acc.setdefault(key, {}).setdefault(name, {"hit": [], "width": []})
				a["hit"].append(v["hit"])
				a["width"].append(v["width"])
		for key, v in acc.items():
			R["coverage"][key] = {name: {"coverage": float(np.mean(x["hit"])), "mean_width": float(np.mean(x["width"])),
				"per_item": np.mean(np.array(x["hit"], float), 0).tolist(), "per_item_width": np.mean(np.array(x["width"]), 0).tolist()}
				for name, x in v.items()}
			print("coverage", key, {n: round(x["coverage"], 2) for n, x in R["coverage"][key].items() if n.endswith("EM")}, flush=True)
	return R


# ---------------------------------------------------------------- report

def f3(x):
	return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else "%.3f" % x


def table(head, rows):
	return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def quant_view(R, ref):
	"""Per cell and means over cells: EM fine TV (+ check against the report), INJECTOR group TV,
	MITIGATION group TV (report), coverage and width of each."""
	out = {"cells": {}, "check_max_abs_diff_fine_tv": 0.0}
	for key in sorted(R["cells"]):
		c = R["cells"][key]
		if CFG not in c["configs"]:
			out["cells"][key] = {"skipped": True, "support": c["support"]}
			continue
		x = c["configs"][CFG]
		rx = ref["cells"][key]["configs"][CFG]
		out["check_max_abs_diff_fine_tv"] = max(out["check_max_abs_diff_fine_tv"],
			max(abs(a - b) for m in ("EM", "PACC") for a, b in zip(x[m]["tv"], rx[m]["tv"])))
		cv = R["coverage"].get(key, {})
		gi = x["groups"]
		gm = rx["groups"]
		out["cells"][key] = {"support": c["support"], "groups_injector": gi, "groups_mitigation": gm,
			"true_injector": x["true_groups"], "true_mitigation": rx["true_groups"],
			"fine_tv": x["EM"]["tv"], "injector_tv": x["EM"]["group_tv"], "mitigation_tv": rx["EM"]["group_tv"],
			"injector_per_group_ae": {g: v[0] for g, v in x["EM"]["per_group"].items()},
			"mitigation_per_group_ae": {g: v[0] for g, v in rx["EM"]["per_group"].items()},
			**{"%s_%s" % (n, s): cv["%s|EM" % n][k] for n in ("fine", "injector", "mitigation") for s, k in (("coverage", "coverage"), ("width", "mean_width"))},
			"injector_per_group_coverage": dict(zip(gi, cv["injector|EM"]["per_item"])),
			"injector_per_group_width": dict(zip(gi, cv["injector|EM"]["per_item_width"])),
			"ref_fine_coverage": ref["coverage"][key]["full|EM"]["coverage"]}
	for oc in ("sdc", "crash"):
		cs = [v for k, v in out["cells"].items() if k.endswith("|" + oc) and not v.get("skipped")]
		s = {"cells": len(cs)}
		for n in ("fine", "injector", "mitigation"):
			s[n + "_tv"] = float(np.mean([v[n + "_tv"][0] for v in cs]))
			s[n + "_coverage"] = float(np.mean([v[n + "_coverage"] for v in cs]))
			s[n + "_width"] = float(np.mean([v[n + "_width"] for v in cs]))
		pg = {}
		for v in cs:
			for g in v["groups_injector"]:
				d = pg.setdefault(g, {"ae": [], "cov": [], "width": [], "true": []})
				d["ae"].append(v["injector_per_group_ae"][g])
				d["cov"].append(v["injector_per_group_coverage"][g])
				d["width"].append(v["injector_per_group_width"][g])
				d["true"].append(v["true_injector"][g])
		s["injector_per_group"] = {g: {k: float(np.mean(x)) for k, x in d.items()} | {"cells": len(d["ae"])} for g, d in pg.items()}
		out[oc] = s
	return out


def conf_table(c):
	rows = [[g + " (%d)" % c["rows"][g]] + ["%.2f" % x if x >= 0.005 else "·" for x in r] for g, r in zip(c["groups"], c["confusion_norm"])]
	return table(["true \\ pred"] + c["confusion_columns"], rows)


def report(J):
	md = ["# Stage 1 on coarse groups: injector vs mitigation (v2 final, A+xid+v2)\n"]
	md.append("CPU only, no campaign and no retraining: `ml/blackwell/groups_injector_v2.py`. Input: the out-of-fold posteriors of "
		"the v2 final dataset (pilot + full campaign + register top-up), variant A+xid+v2, site split "
		"(StratifiedGroupKFold by site, `ml/blackwell/train_v2.py`): `%s`, %d visible rows. Per event, the probability of a group is the "
		"sum of the probabilities of its fine classes; the predicted group is the argmax of those sums. SDC rows "
		"(`f_out_sdc = 1`) and crash + timeout rows separately.\n" % (P.rel(OOF), J["rows"]))
	md.append("Groupings:\n")
	for name, g in (("INJECTOR", INJECTOR), ("MITIGATION (`GROUPS`)", MIT), ("MITIGATION crash (`GROUPS_CRASH`)", MIT_CRASH)):
		md.append("- **%s**: %s" % (name, "; ".join("%s = {%s}" % (k, ", ".join(v)) for k, v in g.items())))
	md.append("\nThe trained classes are %s; every one falls in exactly one group of each grouping.\n" % ", ".join(J["classes"]))

	md.append("## 1. Classification\n")
	md.append("Macro-F1 over the groups present in the subset. *Majority* = always predict the most frequent group of the "
		"subset. *Fine argmax* = argmax over the fine classes, then mapped to its group (for reference: the sum of "
		"probabilities is the rule asked for).\n")
	rows = []
	for s in ("sdc", "crash"):
		for gname, key in (("INJECTOR", "injector"), ("MITIGATION", "mitigation"), ("MITIGATION crash", "mitigation_crash")):
			c = J["classification"][key].get(s)
			if c is None or (key == "mitigation_crash" and s == "sdc"):
				continue
			rows.append([s.upper(), gname, len(c["groups"]), c["n"], f3(c["accuracy"]), f3(c["macro_f1"]),
				"%s %s / %s" % (c["baseline"]["group"], f3(c["baseline"]["accuracy"]), f3(c["baseline"]["macro_f1"])),
				"%s / %s" % (f3(c["fine_argmax"]["accuracy"]), f3(c["fine_argmax"]["macro_f1"]))])
	fs = J["fine"]
	for s in ("sdc", "crash"):
		rows.append([s.upper(), "fine classes (reference)", fs[s]["k"], fs[s]["n"], f3(fs[s]["accuracy"]), f3(fs[s]["macro_f1"]),
			"%s %s / %s" % (fs[s]["baseline"]["group"], f3(fs[s]["baseline"]["accuracy"]), f3(fs[s]["baseline"]["macro_f1"])), "–"])
	md.append(table(["subset", "grouping", "groups", "rows", "accuracy", "macro-F1", "majority: group acc. / macro-F1", "fine argmax acc. / macro-F1"], rows) + "\n")

	for s in ("sdc", "crash"):
		for gname, key in (("INJECTOR", "injector"), ("MITIGATION", "mitigation")) + ((("MITIGATION crash", "mitigation_crash"),) if s == "crash" else ()):
			c = J["classification"][key][s]
			md.append("### %s, %s\n" % (s.upper(), gname))
			md.append("F1 per group (rows): " + ", ".join("%s %s (%d)" % (g, f3(c["f1"][g]), c["rows"][g]) for g in c["groups"]) + "\n")
			md.append("Confusion, normalised by row (true group, rows in brackets); · = below 0.005:\n")
			md.append(conf_table(c) + "\n")

	q = J.get("quantification")
	if q:
		md.append("## 2. Quantification, INJECTOR grouping\n")
		md.append("Realistic protocol of `ml/blackwell/final_v2_report.py`: config `%s` (calibration and pool share no site, campaigns of "
			"N = 1000 events with the physical proportions of the workload and, inside each class, the site bit x time weight), "
			"at most 150 calibration rows per class, 200 campaigns; full bootstrap (20 campaigns x 200 resamples per cell, "
			"events, calibration rows and sites resampled together, nominal 95%%). Rerun of `quantify_v2_pilot.py` with the "
			"same posteriors, settings and seeds as `%s`, only the group matrix changed: the fine EM estimates are the same "
			"(max |difference| of the fine TV per cell against the report: %.1e), so fine, injector and mitigation TV are "
			"paired. Group TV = TV of the sums of the fine EM estimates. Mitigation = `GROUPS` on SDC cells, `GROUPS_CRASH` on "
			"crash cells (as in the report); its TV is the report's, its coverage from this bootstrap.\n"
			% (CFG, REF_JSON, q["check_max_abs_diff_fine_tv"]))
		rows = []
		for oc in ("sdc", "crash"):
			s = q[oc]
			for n, lab in (("fine", "fine classes"), ("injector", "INJECTOR"), ("mitigation", "MITIGATION")):
				rows.append([oc.upper(), lab, s["cells"], f3(s[n + "_tv"]), f3(s[n + "_coverage"]), f3(s[n + "_width"])])
		md.append("Means over the cells:\n")
		md.append(table(["cells", "level", "n cells", "EM TV", "coverage 95%", "CI width"], rows) + "\n")
		md.append("CI width: mean width of the 95% interval of one share (one class or one group), averaged over the items of "
			"the cell.\n")
		for oc in ("sdc", "crash"):
			md.append("### %s cells\n" % oc.upper())
			rows = []
			for k, v in q["cells"].items():
				if not k.endswith("|" + oc):
					continue
				if v.get("skipped"):
					rows.append([k.split("|")[0], len(v["support"]), "skipped (< 2 classes)"] + [""] * 6)
					continue
				rows.append([k.split("|")[0], "%d / %d" % (len(v["support"]), len(v["groups_injector"])),
					"%s [%s, %s]" % tuple(f3(x) for x in v["fine_tv"]), "%s [%s, %s]" % tuple(f3(x) for x in v["injector_tv"]),
					f3(v["mitigation_tv"][0]), f3(v["injector_coverage"]), f3(v["injector_width"]), f3(v["mitigation_coverage"]), f3(v["fine_coverage"])])
			md.append(table(["workload", "classes / inj. groups", "fine TV [95%]", "INJECTOR TV [95%]", "MITIGATION TV", "inj. cov.", "inj. width", "mit. cov.", "fine cov."], rows) + "\n")
			pg = q[oc]["injector_per_group"]
			rows = [[g, x["cells"], f3(x["true"]), f3(x["ae"]), f3(x["cov"]), f3(x["width"])] for g, x in sorted(pg.items(), key=lambda t: -t[1]["true"])]
			md.append("INJECTOR groups, mean over the cells that have the group: true share, EM absolute error, coverage and width of its 95% interval:\n")
			md.append(table(["group", "cells", "true share", "abs. error", "coverage", "width"], rows) + "\n")

	md.append("## Reproduce\n\n```\n~/thesis/venv-ml/bin/python ml/blackwell/groups_injector_v2.py            # ~20 min, 16 processes\n"
		"~/thesis/venv-ml/bin/python ml/blackwell/groups_injector_v2.py --reuse-quant  # report only\n```\n")
	return "\n".join(md)


def main():
	o = pd.read_parquet(OOF)
	classes = [c[2:] for c in o.columns if c.startswith("p_")]
	J = {"source": P.rel(OOF), "variant": "A+xid+v2", "split": "site (StratifiedGroupKFold, train_v2.py)",
		"rows": len(o), "classes": classes, "groupings": {"injector": INJECTOR, "mitigation": MIT, "mitigation_crash": MIT_CRASH}}
	J["classification"] = {"injector": classify(o, INJECTOR), "mitigation": classify(o, MIT)}
	J["classification"]["mitigation_crash"] = {"crash": classify(o, MIT_CRASH)["crash"]}
	J["fine"] = {k: {kk: v[kk] for kk in ("n", "accuracy", "macro_f1", "baseline")} | {"k": len(v["groups"])}
		for k, v in classify(o, {c: [c] for c in classes}).items()}
	path = os.path.join(REP, OUT + ".json")
	if "--reuse-quant" in sys.argv:
		J["quant_raw"] = json.load(open(path, encoding="utf-8"))["quant_raw"]
	else:
		J["quant_raw"] = quantify()
	J["quantification"] = quant_view(J["quant_raw"], json.load(open(os.path.join(REP, REF_JSON), encoding="utf-8")))
	json.dump(J, open(path, "w", encoding="utf-8"), indent=1, default=float)
	open(os.path.join(P.REPORTS_MD, OUT + ".md"), "w", encoding="utf-8").write(report(J))
	print("->", path, "check fine TV:", J["quantification"]["check_max_abs_diff_fine_tv"])


if __name__ == "__main__":
	main()
