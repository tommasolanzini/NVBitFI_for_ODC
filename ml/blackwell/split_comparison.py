#!/usr/bin/env python3
# Split comparison (2026-11-30). CPU only, no GPU, nothing of the campaign is touched.
#
#   1. weighted coverage: for every workload and class, the share of the liveness weight
#      (bits x time; v2: x the sampling weight of the site-stratified draw) that falls on
#      sites with >= 20 and >= 5 runs; the sites with the most weight and the fewest runs
#   2. stage 1 and quantification with four splits, same model and features as the reference:
#        site      the reference: site-grouped folds (out-of-fold posteriors already written by
#                  ml/blackwell/train_xid.py for v1, ml/blackwell/train_v2.py for v2), calibration/pool split by site
#        run       a) random split by run, 5 folds stratified by class, no groups
#        run_w     b) as a), with the liveness weights inside each class in training, in the
#                  test metrics and in the calibration (confusion matrices, calibrator)
#        wl_run_w  c) one model per workload, split b)
#      Stage 1: macro-F1 and accuracy on SDC and crash rows, unweighted and weighted.
#      Quantification: realistic scenario (physical proportions, events drawn with the site
#      weights), calibration by site for "site" and by run for the others, at most CAL rows
#      per class; TV, per class and per a-priori group. Leakage: share of the test rows with a
#      run of the same site, or an identical one (same site, register and bit / word and bit),
#      in the training folds.
#
#   nice -n 19 ~/thesis/venv-ml/bin/python ml/blackwell/split_comparison.py v1|v2 [date]
#       v2 input: STAGE1_V2 (default ml/data/stage1_v2.parquet), V2_TAG (site OOF
#       oof_v2<tag>_A_xid_v2.parquet), V2_ROOTS (":"-separated roots of the raw records)
#       env: SPLIT_THREADS (LightGBM threads, default 6), SPLIT_PROCS (default 6),
#            QV2_CAL_CAP (default 150)
#       -> ml/blackwell/reports/split-comparison-<campaign>-<date>.json, ml/blackwell/reports/split/oof_*.parquet
#
# Weights in b) and c): w = liveness weight (v2: sampling weight x liveness weight); a run
# without one (memory, addr) gets the mean of its (workload, class), so it is not re-weighted.
# Normalised to mean 1 inside each (workload, class): the class totals, and so the balanced
# class weights and the priors, do not change; only the runs inside a class are re-weighted.

import csv, datetime, json, os, sys, warnings
import multiprocessing as mp
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))
ML = os.path.dirname(HERE)  # ml/
ROOT = os.path.dirname(ML)
sys.path.insert(0, HERE)
sys.path.insert(0, ML)  # labels
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import train_gbdt as T  # noqa: E402
import quantify as Q  # noqa: E402
import quantify_v2 as Q2  # noqa: E402
import labels as L  # noqa: E402

T.PARAMS["num_threads"] = int(os.environ.get("SPLIT_THREADS", "6"))
PROCS = int(os.environ.get("SPLIT_PROCS", "6"))
Q2.CAL_CAP = int(os.environ.get("QV2_CAL_CAP", "150"))
OUT_OOF = os.path.join(T.REPORTS, "split")
VARIANTS = ["site", "run", "run_w", "wl_run_w"]
THRESH = (20, 5)
TOP_SITES = 15
QM = ["PACC", "EM"]


# ---------------------------------------------------------------- data

def norm_weights(d, raw):
	"""Missing -> mean of (app, class) (1 if none); then mean 1 inside (app, class)."""
	w = pd.Series(np.asarray(raw, float), index=d.index)
	key = d.meta_app.astype(str) + "|" + d.label.astype(str)
	mean = w.groupby(key).transform("mean")
	w = w.fillna(mean).fillna(1.0)
	return (w / w.groupby(key).transform("mean")).to_numpy(), w.to_numpy()


def load_v1():
	full = pd.read_parquet(T.DATA)
	tr = full[(full.split == "train") & (full.trainable == 1)].reset_index(drop=True)
	runs = pd.read_csv(L.RUNS, dtype=str, keep_default_na=False)
	runs["lw"] = pd.to_numeric(runs.liveness_weight, errors="coerce")
	runs["bitkey"] = np.where(runs.injector == "mem", runs.offset + "|" + runs.bit,
		runs.reg_class + runs.reg_no + "|" + runs["mask"])
	tr = tr.merge(runs[["run_id", "lw", "bitkey"]], left_on="meta_run_id", right_on="run_id", how="left").drop(columns="run_id")
	feats = [c for c in tr.columns if c.startswith(("f_", "fw_"))]  # A+xid (ml/blackwell/train_xid.py)
	site = pd.read_parquet(os.path.join(T.REPORTS, "oof_Axid.parquet"))
	phys = Q.physical(json.load(open(Q.COV, encoding="utf-8")), Q._runs_by_app())
	# all runs (Masked included) for the coverage, the selection of stage 1 without the outcome
	import build_dataset as B1
	allr = []
	for r in csv.DictReader(open(L.RUNS, encoding="utf-8")):
		if r["fault_model"] != "single_bit" or r["valid_for_rates"] != "1" or L.split(r) != "train":
			continue
		if any(L._matches(r, e) for e in L.MAP["selection"]["exclude"]):
			continue
		c = L.label(r)
		if c is None or not L.trainable(c):
			continue
		allr.append({"meta_app": r["app"], "label": c, "meta_site": B1.site(r), "outcome": r["outcome_class_for_rates"],
			"w": float(r["liveness_weight"]) if r["liveness_weight"] not in ("", "nan") else np.nan})
	allr = pd.DataFrame(allr)
	return dict(name="v1", tr=tr, feats=feats, site_oof=site, w_raw=tr.lw.to_numpy(), phys=phys, apps=Q.APPS,
		allruns=allr, model="A+xid")


def load_v2():
	import build_dataset_v2 as B2
	import quantify_v2_pilot as QP
	data = os.environ.get("STAGE1_V2", T.P.data("stage1_v2.parquet"))
	full = pd.read_parquet(data)
	cnt, sites = full.label.value_counts(), full.groupby("label").meta_site.nunique()
	keep = [c for c in cnt.index if cnt[c] >= 10 and sites[c] >= 2]  # as ml/blackwell/train_v2.py
	tr = full[full.label.isin(keep)].reset_index(drop=True)
	roots = [os.path.abspath(x) for x in os.environ.get("V2_ROOTS", B2.PILOT).split(":")]
	keys = {}
	for root, r, rd, inj, cell in B2.all_runs(roots):
		rid = "%s/%s/%d" % (B2.campaign_of(root), cell, r["icount"])
		keys[rid] = ("%s|%s" % (r.get("offset"), r.get("bit")) if inj == "mem" else
			"%s%s|%s" % (r.get("reg_type"), r.get("reg_no"), r.get("mask")))
	tr["bitkey"] = tr.meta_run_id.map(keys)
	v1f = [c for c in tr.columns if c.startswith("f_") and not c.startswith(("f_v2_", "f_cd_"))]
	feats = v1f + [c for c in tr.columns if c.startswith("fw_")] + [c for c in tr.columns if c.startswith("f_v2_")]
	site = pd.read_parquet(os.path.join(T.REPORTS, "oof_v2%s_A_xid_v2.parquet" % Q2.TAG))
	allruns = pd.read_parquet(data.replace(".parquet", "_allruns.parquet"))
	phys = QP.physical_v2(QP.PILOT, allruns)
	a = allruns[allruns.meta_valid.astype(int) == 1]
	a = a[a.label.isin(keep)]
	allr = pd.DataFrame({"meta_app": a.meta_app, "label": a.label, "meta_site": a.meta_site, "outcome": a.meta_outcome_class_for_rates,
		"w": a.meta_sampling_weight.astype(float) * a.meta_liveness_weight.astype(float)})
	w = tr.meta_sampling_weight.astype(float) * tr.meta_liveness_weight.astype(float)
	return dict(name="v2", tr=tr, feats=feats, site_oof=site, w_raw=w.to_numpy(), phys=phys, apps=QP.APPS,
		allruns=allr.reset_index(drop=True), model="A+xid+v2", data=data, roots=roots, QP=QP)


# ---------------------------------------------------------------- 1. coverage

def coverage(allr):
	a = allr.copy()
	a["vis"] = a.outcome.isin(["sdc", "crash", "timeout"]).astype(int)
	# a run without a weight (memory, addr) weighs the mean of its (workload, class)
	key = a.meta_app + "|" + a.label
	a["w"] = a.w.fillna(a.w.groupby(key).transform("mean")).fillna(1.0)
	s = a.groupby(["meta_app", "label", "meta_site"]).agg(n=("w", "size"), n_vis=("vis", "sum"), w=("w", "sum")).reset_index()
	s["share"] = s.w / s.groupby(["meta_app", "label"]).w.transform("sum")
	cells = {}
	for (app, c), g in s.groupby(["meta_app", "label"]):
		e = {"runs": int(g.n.sum()), "visible_runs": int(g.n_vis.sum()), "sites": int(len(g))}
		for t in THRESH:
			e["w_share_sites_ge%d" % t] = float(g.share[g.n >= t].sum())
			e["w_share_sites_ge%d_visible" % t] = float(g.share[g.n_vis >= t].sum())
		e["w_share_top_site"] = float(g.share.max())
		cells["%s|%s" % (app, c)] = e
	few = s[s.n < THRESH[0]].sort_values("share", ascending=False).head(TOP_SITES)
	top = [{"app": r.meta_app, "class": r.label, "site": r.meta_site, "runs": int(r.n), "visible_runs": int(r.n_vis),
		"w_share_in_class": float(r.share)} for r in few.itertuples()]
	# whole class (all workloads): same thresholds, each workload weighing 1
	cls = {}
	for c, g in pd.DataFrame(cells).T.assign(cls=lambda x: [k.split("|")[1] for k in x.index]).groupby("cls"):
		cls[c] = {"workloads": int(len(g)), **{k: float(g[k].astype(float).mean()) for k in g.columns if k.startswith("w_share")}}
	return {"cells": cells, "per_class_mean_over_workloads": cls, "heaviest_sites_with_few_runs": top}


# ---------------------------------------------------------------- 2. stage 1

def fit(X, y, k, w):
	"""cv.fit_split of the GBDT with row weights and a random (not grouped) early-stopping sixth."""
	inner = StratifiedKFold(n_splits=T.INNER_FOLDS, shuffle=True, random_state=T.SEED)
	with warnings.catch_warnings():
		warnings.simplefilter("ignore")
		tr, va = next(inner.split(X, y))
	bw = T.balanced_weights(y, k) * w
	dtr = lgb.Dataset(X.iloc[tr], y[tr], weight=bw[tr])
	dva = lgb.Dataset(X.iloc[va], y[va], weight=bw[va], reference=dtr)
	return lgb.train(dict(T.PARAMS, num_class=k), dtr, T.MAX_ROUNDS, valid_sets=[dva],
		callbacks=[lgb.early_stopping(T.EARLY_STOP, verbose=False)])


def folds(y):
	with warnings.catch_warnings():
		warnings.simplefilter("ignore")
		return list(StratifiedKFold(n_splits=T.N_FOLDS, shuffle=True, random_state=T.SEED).split(np.zeros(len(y)), y))


def cv_global(tr, feats, classes, w):
	k = len(classes)
	y = tr.label.map({c: i for i, c in enumerate(classes)}).to_numpy()
	X = tr[feats]
	P, fold = np.zeros((len(tr), k)), np.full(len(tr), -1)
	for f, (a, b) in enumerate(folds(y)):
		m = fit(X.iloc[a], y[a], k, w[a])
		P[b] = m.predict(X.iloc[b], num_iteration=m.best_iteration)
		fold[b] = f
		print("  fold", f, "iters", m.best_iteration, flush=True)
	train_of = {f: np.where(fold != f)[0] for f in range(T.N_FOLDS)}
	return P, fold, train_of


def cv_per_workload(tr, feats, classes, w):
	"""One model per workload; classes with < N_FOLDS rows in the workload are left out of its
	model, and their rows are predicted by the model of fold 0 (they are never trained on)."""
	feats = [c for c in feats if not c.startswith("fw_")]
	P, fold = np.zeros((len(tr), len(classes))), np.full(len(tr), -1)
	train_of, dropped = {}, {}
	for wl, g in tr.groupby("meta_workload"):
		idx = g.index.to_numpy()
		cnt = g.label.value_counts()
		cls = sorted(c for c in cnt.index if cnt[c] >= T.N_FOLDS)
		dropped[wl] = {c: int(n) for c, n in cnt.items() if c not in cls}
		ok = idx[g.label.isin(cls).to_numpy()]
		rare = idx[~g.label.isin(cls).to_numpy()]
		y = tr.label[ok].map({c: i for i, c in enumerate(cls)}).to_numpy()
		col = [classes.index(c) for c in cls]
		for f, (a, b) in enumerate(folds(y)):
			m = fit(tr.loc[ok[a], feats], y[a], len(cls), w[ok[a]])
			P[np.ix_(ok[b], col)] = m.predict(tr.loc[ok[b], feats], num_iteration=m.best_iteration)
			fold[ok[b]] = f
			train_of[(wl, f)] = ok[a]
			if f == 0 and len(rare):
				P[np.ix_(rare, col)] = m.predict(tr.loc[rare, feats], num_iteration=m.best_iteration)
				fold[rare] = 0
		print("  workload", wl, "classes", len(cls), "dropped", dropped[wl], flush=True)
	return P, fold, train_of, dropped


def stage1_metrics(tr, pred, wn):
	out = {}
	for s, m in (("sdc", (tr.f_out_sdc == 1).to_numpy()), ("crash", (tr.f_out_sdc == 0).to_numpy())):
		yt, yp, w = tr.label.to_numpy()[m], pred[m], wn[m]
		present = sorted(set(yt))
		out[s] = {"n": int(m.sum()),
			"macro_f1": float(f1_score(yt, yp, labels=present, average="macro", zero_division=0)),
			"accuracy": float(accuracy_score(yt, yp)),
			"macro_f1_w": float(f1_score(yt, yp, labels=present, average="macro", zero_division=0, sample_weight=w)),
			"accuracy_w": float(accuracy_score(yt, yp, sample_weight=w)),
			"f1_per_class": dict(zip(present, map(float, f1_score(yt, yp, labels=present, average=None, zero_division=0)))),
			"f1_per_class_w": dict(zip(present, map(float, f1_score(yt, yp, labels=present, average=None, zero_division=0, sample_weight=w))))}
	return out


def leakage(tr, fold, train_of, per_workload=False):
	"""Share of test rows with a training row of the same site / same site and bit."""
	site, ident = tr.meta_site.to_numpy(), (tr.meta_site + "#" + tr.bitkey.fillna("?")).to_numpy()
	same_site, same_bit = np.zeros(len(tr), bool), np.zeros(len(tr), bool)
	for key, a in train_of.items():
		f = key[1] if per_workload else key
		b = np.where((fold == f) & ((tr.meta_workload == key[0]).to_numpy() if per_workload else True))[0]
		ss, si = set(site[a]), set(ident[a])
		same_site[b] = [x in ss for x in site[b]]
		same_bit[b] = [x in si for x in ident[b]]
	out = {}
	for s, m in (("all", np.ones(len(tr), bool)), ("sdc", (tr.f_out_sdc == 1).to_numpy()), ("crash", (tr.f_out_sdc == 0).to_numpy())):
		out[s] = {"same_site": float(same_site[m].mean()), "identical": float(same_bit[m].mean())}
	return out


def ess_ratio(tr, wn):
	"""Kish effective sample size / rows, per (workload, class), median and min."""
	r = []
	for _, g in pd.Series(wn).groupby((tr.meta_app + "|" + tr.label).to_numpy()):
		r.append(g.sum() ** 2 / (g ** 2).sum() / len(g))
	return {"median": float(np.median(r)), "p10": float(np.percentile(r, 10)), "min": float(np.min(r))}


# ---------------------------------------------------------------- 2. quantification

def wcontext(P, y, o, g, w):
	"""Q.context with row weights (normalised to mean 1 inside each class of the calibration)."""
	if w is None or g == 1:
		return Q.context(P, y, o, g)
	wc = w.astype(float).copy()
	for i in range(g):
		m = o & (y == i)
		if m.any():
			wc[m] = wc[m] / wc[m].mean()
	logp = np.log(P + Q.EPS)
	lr = LogisticRegression(C=1.0, max_iter=2000)
	with warnings.catch_warnings():
		warnings.simplefilter("ignore")
		lr.fit(logp[o], y[o], sample_weight=wc[o])
	C = np.zeros((len(P), g))
	C[:, lr.classes_] = lr.predict_proba(logp)
	prior = np.bincount(y[o], minlength=g) / o.sum()
	H = np.eye(g)[P.argmax(1)]
	ms = np.vstack([np.average(P[o & (y == i)], axis=0, weights=wc[o & (y == i)]) for i in range(g)])
	mh = np.vstack([np.average(H[o & (y == i)], axis=0, weights=wc[o & (y == i)]) for i in range(g)])
	return {"M_soft": ms, "M_hard": mh, "prior": prior}, C


def simulate(args):
	"""Q2.simulate, realistic scenario only (physical proportions, site-weighted events),
	frac 1, with the calibration weighted when wcal."""
	variant, cell, props, split, wcal, seed = args
	rng = np.random.default_rng(seed)
	P, y, k = cell["P"], cell["y"], len(cell["support"])
	cnts = Q.counts_exact(props, Q2.N)
	true = cnts / Q2.N
	gs, G = Q2.group_matrix(cell["support"], cell["oc"])
	ctxs = []
	for _ in range(Q2.N_SPLITS):
		cal, pool = Q2.run_split(y, k, rng) if split == "run" else Q2.site_split(y, cell["site"], k, rng)
		ctxs.append((wcontext(P, y, cal, k, cell["lw"] if wcal else None), pool))
	tv, gtv, ae, gae = ({m: [] for m in QM} for _ in range(4))
	for r in range(Q2.REPS):
		(ctx, C), pool = ctxs[r % Q2.N_SPLITS]
		idx = Q2.draw(pool, y, cnts, cell["lw"], rng)
		est = Q.estimate(P[idx], C[idx], ctx)
		for m in QM:
			e = np.abs(est[m] - true)
			g = np.abs(est[m] @ G - true @ G)
			ae[m].append(e)
			tv[m].append(0.5 * e.sum())
			gae[m].append(g)
			gtv[m].append(0.5 * g.sum())
	out = {"support": cell["support"], "true": dict(zip(cell["support"], map(float, true))), "groups": gs}
	for m in QM:
		out[m] = {"tv": float(np.mean(tv[m])), "group_tv": float(np.mean(gtv[m])),
			"per_class": dict(zip(cell["support"], map(float, np.mean(ae[m], 0)))),
			"per_group": dict(zip(gs, map(float, np.mean(gae[m], 0))))}
	return variant, cell["app"] + "|" + cell["oc"], out


def make_cells(D, o):
	classes = [c[2:] for c in o.columns if c.startswith("p_")]
	cells = []
	for app in D["apps"]:
		for sdc in (1, 0):
			if D["name"] == "v1":
				c = Q2.cell_data(o, app, sdc, classes)
			else:
				Q2.Q.APPS = D["apps"]
				c = D["QP"].cell_data(o, app, sdc, classes)
			if len(c["support"]) >= 2:
				cells.append(c)
	return cells


def oof_frame(D, P, fold, classes):
	tr = D["tr"]
	o = tr[[c for c in tr.columns if c.startswith("meta_")] + ["label", "f_out_sdc"]].copy()
	o["fold"] = fold
	for i, c in enumerate(classes):
		o["p_" + c] = P[:, i] + 1e-9
	if D["name"] == "v1":
		o["lw"] = tr.lw.to_numpy()
	else:
		o["sw"] = tr.meta_sampling_weight.astype(float).to_numpy()
		o["lw"] = o.sw * tr.meta_liveness_weight.astype(float).to_numpy()
	return o


# ---------------------------------------------------------------- main

def summarise(qres):
	"""Mean over cells, SDC and crash separately: TV, group TV, per class and per group AE."""
	out = {}
	for oc in ("sdc", "crash"):
		cs = {k: v for k, v in qres.items() if k.endswith("|" + oc)}
		e = {"cells": len(cs)}
		for m in QM:
			e[m] = {"tv": float(np.mean([v[m]["tv"] for v in cs.values()])),
				"group_tv": float(np.mean([v[m]["group_tv"] for v in cs.values()]))}
			for part in ("per_class", "per_group"):
				acc = {}
				for v in cs.values():
					for c, x in v[m][part].items():
						acc.setdefault(c, []).append(x)
				e[m][part] = {c: [float(np.mean(x)), len(x)] for c, x in sorted(acc.items())}
		out[oc] = e
	return out


def main():
	camp = sys.argv[1]
	date = sys.argv[2] if len(sys.argv) > 2 else datetime.date.today().isoformat()
	D = load_v1() if camp == "v1" else load_v2()
	tr = D["tr"]
	os.makedirs(OUT_OOF, exist_ok=True)
	R = {"date": date, "campaign": camp, "model": D["model"], "rows": len(tr), "cal_cap": Q2.CAL_CAP, "reps": Q2.REPS,
		"n_events": Q2.N, "splits": Q2.N_SPLITS, "threads": T.PARAMS["num_threads"], "variants": {}}
	if camp == "v2":
		R["data"], R["roots"] = D["data"], D["roots"]
	R["bitkey_missing"] = int(tr.bitkey.isna().sum())
	print("coverage", flush=True)
	R["coverage"] = coverage(D["allruns"])
	wn, _ = norm_weights(tr, D["w_raw"])
	R["weights_ess_over_rows"] = ess_ratio(tr, wn)
	classes = sorted(tr.label.unique())
	ones = np.ones(len(tr))
	oofs = {}
	# site: the reference out-of-fold posteriors, same rows
	s = D["site_oof"].set_index("meta_run_id").loc[tr.meta_run_id]
	sc = [c[2:] for c in s.columns if c.startswith("p_")]
	assert sc == classes, (sc, classes)
	P = s[["p_" + c for c in classes]].to_numpy()
	fold = s.fold.to_numpy()
	oofs["site"] = (P, fold, {f: np.where(fold != f)[0] for f in range(T.N_FOLDS)}, False)
	if os.environ.get("SPLIT_REUSE") == "1":
		# out-of-fold posteriors of an earlier run of this script (stage 1 is deterministic)
		for v in VARIANTS[1:]:
			o = pd.read_parquet(os.path.join(OUT_OOF, "oof_%s_%s.parquet" % (camp + Q2.TAG, v))).set_index("meta_run_id").loc[tr.meta_run_id]
			P, fold = o[["p_" + c for c in classes]].to_numpy() - 1e-9, o.fold.to_numpy()
			if v != "wl_run_w":
				oofs[v] = (P, fold, {f: np.where(fold != f)[0] for f in range(T.N_FOLDS)}, False)
				continue
			train_of, dropped = {}, {}
			for wl, g in tr.groupby("meta_workload"):
				cnt = g.label.value_counts()
				dropped[wl] = {c: int(n) for c, n in cnt.items() if n < T.N_FOLDS}
				ok = g.index.to_numpy()[~g.label.isin(dropped[wl]).to_numpy()]
				for f in range(T.N_FOLDS):
					train_of[(wl, f)] = ok[fold[ok] != f]
			oofs[v] = (P, fold, train_of, True)
			R["wl_dropped_classes"] = dropped
		R["stage1_reused"] = True
	else:
		print("run", flush=True)
		oofs["run"] = cv_global(tr, D["feats"], classes, ones) + (False,)
		print("run_w", flush=True)
		oofs["run_w"] = cv_global(tr, D["feats"], classes, wn) + (False,)
		print("wl_run_w", flush=True)
		P, fold, train_of, dropped = cv_per_workload(tr, D["feats"], classes, wn)
		oofs["wl_run_w"] = (P, fold, train_of, True)
		R["wl_dropped_classes"] = dropped
	tasks, frames = [], {}
	for v, (P, fold, train_of, perwl) in oofs.items():
		pred = np.array(classes)[P.argmax(1)]
		R["variants"][v] = {"stage1": stage1_metrics(tr, pred, wn), "leakage": leakage(tr, fold, train_of, perwl)}
		o = oof_frame(D, P, fold, classes)
		if not R.get("stage1_reused") or v == "site":
			o.to_parquet(os.path.join(OUT_OOF, "oof_%s_%s.parquet" % (camp + Q2.TAG, v)), index=False)
		for i, c in enumerate(make_cells(D, o)):
			props, _ = Q.physical_props(D["phys"], c["app"], c["oc"], c["support"])
			tasks.append((v, c, props, "site" if v == "site" else "run", v in ("run_w", "wl_run_w"), 100 + i))
		print(v, {s: (round(x["macro_f1"], 3), round(x["macro_f1_w"], 3)) for s, x in R["variants"][v]["stage1"].items()},
			R["variants"][v]["leakage"]["all"], flush=True)
	q = {}
	with mp.Pool(PROCS) as pool:
		for v, key, res in pool.imap_unordered(simulate, tasks):
			q.setdefault(v, {})[key] = res
	for v in VARIANTS:
		R["variants"][v]["quant_cells"] = q[v]
		R["variants"][v]["quant"] = summarise(q[v])
		print(v, {oc: {m: round(x[m]["tv"], 3) for m in QM} for oc, x in R["variants"][v]["quant"].items()}, flush=True)
	path = os.path.join(T.REPORTS, "split-comparison-%s%s-%s.json" % (camp, Q2.TAG, date))
	json.dump(R, open(path, "w", encoding="utf-8"), indent=1, default=float)
	print("->", path)


if __name__ == "__main__":
	main()
