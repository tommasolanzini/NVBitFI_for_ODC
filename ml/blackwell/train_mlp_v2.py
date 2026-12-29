#!/usr/bin/env python3
# MLP against GBDT on the v2 final dataset (A+xid+v2 features, with and without the workload
# one-hot fw_), same outer folds and same held-out sites for every model (ml/cv.py).
#
#   python ml/blackwell/train_mlp_v2.py [all|estimate|train|quant|report] [date]
#
# Grid: {GBDT, MLP} x {uni, sep}: uni = one model on all the rows (the outcome is an input
# feature), sep = one model for the SDC rows and one for the crash + timeout rows. MLP with
# architectures A (128-64) and B (128-64-32), 5 seeds, mean of the probabilities. gbdt_uni is the
# reference model of train_v2.py. avg = mean of the probabilities of the best GBDT and the best MLP,
# both chosen on the loss of the held-out sites, never on the test folds. avg_uni = the same with
# gbdt_uni and the best MLP uni: added after seeing the results of the grid (exploratory).
#
# Order: with fw_ first (reference, MLP uni A, MLP sep A, GBDT sep, MLP uni B, MLP sep B, avg,
# quantification), then the same without fw_. Each configuration is written as soon as it is
# done and skipped if it is already there; one that fails is logged and the next one starts.
#
# Outputs, under paths.REPORTS (THESIS_DATA):
#   oof_v2-final_mlp-v1_<config>.parquet   out-of-fold probabilities, format of train_v2.py
#   mlp-v1/<config>.json, val_<config>.parquet, emb_<config>.npy, models_<config>.pt
#       times and losses, probabilities on the held-out sites (row, fold), OOF embeddings
#       (rows of the OOF, seeds, dim) float32, networks + preprocessing of every fold
#   mlp-v1/quant_<config>.json             quantification
#   mlp-v1/progress.log, errors.jsonl      log
#   mlp-v1-<date>.json                     numbers of the report ml/blackwell/reports/mlp-v1-<date>.md
#
# Quantification: the protocol of groups_injector_v2.py / quantify_v2_pilot.py (site split, site
# weights, at most 150 calibration rows per class), same seeds, so every model sees the same campaigns
# and gbdt_uni must give back the numbers of quantify-v2-pilot-final-A_xid_v2-2026-12-03.json.

import datetime, functools, json, multiprocessing as mp, os, sys, time, traceback
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))  # ml/
import cv  # noqa: E402
import paths as P  # noqa: E402

OUT = P.reports("mlp-v1")
DATA = P.data("stage1_v2_final.parquet")
REF_QUANT = "quantify-v2-pilot-final-A_xid_v2-2026-12-03.json"
REF_OOF = "oof_v2-final_A_xid_v2.parquet"
MIN_ROWS = 10  # as train_v2.py
N_BOOT = 1000
MODELS = ["gbdt_uni", "mlp_uni_A", "mlp_sep_A", "gbdt_sep", "mlp_uni_B", "mlp_sep_B"]
AVGS = ["avg", "avg_uni"]
FEATS = ["fw", "nofw"]
SUBSETS = ("sdc", "crash")
NAMES = {"gbdt_uni": "GBDT unica (rif.)", "gbdt_sep": "GBDT separata", "mlp_uni_A": "MLP unica A", "mlp_sep_A": "MLP separata A",
	"mlp_uni_B": "MLP unica B", "mlp_sep_B": "MLP separata B", "avg": "media GBDT+MLP",
	"avg_uni": "media delle uniche (post-hoc)"}


# ---------------------------------------------------------------- files, log
def out(*p):
	return os.path.join(OUT, *p)


def oof_path(cfg):
	return P.reports("oof_v2-final_mlp-v1_%s.parquet" % cfg)


def log(msg):
	line = "%s %s" % (datetime.datetime.now().strftime("%F %T"), msg)
	print(line, flush=True)
	with open(out("progress.log"), "a", encoding="utf-8") as f:
		f.write(line + "\n")


def jread(path):
	with open(path, encoding="utf-8") as f:
		return json.load(f)


def jwrite(obj, path):
	"""Written whole or not at all: the json marks a configuration as done."""
	with open(path + ".tmp", "w", encoding="utf-8") as f:
		json.dump(obj, f, indent=1, default=float)
	os.replace(path + ".tmp", path)


def attempt(what, done, fn):
	"""Run fn unless the file done exists; an error is recorded and does not stop the rest."""
	if os.path.isfile(done):
		log("skip %s (already done)" % what)
		return True
	log("start %s" % what)
	t = time.time()
	try:
		fn()
	except Exception as e:
		log("FAILED %s after %.0f s: %r" % (what, time.time() - t, e))
		with open(out("errors.jsonl"), "a", encoding="utf-8") as f:
			f.write(json.dumps({"when": datetime.datetime.now().isoformat(timespec="seconds"), "what": what, "error": repr(e), "traceback": traceback.format_exc()}) + "\n")
		return False
	log("done %s in %.0f s" % (what, time.time() - t))
	return True


# ---------------------------------------------------------------- data
@functools.lru_cache(1)
def data():
	full = pd.read_parquet(DATA)
	cnt, sites = full.label.value_counts(), full.groupby("label").meta_site.nunique()
	classes = sorted(c for c in cnt.index if cnt[c] >= MIN_ROWS and sites[c] >= 2)
	tr = full[full.label.isin(classes)].reset_index(drop=True)
	f = [c for c in tr.columns if c.startswith("f_") and not c.startswith(("f_v2_", "f_cd_"))]
	v2 = [c for c in tr.columns if c.startswith("f_v2_")]
	fw = [c for c in tr.columns if c.startswith("fw_")]
	y = cv.encode(tr.label, classes)
	sdc = (tr.f_out_sdc == 1).to_numpy()
	return dict(tr=tr, classes=classes, y=y, feats={"fw": f + fw + v2, "nofw": f + v2}, masks={"sdc": sdc, "crash": ~sdc},
		splits=cv.make_splits(y, tr.meta_site.to_numpy()))


# ---------------------------------------------------------------- 1. training
def factory(model):
	if model.startswith("gbdt"):
		import gbdt
		return gbdt.GBDT
	import mlp
	return functools.partial(mlp.MLP, hidden=mlp.ARCH[model[-1]], seeds=mlp.SEEDS)


def parts(model):
	"""Row subsets with a model of their own."""
	D = data()
	return {"all": np.ones(len(D["y"]), bool)} if "_uni" in model else D["masks"]


def save_probs(cfg, proba, fold, val):
	D = data()
	tr = D["tr"]
	oof = tr[[c for c in tr.columns if c.startswith("meta_")] + ["label", "f_out_sdc"]].copy()
	oof["fold"] = fold
	for i, c in enumerate(D["classes"]):
		oof["p_" + c] = proba[:, i]
	assert not np.isnan(proba).any() and (fold >= 0).all()
	oof.to_parquet(oof_path(cfg), index=False)
	val = val.sort_values(["fold", "row"]).reset_index(drop=True)
	val.to_parquet(out("val_%s.parquet" % cfg), index=False)


def train(cfg):
	D = data()
	model, fs = cfg.rsplit("_", 1)
	X, y, k = D["tr"][D["feats"][fs]], D["y"], len(D["classes"])
	t0 = time.time()
	proba, fold = np.full((len(y), k), np.nan), np.full(len(y), -1)
	val, info, states, emb = [], {}, {}, None
	for part, mask in parts(model).items():
		r = cv.cross_val(factory(model), X, y, None, k, splits=cv.restrict(D["splits"], mask))
		proba[mask], fold[mask] = r.proba[mask], r.fold[mask]
		info[part] = {"best_iteration": r.iters, "rows": int(mask.sum())}
		for f, (m, s) in enumerate(zip(r.models, r.splits)):
			v = pd.DataFrame(m.predict_proba(X.iloc[s.val]), columns=["p_" + c for c in D["classes"]])
			v.insert(0, "row", s.val)
			v.insert(1, "fold", f)
			val.append(v)
			if model.startswith("mlp"):
				e = m.embed(X.iloc[s.test])
				if emb is None:
					emb = np.full((len(y),) + e.shape[1:], np.nan, np.float32)
				emb[s.test] = e
				states["%s|%d" % (part, f)] = m.state()
		if model.startswith("mlp"):
			info[part]["val_loss"] = [m.val_loss for m in r.models]
			info[part]["inputs"] = [len(m.prep.mean) + int(m.prep.has_missing.sum()) for m in r.models]
	save_probs(cfg, proba, fold, pd.concat(val))
	if emb is not None:
		import torch
		assert not np.isnan(emb).any()
		np.save(out("emb_%s.npy" % cfg), emb)
		torch.save({"features": D["feats"][fs], "classes": D["classes"], "models": states}, out("models_%s.pt" % cfg))
	jwrite({"config": cfg, "features": len(D["feats"][fs]), "parts": info, "seconds": time.time() - t0}, out(cfg + ".json"))


def load(cfg):
	"""(OOF probabilities, fold, held-out table) of a configuration, rows of data()."""
	D = data()
	cols = ["p_" + c for c in D["classes"]]
	o = pd.read_parquet(oof_path(cfg), columns=["meta_run_id", "fold"] + cols)
	assert (o.meta_run_id == D["tr"].meta_run_id).all()
	return o[cols].to_numpy(), o.fold.to_numpy(), pd.read_parquet(out("val_%s.parquet" % cfg))


def available(fs, avg=True):
	return [m for m in MODELS + (AVGS if avg else []) if os.path.isfile(out("%s_%s.json" % (m, fs)))]


def val_losses(cfg):
	"""{subset: [loss of the held-out sites per fold]}: class weights balanced inside the subset, the
	same rows and weights for every configuration, so uni and sep are comparable."""
	D = data()
	_, _, v = load(cfg)
	res = {}
	for s in SUBSETS:
		res[s] = []
		for f in range(cv.N_FOLDS):
			x = v[(v.fold == f) & D["masks"][s][v.row]]
			yv = D["y"][x.row]
			res[s].append(cv.log_loss(x.iloc[:, 2:].to_numpy(), yv, cv.balanced_weights(yv, len(D["classes"]))))
	return res


def select(fs):
	"""Best MLP and best GBDT by the mean held-out loss (mean of SDC and crash), and the winners per fold."""
	L = {m: val_losses("%s_%s" % (m, fs)) for m in available(fs, avg=False)}
	score = {m: float(np.mean([np.mean(l[s]) for s in SUBSETS])) for m, l in L.items()}
	fams = {fam: [m for m in L if m.startswith(fam)] for fam in ("mlp", "gbdt", "mlp_uni", "mlp_sep")}
	return {"loss": L, "score": score, "best": {fam: min(ms, key=score.get) for fam, ms in fams.items() if ms},
		"per_fold": {fam: [min(ms, key=lambda m: np.mean([L[m][s][f] for s in SUBSETS])) for f in range(cv.N_FOLDS)] for fam, ms in fams.items() if ms}}


def average(name, fs):
	best = select(fs)["best"]
	a, b = (best["gbdt"], best["mlp"]) if name == "avg" else ("gbdt_uni", best["mlp_uni"])
	(pa, fold, va), (pb, fb, vb) = load("%s_%s" % (a, fs)), load("%s_%s" % (b, fs))
	assert (fold == fb).all() and (va[["row", "fold"]] == vb[["row", "fold"]]).all().all()
	cols = list(va.columns[2:])
	va[cols] = (va[cols] + vb[cols]) / 2
	save_probs("%s_%s" % (name, fs), (pa + pb) / 2, fold, va)
	jwrite({"config": "%s_%s" % (name, fs), "members": [a, b], "seconds": 0.0}, out("%s_%s.json" % (name, fs)))


def estimate():
	"""Time of one fold of each model, scaled to the whole grid."""
	D = data()
	X, y, k = D["tr"][D["feats"]["fw"]], D["y"], len(D["classes"])
	res, total = {}, 0.0
	for model in MODELS:
		t = time.time()
		for mask in parts(model).values():
			s = cv.restrict(D["splits"], mask)[0]
			cv.fit_split(factory(model), X, y, k, s.fit, s.val)
		dt = time.time() - t
		res[model] = dt * cv.N_FOLDS
		log("estimate %s: %.1f s per fold -> %.1f min" % (model, dt, res[model] / 60))
	total = sum(res.values()) * len(FEATS)
	log("estimate, whole training grid (with and without fw_): %.0f min" % (total / 60))
	jwrite({"seconds_per_config": res, "total_seconds": total}, out("estimate.json"))


# ---------------------------------------------------------------- 2. quantification
def quant_cell(args):
	"""Fine, INJECTOR and MITIGATION errors of the config site|physical|sites, with the random
	stream of quantify_v2.cell_task: the simulations before it only advance the generator."""
	import groups_injector_v2 as GI
	Q, Q2 = GI.Q, GI.Q2
	cell, phys, seed = args
	rng = np.random.default_rng(seed)
	sup, k = cell["support"], len(cell["support"])
	key = cell["app"] + "|" + cell["oc"]
	if k < 2:
		return key, {"support": sup, "skipped": True}
	props, _ = Q.physical_props(phys, cell["app"], cell["oc"], sup)
	keep = Q.context, Q2.estimate
	try:
		Q.context = lambda P_, y, o, g: (None, P_)
		Q2.estimate = lambda P_, C, ctx: {m: np.zeros(k) for m in Q2.METHODS}
		for split in ("run", "site"):
			for f in Q2.FRACS:
				Q2.simulate(cell, props, split, f, False, rng)
		uni = np.full(k, 1 / k)
		for split, p, w in (("run", props, False), ("run", props, True), ("run", uni, False), ("site", props, False)):
			Q2.simulate(cell, p, split, 1.0, w, rng)
		Q.context, rec = keep[0], []

		def estimate_rec(P_, C, ctx):
			e = keep[1](P_, C, ctx)
			rec.append(e["EM"])
			return e
		Q2.estimate = estimate_rec
		r = Q2.simulate(cell, props, "site", 1.0, True, rng)
	finally:
		Q.context, Q2.estimate = keep
	true, E = np.array([r["true"][c] for c in sup]), np.array(rec)
	res = {"support": sup, "true": r["true"]}
	for name, G in (("fine", np.eye(k)), ("injector", GI.gmatrix(sup, GI.INJECTOR)[1]),
			("mitigation", GI.gmatrix(sup, GI.MIT if cell["oc"] == "sdc" else GI.MIT_CRASH)[1])):
		res[name] = (0.5 * np.abs(E @ G - true @ G).sum(1)).tolist()  # TV of each campaign
	return key, res


def quantify(cfg):
	import groups_injector_v2 as GI  # sets the environment of the final quantification
	Q, Q2, QP = GI.Q, GI.Q2, GI.QP
	assert Q2.CAL_CAP == 150 and QP.SITE_W and Q2.TAG == "-final"
	t0 = time.time()
	o = QP.load("mlp-v1_" + cfg, QP.PILOT)
	classes = [c[2:] for c in o.columns if c.startswith("p_")]
	phys = QP.physical_v2(QP.PILOT, pd.read_parquet(QP.STAGE1.replace(".parquet", "_allruns.parquet")))
	Q2.Q.APPS = QP.APPS
	cells = [QP.cell_data(o, app, sdc, classes) for app in QP.APPS for sdc in Q2.OC_FLAGS]
	R = {"config": cfg, "cells": {}, "coverage": {}}
	tasks = []
	for i, c in enumerate(cells):
		if len(c["support"]) >= 2:
			props, _ = Q.physical_props(phys, c["app"], c["oc"], c["support"])
			tasks += [(c, props, 10000 * (i + 1) + j) for j in range(Q2.BOOT["campaigns"])]
	with mp.Pool(min(16, os.cpu_count())) as pool:
		for key, res in pool.imap_unordered(quant_cell, [(c, phys, 100 + i) for i, c in enumerate(cells)]):
			R["cells"][key] = res
		acc = {}
		for key, res in pool.imap_unordered(GI.boot_task, tasks):
			for name, v in res.items():
				if name.endswith("|EM"):
					a = acc.setdefault(key, {}).setdefault(name[:-3], {"hit": [], "width": []})
					a["hit"] += v["hit"]
					a["width"] += v["width"]
	for key, v in acc.items():
		R["coverage"][key] = {n: {"coverage": float(np.mean(x["hit"])), "width": float(np.mean(x["width"]))} for n, x in v.items()}
	R["seconds"] = time.time() - t0
	jwrite(R, out("quant_%s.json" % cfg))


LEVELS = ("fine", "injector", "mitigation")


def quant_view(cfg, ref=None):
	"""Means over the cells; with ref, the paired TV difference (same campaigns) and its 95% range."""
	p = out("quant_%s.json" % cfg)
	if not os.path.isfile(p):
		return None
	R = jread(p)
	res = {}
	for s in SUBSETS:
		ks = [k for k, c in R["cells"].items() if k.endswith("|" + s) and not c.get("skipped")]
		res[s] = {"cells": len(ks)}
		for n in LEVELS:
			tv = np.mean([R["cells"][k][n] for k in ks], 0)
			e = {"tv": float(tv.mean()), "coverage": float(np.mean([R["coverage"][k][n]["coverage"] for k in ks])),
				"width": float(np.mean([R["coverage"][k][n]["width"] for k in ks]))}
			if ref:
				d = tv - np.mean([ref["cells"][k][n] for k in ks], 0)
				e["d_tv"], e["d_ci"] = float(d.mean()), cv.ci(d)
			res[s][n] = e
	res["seconds"] = R["seconds"]
	return res


def quant_check():
	"""gbdt_uni_fw against the known json of the final report, cell by cell."""
	p = out("quant_gbdt_uni_fw.json")
	if not os.path.isfile(p):
		return None
	R, K = jread(p), jread(P.reports(REF_QUANT))
	ks = [k for k, c in R["cells"].items() if not c.get("skipped")]
	return {"cells": len(ks),
		"max_tv": max(abs(np.mean(R["cells"][k]["fine"]) - K["cells"][k]["configs"]["site|physical|sites"]["EM"]["tv"][0]) for k in ks),
		"max_mitigation": max(abs(np.mean(R["cells"][k]["mitigation"]) - K["cells"][k]["configs"]["site|physical|sites"]["EM"]["group_tv"][0]) for k in ks),
		"max_coverage": max(abs(R["coverage"][k]["fine"]["coverage"] - K["coverage"][k]["full|EM"]["coverage"]) for k in ks),
		"max_width": max(abs(R["coverage"][k]["fine"]["width"] - K["coverage"][k]["full|EM"]["mean_width"]) for k in ks)}


# ---------------------------------------------------------------- 3. classification, calibration
def calibrated(cfg):
	"""OOF after temperature scaling: one T per trained model (fold, and subset if sep), fitted on
	its held-out sites."""
	D = data()
	model, fs = cfg.rsplit("_", 1)
	Pr, fold, v = load(cfg)
	if model == "avg":
		sep = any("_sep" in m for m in jread(out(cfg + ".json"))["members"])
		model = "avg_sep" if sep else "avg_uni"
	C, T = np.full_like(Pr, np.nan), {}
	for part, mask in parts(model).items():
		T[part] = []
		for f in range(cv.N_FOLDS):
			x = v[(v.fold == f) & mask[v.row]]
			t = cv.fit_temperature(x.iloc[:, 2:].to_numpy(), D["y"][x.row])
			te = mask & (fold == f)
			C[te] = cv.apply_temperature(Pr[te], t)
			T[part].append(t)
	return Pr, C, T


def evaluate(fs):
	D = data()
	names, y, k = available(fs), D["y"], len(D["classes"])
	R = {"models": {m: {} for m in names}, "select": select(fs)}
	probs = {}
	for m in names:
		a, c, T = calibrated("%s_%s" % (m, fs))
		probs[m] = (a, c)
		R["models"][m]["T"] = T
	sel = {fam: ms for fam, ms in R["select"]["per_fold"].items() if fam == "mlp"}
	if sel:  # strictly nested choice: in each fold the MLP that wins on that fold's own held-out sites
		fold = load("%s_%s" % (names[0], fs))[1]
		R["nested_mlp"] = {}
		pn = np.empty_like(probs[names[0]][0])
		for f, m in enumerate(sel["mlp"]):
			pn[fold == f] = probs[m][0][fold == f]
	for s in SUBSETS:
		idx = np.flatnonzero(D["masks"][s])
		ys = y[idx]
		full = np.ones(k, bool)
		pred = {m: probs[m][0][idx].argmax(1) for m in names}
		conf = {m: [q[idx].max(1) for q in probs[m]] for m in names}
		if sel:
			R["nested_mlp"][s] = dict(zip(("macro_f1", "accuracy"), cv.fast_scores(ys, pn[idx].argmax(1), k, full)[:2]))

		def stat(rows):
			r, yr = {}, ys[rows]
			for m in names:
				pr = pred[m][rows]
				mf, acc, f1, pres = cv.fast_scores(yr, pr, k, full)
				r[(m, "macro_f1")], r[(m, "accuracy")], r[(m, "f1")] = mf, acc, np.where(pres, f1, np.nan)
				for i, n in enumerate(("ece", "ece_cal")):
					r[(m, n)] = cv.ece_from(conf[m][i][rows], pr == yr)
			return r
		B, nsites = cv.site_bootstrap(stat, D["tr"].meta_site.to_numpy()[idx], N_BOOT, np.random.default_rng(cv.SEED))
		pt = stat(np.arange(len(idx)))
		for m in names:
			e = {"n": len(idx), "sites": nsites}
			for n in ("macro_f1", "accuracy", "ece", "ece_cal"):
				e[n], e[n + "_ci"] = float(pt[(m, n)]), cv.ci(B[(m, n)])
			for i, n in enumerate(("nll", "nll_cal")):
				e[n] = cv.log_loss(probs[m][i][idx], ys)
			e["f1"] = {c: float(v) for c, v in zip(D["classes"], pt[(m, "f1")]) if v == v}
			for base in ("gbdt_uni", "gbdt_sep"):
				if base in names and m != base:
					e["vs_" + base] = {n: {"d": float(pt[(m, n)] - pt[(base, n)]), "ci": cv.ci(B[(m, n)] - B[(base, n)])}
						for n in ("macro_f1", "accuracy", "ece", "ece_cal")}
					dd = B[(m, "f1")] - B[(base, "f1")]
					e["vs_" + base]["f1"] = {c: {"d": float(pt[(m, "f1")][i] - pt[(base, "f1")][i]),
						"ci": cv.ci(dd[:, i])} for i, c in enumerate(D["classes"]) if c in e["f1"]}
			R["models"][m][s] = e
	ref = jread(out("quant_gbdt_uni_%s.json" % fs)) if os.path.isfile(out("quant_gbdt_uni_%s.json" % fs)) else None
	R["quant"] = {m: quant_view("%s_%s" % (m, fs), ref) for m in names}
	return R


# ---------------------------------------------------------------- report
def main():
	args = sys.argv[1:]
	what = args[0] if args else "all"
	date = args[1] if len(args) > 1 else datetime.date.today().isoformat()
	os.makedirs(OUT, exist_ok=True)
	if os.name == "nt":  # no sleep while this process runs (not a system setting: ends with it)
		import ctypes
		ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
	log("=== %s %s, pid %d" % (what, date, os.getpid()))
	if what == "estimate" or what == "all" and not os.path.isfile(out("estimate.json")):
		estimate()
	for fs in FEATS:
		if what in ("all", "train"):
			for m in MODELS:
				attempt("train %s_%s" % (m, fs), out("%s_%s.json" % (m, fs)), functools.partial(train, "%s_%s" % (m, fs)))
			for m in AVGS:
				attempt("average %s_%s" % (m, fs), out("%s_%s.json" % (m, fs)), functools.partial(average, m, fs))
		if what in ("all", "quant"):
			for m in available(fs):
				attempt("quantify %s_%s" % (m, fs), out("quant_%s_%s.json" % (m, fs)), functools.partial(quantify, "%s_%s" % (m, fs)))
		if what in ("all", "report"):
			import mlp_v2_report
			done = out("no-such-file")  # always redone
			attempt("report", done, functools.partial(mlp_v2_report.write, date))
	log("=== end")


if __name__ == "__main__":
	main()
