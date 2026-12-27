#!/usr/bin/env python3
# Quantification, second round (2026-11-25). Same input and estimators as ml/blackwell/quantify.py
# (out-of-fold posteriors of A+xid), four experiments:
#   1. calibration learning curve: calibration subsampled to 25/50/100 % (runs for the run
#      split, sites for the site split), physical scenario, N = 1000; fit TV = a + b / sqrt(n)
#   2. realistic split: calibration and pool share no site (stratified group split, groups =
#      sites, strata = classes); physical scenario with classes only, and with the runs inside
#      each class re-weighted by their liveness weight (bit x time); compared with the run split
#   3. a-priori groups (sums of the fine estimates): TV per group and total; main confusions
#      inside / across groups
#   4. bootstrap that resamples events, calibration runs and sites together: real coverage of
#      the 95 % intervals (site split, physical with site weights)
#
#   OMP_NUM_THREADS=1 ~/thesis/venv-ml/bin/python ml/blackwell/quantify_v2.py [date]
#       -> ml/blackwell/reports/quantify-v2-<date>.json

import datetime, json, multiprocessing as mp, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import quantify as Q  # noqa: E402

N = 1000
REPS = 200
N_SPLITS = 20
FRACS = [0.25, 0.5, 1.0]
TARGET_TV = 0.05
MIN_ROWS, MIN_SITES = 20, 2
# Same calibration size for every campaign (v1 vs v2 comparison of 2026-11-27): at most this
# many calibration rows per class, drawn at random among the calibration rows of the split
CAL_CAP = int(os.environ["QV2_CAL_CAP"]) if os.environ.get("QV2_CAL_CAP") else None
# Outcome cells to quantify: QV2_OC=sdc or crash (interim analysis of 2026-11-29), default both
OC_FLAGS = {"sdc": (1,), "crash": (0,)}.get(os.environ.get("QV2_OC", ""), (1, 0))
TAG = os.environ.get("V2_TAG", "")
BOOT = dict(campaigns=20, boot=200)
METHODS = ["PRIOR", "CC", "PCC", "PACC", "EM"]
GROUPS = {"datapath": ["fp32", "fp64", "fp16", "int", "move", "tc", "sfu", "ld_data", "ld_const"],
	"control": ["pr", "up"], "uniform": ["ur"], "address": ["addr"], "mem_global": ["mem_global"],
	"mem_shared": ["mem_shared"]}
GROUP_OF = {c: g for g, cs in GROUPS.items() for c in cs}
# Crash cells: the int and ld_const destinations that crash are mostly address arithmetic and
# loaded bounds/strides, so they are summed with addr ("address computation"). Labels unchanged.
GROUPS_CRASH = {"datapath": ["fp32", "fp64", "fp16", "move", "tc", "sfu", "ld_data"],
	"address_computation": ["addr", "int", "ld_const"], "control": ["pr", "up"], "uniform": ["ur"],
	"mem_global": ["mem_global"], "mem_shared": ["mem_shared"]}


def groups_for(oc):
	"""A-priori groups of a cell: oc is "sdc" or "crash" (crash/timeout)."""
	return GROUPS if oc == "sdc" else GROUPS_CRASH
CONF_MIN = 0.10  # confusions listed in experiment 3: rate of true a predicted as b


# ---------------------------------------------------------------- data

def load():
	o = pd.read_parquet(Q.OOF)
	r = pd.read_csv(Q.L.RUNS, dtype=str, usecols=["run_id", "liveness_weight"])
	o = o.merge(r, left_on="meta_run_id", right_on="run_id", how="left")
	o["lw"] = pd.to_numeric(o.liveness_weight, errors="coerce")
	return o[o.meta_app.isin(Q.APPS)].reset_index(drop=True)


def cell_data(o, app, sdc, classes):
	d = o[(o.meta_app == app) & (o.f_out_sdc == sdc)]
	rows, sites = d.label.value_counts(), d.groupby("label").meta_site.nunique()
	sup_run = [c for c in classes if rows.get(c, 0) >= MIN_ROWS]
	sup = [c for c in sup_run if sites.get(c, 0) >= MIN_SITES]
	d = d[d.label.isin(sup)].reset_index(drop=True)
	P = d[["p_" + c for c in sup]].to_numpy().copy()
	P = P / P.sum(1, keepdims=True)
	y = d.label.map({c: i for i, c in enumerate(sup)}).to_numpy()
	site = pd.factorize(d.meta_site)[0]
	# site weights: liveness weight of the run; rows without one (memory, most addr runs) get the
	# mean of their class, or 1 if the class has none (= no re-weighting inside that class)
	lw = d.lw.to_numpy().copy()
	for i in range(len(sup)):
		m = y == i
		ok = m & ~np.isnan(lw)
		lw[m & np.isnan(lw)] = lw[ok].mean() if ok.any() else 1.0
	return dict(app=app, oc="sdc" if sdc else "crash", support=sup, P=P, y=y, site=site, lw=lw,
		dropped_one_site={c: int(rows[c]) for c in sup_run if c not in sup},
		rows={c: int(rows[c]) for c in sup}, sites={c: int(sites[c]) for c in sup})


# ---------------------------------------------------------------- splits

def run_split(y, k, rng, frac=1.0):
	"""Half of the runs of each class to calibration, then a fraction of those kept."""
	cal, pool = np.zeros(len(y), bool), np.zeros(len(y), bool)
	for i in range(k):
		w = rng.permutation(np.where(y == i)[0])
		h = len(w) // 2
		cal[w[:max(1, int(round(h * frac)))]] = True
		pool[w[h:]] = True
	return cap(cal, y, k, rng), pool


def cap(cal, y, k, rng):
	"""At most CAL_CAP calibration rows per class."""
	if CAL_CAP is None:
		return cal
	for i in range(k):
		w = np.where(cal & (y == i))[0]
		if len(w) > CAL_CAP:
			cal[rng.choice(w, len(w) - CAL_CAP, replace=False)] = False
	return cal


def site_split(y, site, k, rng, frac=1.0):
	for _ in range(100):  # a site shared by two classes can leave a class on one side only: redraw
		cal, pool = _site_split(y, site, k, rng, frac)
		if all((cal & (y == i)).any() and (pool & (y == i)).any() for i in range(k)):
			return cap(cal, y, k, rng), pool
	raise RuntimeError("no site split with every class on both sides")


def _site_split(y, site, k, rng, frac=1.0):
	"""Stratified group split: the sites of each class are shuffled and dealt to the side with
	fewer rows of that class (each side gets at least one site); no site on both sides. Then a
	fraction of the calibration sites of each class is kept (at least one)."""
	side = {}
	for i in rng.permutation(k):
		ss = [s for s in rng.permutation(np.unique(site[y == i])) if s not in side]
		n = {0: 0, 1: 0}
		for s in np.unique(site[y == i]):
			if s in side:
				n[side[s]] += int(((site == s) & (y == i)).sum())
		for j, s in enumerate(ss):
			if j < 2 and min(n.values()) == 0:
				t = 0 if n[0] == 0 else 1
			else:
				t = 0 if n[0] <= n[1] else 1
			side[s] = t
			n[t] += int(((site == s) & (y == i)).sum())
	sd = np.array([side[s] for s in site])
	cal, pool = sd == 0, sd == 1
	if frac < 1.0:
		keep = np.zeros(len(y), bool)
		for i in range(k):
			ss = rng.permutation(np.unique(site[cal & (y == i)]))
			keep[np.isin(site, ss[:max(1, int(round(len(ss) * frac)))]) & (y == i)] = True
		cal &= keep
	return cal, pool


# ---------------------------------------------------------------- campaigns

def draw(pool, y, cnts, w, rng):
	idx = []
	for i, c in enumerate(cnts):
		if c == 0:
			continue
		p = np.where(pool & (y == i))[0]
		pr = w[p] / w[p].sum() if w is not None and w[p].sum() > 0 else None # all-zero weights (dead sites only): uniform
		idx.append(rng.choice(p, c, replace=True, p=pr))
	return np.concatenate(idx)


def estimate(P, C, ctx):
	e = Q.estimate(P, C, ctx)
	return {m: e[m] for m in METHODS}


def group_matrix(sup, oc="sdc"):
	groups = groups_for(oc)
	of = {c: g for g, cs in groups.items() for c in cs}
	gs = [g for g in groups if any(of[c] == g for c in sup)]
	G = np.zeros((len(sup), len(gs)))
	for i, c in enumerate(sup):
		G[i, gs.index(of[c])] = 1
	return gs, G


def simulate(cell, props, split, frac, weighted, rng, reps=REPS):
	"""Fine and group errors over `reps` campaigns of N events."""
	P, y, k = cell["P"], cell["y"], len(cell["support"])
	cnts = Q.counts_exact(props, N)
	true = cnts / N
	gs, G = group_matrix(cell["support"], cell.get("oc", "sdc"))
	ctxs = []
	for _ in range(N_SPLITS):
		cal, pool = run_split(y, k, rng, frac) if split == "run" else site_split(y, cell["site"], k, rng, frac)
		ctxs.append((Q.context(P, y, cal, k), pool, int(cal.sum())))
	tv = {m: [] for m in METHODS}
	gtv = {m: [] for m in METHODS}
	gae = {m: [] for m in METHODS}
	ae = {m: [] for m in METHODS}
	for r in range(reps):
		(ctx, C), pool, _ = ctxs[r % N_SPLITS]
		# v2 pilot cells carry "sw" (sampling weight of the site-stratified draw): the
		# unweighted v1 draw is per instance, so v2 draws with sw; v1 cells have no sw
		idx = draw(pool, y, cnts, cell["lw"] if weighted else cell.get("sw"), rng)
		est = estimate(P[idx], C[idx], ctx)
		for m in METHODS:
			ae[m].append(np.abs(est[m] - true))
			tv[m].append(0.5 * ae[m][-1].sum())
			g = np.abs(est[m] @ G - true @ G)
			gae[m].append(g)
			gtv[m].append(0.5 * g.sum())
	out = {"cal_rows": float(np.mean([c[2] for c in ctxs])), "true": dict(zip(cell["support"], map(float, true))),
		"groups": gs, "true_groups": dict(zip(gs, map(float, true @ G)))}
	for m in METHODS:
		out[m] = {"tv": Q.interval(tv[m]), "group_tv": Q.interval(gtv[m]),
			"per_class": {c: Q.interval(np.array(ae[m])[:, i]) for i, c in enumerate(cell["support"])},
			"per_group": {g: Q.interval(np.array(gae[m])[:, j]) for j, g in enumerate(gs)}}
	return out


def fit_curve(ns, tvs):
	"""TV = a + b / sqrt(n), least squares; n needed for TARGET_TV (None if a >= target)."""
	X = np.vstack([np.ones(len(ns)), 1 / np.sqrt(ns)]).T
	(a, b), *_ = np.linalg.lstsq(X, np.array(tvs), rcond=None)
	need = (b / (TARGET_TV - a)) ** 2 if a < TARGET_TV and b > 0 else None
	return {"a": float(a), "b": float(b), "n_needed": float(need) if need else None}


def confusions(cell, props):
	"""Hard OOF confusion of the cell (all rows): pairs with rate >= CONF_MIN, and the share of
	the misclassified mass (physical proportions) that stays inside the a-priori groups."""
	P, y, sup = cell["P"], cell["y"], cell["support"]
	of = {c: g for g, cs in groups_for(cell.get("oc", "sdc")).items() for c in cs}
	M = Q.hard_matrix(P, y, len(sup))
	pairs = []
	for a in range(len(sup)):
		for b in range(len(sup)):
			if a != b and M[a, b] >= CONF_MIN:
				pairs.append({"true": sup[a], "pred": sup[b], "rate": float(M[a, b]),
					"inside": of[sup[a]] == of[sup[b]]})
	pairs.sort(key=lambda p: -p["rate"])
	mis = inside = 0.0
	for a in range(len(sup)):
		for b in range(len(sup)):
			if a != b:
				mis += props[a] * M[a, b]
				inside += props[a] * M[a, b] * (of[sup[a]] == of[sup[b]])
	return {"pairs": pairs, "misclassified_mass": float(mis), "inside_share": float(inside / mis) if mis else None}


# ---------------------------------------------------------------- experiment 4

def strat_site_resample(mask, y, site, k, rng):
	"""Indices of a cluster bootstrap of the rows in mask: sites resampled with replacement
	inside each class."""
	out = []
	for i in range(k):
		rows = np.where(mask & (y == i))[0]
		ss = np.unique(site[rows])
		for s in rng.choice(ss, len(ss), replace=True):
			out.append(rows[site[rows] == s])
	return np.concatenate(out)


def boot_task(args):
	cell, props, seed = args
	rng = np.random.default_rng(seed)
	P, y, site, k = cell["P"], cell["y"], cell["site"], len(cell["support"])
	cnts = Q.counts_exact(props, N)
	true = cnts / N
	cal, pool = site_split(y, site, k, rng)
	ctx, C = Q.context(P, y, cal, k)
	idx = draw(pool, y, cnts, cell["lw"], rng)
	full = {m: [] for m in ["PACC", "EM"]}
	ev = {m: [] for m in ["PACC", "EM"]}
	cal_idx = np.where(cal)[0]
	ev_sites = np.unique(site[idx])
	for _ in range(BOOT["boot"]):
		# events: resampled by site (all events of a drawn site), as in the campaign
		e = np.concatenate([idx[site[idx] == s] for s in rng.choice(ev_sites, len(ev_sites), replace=True)])
		# campaign-only bootstrap (as in quantify.py, by site here): calibration fixed
		est = Q.estimate(P[e], C[e], ctx)
		for m in ev:
			ev[m].append(est[m])
		# full: calibration rows resampled by site inside each class, matrix and calibrator refitted
		b = strat_site_resample(cal, y, site, k, rng)
		ctx_b, Cb_all = Q.context(  # calibrator fitted on b, applied to the events e
np.vstack([P[b], P[e]]), np.concatenate([y[b], y[e]]),
			np.concatenate([np.ones(len(b), bool), np.zeros(len(e), bool)]), k)
		est = Q.estimate(P[e], Cb_all[len(b):], ctx_b)
		for m in full:
			full[m].append(est[m])
	res = {}
	for name, B in (("full", full), ("events_only", ev)):
		for m, v in B.items():
			lo, hi = np.percentile(np.array(v), [2.5, 97.5], axis=0)
			res["%s|%s" % (name, m)] = {"hit": ((lo <= true + 1e-12) & (true <= hi + 1e-12)).tolist(), "width": (hi - lo).tolist()}
	return cell["app"] + "|" + cell["oc"], res


# ---------------------------------------------------------------- main

def cell_task(args):
	cell, phys, seed = args
	rng = np.random.default_rng(seed)
	sup = cell["support"]
	pphys, dropped = Q.physical_props(phys, cell["app"], cell["oc"], sup)
	k = len(sup)
	uni = np.full(k, 1 / k)
	out = {"support": sup, "rows": cell["rows"], "sites": cell["sites"], "dropped_one_site": cell["dropped_one_site"],
		"physical_props": dict(zip(sup, map(float, pphys))), "physical_dropped": dropped}
	if k < 2:
		out["skipped"] = "fewer than 2 classes with >= %d sites" % MIN_SITES
		return cell["app"] + "|" + cell["oc"], out
	# 1. learning curve (class-only physical weights)
	out["curve"] = {}
	for split in ["run", "site"]:
		cur = {f: simulate(cell, pphys, split, f, False, rng) for f in FRACS}
		ns = [cur[f]["cal_rows"] / k for f in FRACS]
		out["curve"][split] = {"cal_rows_per_class": ns,
			**{m: {"tv": [cur[f][m]["tv"][0] for f in FRACS], "fit": fit_curve(ns, [cur[f][m]["tv"][0] for f in FRACS])}
				for m in ["PACC", "EM"]}}
	# 2 + 3. splits x weights, physical and uniform
	out["configs"] = {}
	for split in ["run", "site"]:
		for weighted in [False, True]:
			out["configs"]["%s|physical|%s" % (split, "sites" if weighted else "classes")] = simulate(cell, pphys, split, 1.0, weighted, rng)
		out["configs"]["%s|uniform|classes" % split] = simulate(cell, uni, split, 1.0, False, rng)
	out["confusions"] = confusions(cell, pphys)
	return cell["app"] + "|" + cell["oc"], out


def main():
	date = sys.argv[1] if len(sys.argv) > 1 else datetime.date.today().isoformat()
	o = load()
	classes = [c[2:] for c in o.columns if c.startswith("p_")]
	phys = Q.physical(json.load(open(Q.COV, encoding="utf-8")), Q._runs_by_app())
	cells = [cell_data(o, app, sdc, classes) for app in Q.APPS for sdc in OC_FLAGS]
	R = {"date": date, "oc": os.environ.get("QV2_OC", "all"), "n": N, "reps": REPS, "splits": N_SPLITS, "fracs": FRACS, "groups": GROUPS, "groups_crash": GROUPS_CRASH, "cal_cap": CAL_CAP, "boot": BOOT,
		"cells": {}, "coverage": {}}
	with mp.Pool(min(16, os.cpu_count())) as pool:
		for key, res in pool.imap_unordered(cell_task, [(c, phys, 100 + i) for i, c in enumerate(cells)]):
			R["cells"][key] = res
			print("cell", key, flush=True)
		tasks = []
		for i, c in enumerate(cells):
			if len(c["support"]) < 2:
				continue
			props, _ = Q.physical_props(phys, c["app"], c["oc"], c["support"])
			tasks += [(c, props, 10000 * (i + 1) + j) for j in range(BOOT["campaigns"])]
		acc = {}
		for key, res in pool.imap_unordered(boot_task, tasks):
			for name, v in res.items():
				a = acc.setdefault(key, {}).setdefault(name, {"hit": [], "width": []})
				a["hit"] += v["hit"]
				a["width"] += v["width"]
		for key, v in acc.items():
			R["coverage"][key] = {name: {"coverage": float(np.mean(x["hit"])), "mean_width": float(np.mean(x["width"])),
				"per_class": np.mean(np.array(x["hit"]).reshape(-1, len(R["cells"][key]["support"])), 0).tolist()}
				for name, x in v.items()}
			print("coverage", key, {n: round(x["coverage"], 2) for n, x in R["coverage"][key].items()}, flush=True)
	json.dump(R, open(os.path.join(Q.REPORTS, "quantify-v2%s-%s.json" % (TAG, date)), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
	main()
