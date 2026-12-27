#!/usr/bin/env python3
# Quantification of the v2 pilot with THE SAME protocol as ml/blackwell/quantify_v2.py (calibration
# learning curve, run split and site split, class and site weights, a-priori groups, full
# bootstrap), on the out-of-fold posteriors of ml/blackwell/train_v2.py.
#
#   OMP_NUM_THREADS=1 ~/thesis/venv-ml/bin/python ml/blackwell/quantify_v2_pilot.py <variant> [date]
#       variant: A_xid (v1 features on the v2 workloads) or A_xid_v2 (with the new signatures)
#       -> ml/blackwell/reports/quantify-v2-pilot-<variant>-<date>.json
#
# What changes with v2, and how the protocol is kept:
#   - Runs are drawn per static site (v2_lists.py), not per dynamic instance. Each run has a
#     sampling weight w = S n_p / N. "Class weights" (v1: runs drawn uniformly inside a class,
#     i.e. per instance) is reproduced by drawing the pool rows with probability w; "site
#     weights" (v1: liveness weight) by w x liveness weight. Calibration rows stay unweighted,
#     as in v1.
#   - Physical proportions (bits x time of each structure x P(outcome | class)) from the same
#     ingredients as ml/blackwell/quantify.py, measured on the v2 workloads without ncu:
#       GPR, PR, UR, UP: liveness tool (live share of the register file per launch, resident
#         warps), launches weighted by their duration (kernel-timing.json of the memory
#         profile, host-timed, FI_TIMING)
#       global: 8 x allocated bytes (all buffers live for the whole pass, canaries included)
#       shared: windows / run seconds of exposure-shared.json, as v1
#       GPR split by unit: instances of each GPR stratum x mean liveness weight per instance
#       addr share: instances of the addr stratum / (addr + gp group instances)
#       P(outcome | class): rates weighted by the sampling weight (per-instance rates)
#   QV2_WEIGHTS=site (final analysis, 2026-12-03, pilot + full + top-up): the site is the
#     stratum (ml/blackwell/build_dataset_v2.py meta_ss_*): sw = meta_ss_weight (per instance), lw =
#     meta_ss_live_weight (bit x time of the site / runs of the site; memory rows: 1); the GPR
#     split by unit is the live bit x time of each stratum, all its sites (meta_stratum_W),
#     instead of instances x mean sampled liveness; P(outcome | class) weighted by sw.

import datetime, glob, json, multiprocessing as mp, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ML = os.path.dirname(HERE)  # ml/
ROOT = os.path.dirname(ML)
sys.path.insert(0, HERE)
sys.path.insert(0, ML)  # labels
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import quantify as Q  # noqa: E402
import quantify_v2 as Q2  # noqa: E402
import liveness_report as lr  # noqa: E402
import paths as P  # noqa: E402

PILOT = os.environ.get("V2_ROOT", P.logs("pilot-v2-2026-11-25"))
STAGE1 = os.environ.get("STAGE1_V2", P.data("stage1_v2.parquet"))
APPS = ["gemm_smem", "gemm_tc", "cnn_v2", "attention", "spmv", "stencil2d", "reduce"]
GPR_CLASSES = ["fp32", "fp64", "fp16", "tc", "sfu", "int", "move", "ld_data", "ld_const"]
MAX_WARPS = 48
SITE_W = os.environ.get("QV2_WEIGHTS", "") == "site"


def short(k):
	return k.split("(")[0].split(" ")[-1]


def physical_v2(root, allruns):
	out = {}
	for app in APPS:
		recs = lr.load("%s/liveness/%s/liveness.jsonl" % (root, app))
		tpath = "%s/profiles/mem-%s/kernel-timing.json" % (root, app)
		timing = json.load(open(tpath, encoding="utf-8")) if os.path.isfile(tpath) else {}
		dur = np.array([timing.get(short(r["kernel"]), {}).get("mean_us", 1.0) for r in recs])
		w = dur / dur.sum()
		gpr = pr = ur = up = 0.0
		for wi, r in zip(w, recs):
			rf = lr.rf_share(r)
			occ = min(rf["mean_resident_warps_per_sm"] / MAX_WARPS, 1.0)
			o = lr.occupancy(r)
			gpr += wi * rf["live_share"]
			pr += wi * occ * o["PR"]["share_cycles_all"]
			ur += wi * occ * o["UR"]["share_cycles_used"]
			up += wi * occ * o["UP"]["share_cycles_all"]
		alloc = json.load(open(P.apps_data(app, "golden_alloc.json"), encoding="utf-8"))
		e = {"GPR": Q.N_SM * Q.GPR_BITS * gpr, "PR": Q.N_SM * Q.PR_BITS * pr, "UR": Q.N_SM * Q.UR_BITS * Q.UR_USED * ur,
			"UP": Q.N_SM * Q.UP_BITS * up, "global": 8.0 * sum(b["bytes"] + 2 * alloc["canary"] for b in alloc["buffers"])}
		spath = "%s/profiles/mem-%s/exposure-shared.json" % (root, app)
		sh = json.load(open(spath, encoding="utf-8")).get("gpu") if os.path.isfile(spath) else None
		e["shared"] = sh["exposure_bit_s"]["windows"] / sh["exposure_bit_s"]["run_seconds"] if sh else 0.0
		g = allruns[(allruns.meta_app == app) & (allruns.meta_valid == 1)]
		reg = g[g.meta_injector == "reg"]
		# instances per stratum: N of the stratum, from the list (same for every run of the cell)
		inst = reg.groupby("meta_stratum").meta_stratum_instances.first()
		gp = reg[reg.meta_stratum.isin(GPR_CLASSES)].copy()
		if SITE_W:
			share = {c: float(x.meta_stratum_W.iloc[0]) for c, x in gp.groupby("meta_stratum")}
		else:
			gp["wl"] = gp.meta_sampling_weight * gp.meta_liveness_weight
			gp = gp.dropna(subset=["wl"])
			share = {c: float(inst[c] * x.wl.sum() / x.meta_sampling_weight.sum()) for c, x in gp.groupby("meta_stratum")}
		tot = sum(share.values())
		share = {c: v / tot for c, v in share.items()} if tot else {}
		# addresses: dynamic address uses (group addr) against GPR writes (group gp), harness
		# kernels (fi_*) excluded, from the instruction profile
		n_addr = n_gp = 0
		for line in open("%s/profiles/reg-%s.txt" % (root, app), encoding="utf-8"):
			if "kernel_name" in line and " fi_" not in line.split("kernel_name:")[1][:16]:
				n_addr += int(line.split(" addr: ")[1].split(",")[0])
				n_gp += int(line.split(" gp: ")[1].split(",")[0])
		f_addr = n_addr / (n_addr + n_gp) if n_addr + n_gp else 0.0
		wt = {c: e["GPR"] * (1 - f_addr) * s for c, s in share.items()}
		wt["addr"] = e["GPR"] * f_addr
		wt.update({"pr": e["PR"], "ur": e["UR"], "up": e["UP"], "mem_global": e["global"], "mem_shared": e["shared"]})
		po = {}
		for c, x in g.groupby("label"):
			sw = (x.meta_ss_weight if SITE_W else x.meta_sampling_weight).to_numpy().astype(float)
			po[c] = {"sdc": float((sw * (x.meta_outcome_class_for_rates == "sdc")).sum() / sw.sum()),
				"crash": float((sw * x.meta_outcome_class_for_rates.isin(["crash", "timeout"])).sum() / sw.sum()), "n": int(len(x))}
		out[app] = {"exposure": e, "gpr_split": share, "f_addr": f_addr, "weight": wt, "p_outcome": po}
	return out


def load(variant, root):
	o = pd.read_parquet(os.path.join(Q.REPORTS, "oof_v2%s_%s.parquet" % (Q2.TAG, variant)))
	o["lw"] = o.meta_sampling_weight * o.meta_liveness_weight # replaced per cell in cell_data
	o["sw"] = o.meta_ss_weight if SITE_W else o.meta_sampling_weight
	return o


def cell_data(o, app, sdc, classes):
	"""quantify_v2.cell_data, then the v2 weights: sw = sampling weight (per-instance draw);
	lw = sw x liveness weight, a missing liveness (addr) replaced by its class mean, as v1."""
	c = Q2.cell_data(o, app, sdc, classes)
	d = o[(o.meta_app == app) & (o.f_out_sdc == sdc)]
	d = d[d.label.isin(c["support"])].reset_index(drop=True)
	sw = d.sw.to_numpy().astype(float)
	if SITE_W:
		c["sw"], c["lw"] = sw, d.meta_ss_live_weight.to_numpy().astype(float)
		return c
	live = d.meta_liveness_weight.to_numpy().astype(float).copy()
	for i in range(len(c["support"])):
		m = c["y"] == i
		ok = m & ~np.isnan(live)
		live[m & np.isnan(live)] = live[ok].mean() if ok.any() else 1.0
	c["sw"], c["lw"] = sw, sw * live
	return c


def main():
	variant = sys.argv[1]
	date = sys.argv[2] if len(sys.argv) > 2 else datetime.date.today().isoformat()
	root = PILOT
	o = load(variant, root)
	allruns = pd.read_parquet(STAGE1.replace(".parquet", "_allruns.parquet"))
	classes = [c[2:] for c in o.columns if c.startswith("p_")]
	phys = physical_v2(root, allruns)
	# the protocol of quantify_v2, with the v2 apps and the pilot weights
	Q2.Q.APPS = APPS
	cells = [cell_data(o, app, sdc, classes) for app in APPS for sdc in Q2.OC_FLAGS]
	R = {"date": date, "variant": variant, "weights": "site_stratum" if SITE_W else "draw", "oc": os.environ.get("QV2_OC", "all"), "stage1": STAGE1, "n": Q2.N, "reps": Q2.REPS, "splits": Q2.N_SPLITS, "fracs": Q2.FRACS,
		"groups": Q2.GROUPS, "groups_crash": Q2.GROUPS_CRASH, "cal_cap": Q2.CAL_CAP, "root": root, "boot": Q2.BOOT, "physical": phys, "cells": {}, "coverage": {}}
	with mp.Pool(min(16, os.cpu_count())) as pool:
		for key, res in pool.imap_unordered(Q2.cell_task, [(c, phys, 100 + i) for i, c in enumerate(cells)]):
			R["cells"][key] = res
			print("cell", key, flush=True)
		tasks = []
		for i, c in enumerate(cells):
			if len(c["support"]) < 2:
				continue
			props, _ = Q.physical_props(phys, c["app"], c["oc"], c["support"])
			tasks += [(c, props, 10000 * (i + 1) + j) for j in range(Q2.BOOT["campaigns"])]
		acc = {}
		for key, res in pool.imap_unordered(Q2.boot_task, tasks):
			for name, v in res.items():
				a = acc.setdefault(key, {}).setdefault(name, {"hit": [], "width": []})
				a["hit"] += v["hit"]
				a["width"] += v["width"]
		for key, v in acc.items():
			R["coverage"][key] = {name: {"coverage": float(np.mean(x["hit"])), "mean_width": float(np.mean(x["width"])),
				"per_class": np.mean(np.array(x["hit"]).reshape(-1, len(R["cells"][key]["support"])), 0).tolist()}
				for name, x in v.items()}
			print("coverage", key, {n: round(x["coverage"], 2) for n, x in R["coverage"][key].items()}, flush=True)
	json.dump(R, open(os.path.join(Q.REPORTS, "quantify-v2-pilot%s-%s-%s.json" % (Q2.TAG, variant, date)), "w", encoding="utf-8"), indent=1, default=float)


if __name__ == "__main__":
	main()
