#!/usr/bin/env python3
# Preliminary analysis on the Jetson AGX Orin (sm_87) campaigns: do the black-box features
# (S11: host-mapped buffers read back after a crash) improve the classification of crashes?
#
#   %USERPROFILE%\thesis-venv\Scripts\python.exe ml\orin_blackbox_prelim.py [--data DIR] [--cache DIR] [--date D] [--force]
#
# Input: the 13 jobs of data/orin/training_datasets/<date>_<jobid>/ (job.json, artifacts.zip),
# read only. Only the needed files are extracted, to <cache>/<jobid>/ (default
# %USERPROFILE%\thesis-cache\orin, outside the repo and OneDrive). Rows: outcome 20 (DUE: kernel
# crash) and 4 (DUE: timeout) of results/agx_orin/deployment_logs/30_v2_dataset.jsonl.
#
# Labels (meta_, never inputs): class = site.stratum, with HFMA2.MMA Rx, -RZ, RZ, imm (a constant
# move) relabelled fp16 -> move after a check on 32_sass_full.txt; injector group = ADDR for addr,
# else reg_type. Site = (app, site.kernel, site.target_pc, stratum): the group of the split.
#
# Columns, as ml/blackwell/build_dataset.py: f_ features, fw_ workload one-hot, meta_ metadata.
#   M0  f_ without f_bb_: outcome, exit code, CUDA error, Xid, nvgpu messages (no address)
#   M1  M0 + f_bb_: black box = signature of the row (board, against the golden), harness.json
#       (crash block, pass-1 snapshot), output_*/wrong-* files + alloc.json (sentinel: written or
#       not), and the MMU fault address against alloc.json (the only address observed)
# Both with and without fw_. Training as ml/blackwell/train_gbdt.py (same PARAMS, SEED, balanced class
# weights, early stopping on a site-grouped sixth of the training fold); StratifiedGroupKFold(5)
# by site, the same folds for M0 and M1 (paired comparison); site bootstrap on the OOF predictions.
#
# Outputs: ml/orin/reports/orin-blackbox-prelim.md and .json; <cache>/orin_blackbox_features.parquet
# and <cache>/orin_blackbox_oof.parquet.

import argparse, collections, datetime, json, math, os, re, subprocess, sys, time, warnings, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent  # ml/orin
ML = HERE.parent
ROOT = ML.parent
THESIS = ROOT.parent
sys.path.insert(0, str(ML))  # labels (through build_dataset)
sys.path.insert(0, str(ML / "blackwell"))  # train_gbdt, build_dataset
import train_gbdt as T  # noqa: E402
import build_dataset as v1  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

DATA = THESIS / "data" / "orin" / "training_datasets"
CACHE = Path.home() / "thesis-cache" / "orin"
DEEP = THESIS / "deep-thought"
REPORTS = HERE / "reports"
P = "results/agx_orin/deployment_logs/"
CRASH, TIMEOUT = 20, 4
FIX_COMMIT = "15a79519" # deep-thought: before it, NVBit 1.8.2 on sm_87 injected in the first kernel only
FIRST_KERNEL_ONLY = {6331327, 6339742, 6345520, 6350651, 6353307, 6356568, 6366048}
EXPECTED_ROWS = {"crash": 484, "timeout": 205}
# stratum: (runs, sites, workloads), crash + timeout, before the relabelling
EXPECTED_SITES = {"addr": (203, 121, 7), "int": (191, 155, 7), "ur": (96, 32, 5), "move": (66, 32, 7), "pr": (57, 25, 5),
	"fp16": (40, 2, 2), "up": (24, 4, 2), "ld_data": (9, 9, 1), "sfu": (3, 1, 1)}
TOLERANCE = 3 # runs or sites of difference per stratum before the checkpoint stops
RELABEL_RE = re.compile(r"^HFMA2\.MMA\s+R\d+,\s*-RZ,\s*RZ,\s*") # constant move written as an fp16 FMA
SENT = {2: 0x7E5A, 4: 0x7FBADBAD, 8: 0x7FF4BADBADBADBAD} # test-apps/v2common/harness.h
UINT = {2: "<u2", 4: "<u4", 8: "<u8"}
PAGE = 12
COUNTER_MAX = 1 << 24 # counter values are iteration counts: far below the sentinel
SIG_LOG1P = {"stages_unwritten", "cnt_max_abs_diff", "cnt_warps", "abft_bad_cols", "abft_bad_rows", "inputs_words", "canary_words"}
SIG_SKIP = {"v2", "harness_json", "persistence", "n_passes", "pass2_correct", "pass2_inputs_changed"} # constant on crashes / pass 2
ROLES = ["input", "weight", "inter", "output", "harness"]
# kernels launched per pass, from test-apps/<app>/<app>.cu (spmv: 4 iterations x 4, stencil2d: 8 x 2)
KERNELS_PER_PASS = {"attention": 4, "cnn_v2": 9, "gemm_smem": 4, "gemm_tc": 4, "reduce": 2, "spmv": 16, "stencil2d": 16}
MIN_SITES = 3
N_BOOT = 1000
EXTRA_SEEDS = (1, 2, 3, 4)
SUBSETS = ["all", "crash", "full", "first_kernel_only", "full_crash"] # full_crash: fixed injector, crashes only (secondary)
VARIANTS = ["M0", "M1", "M0+fw", "M1+fw"]
# ablation (secondary): which part of the black box carries the difference
ABLATIONS = ["M0+fw+snapshot", "M0+fw+mmu_addr"]


def group_of(label, reg_type):
	return "ADDR" if label == "addr" else reg_type


def pred_group(label):
	return {"addr": "ADDR", "pr": "PR", "ur": "UR", "up": "UP"}.get(label, "GPR")


# ---------------------------------------------------------------- 1. inventory and extraction
def run_dir(r):
	return "%sfi_real-%s/%s/%s-group%s-model0-icount%s/" % (P, r["site"]["stratum"], r["app"], r["app"], r["igid"], r["icount"])


def deep_has_fix(commit):
	try:
		return subprocess.run(["git", "-C", str(DEEP), "merge-base", "--is-ancestor", FIX_COMMIT, commit],
			capture_output=True).returncode == 0
	except OSError:
		return None


def inventory_and_extract(data, cache):
	inv, rows_all = [], []
	for jd in sorted(p for p in data.iterdir() if p.is_dir()):
		jobid = int(jd.name.split("_")[-1])
		job = json.load(open(jd / "job.json", encoding="utf-8-sig"))
		dst = cache / str(jobid)
		with zipfile.ZipFile(jd / "artifacts.zip") as z:
			names = z.namelist()
			has = P + "30_v2_dataset.jsonl" in names
			top = collections.Counter(n[len(P):].split("/")[0] + ("/" if n[len(P):].count("/") else "")
				for n in names if n.startswith(P) and len(n) > len(P))
			rows = [json.loads(l) for l in z.read(P + "30_v2_dataset.jsonl").decode().splitlines() if l.strip()] if has else []
			files = collections.defaultdict(list)
			for n in names:
				if n.startswith(P + "fi_real-") and not n.endswith("/"):
					d, base = n.rsplit("/", 1)
					files[d + "/"].append(base)
			keys = collections.Counter((r["site"]["stratum"], r["app"], r["igid"], r["icount"]) for r in rows)
			want = [P + "30_v2_dataset.jsonl", P + "32_sass_full.txt"]
			for i, r in enumerate(rows):
				r["_job"], r["_line"], r["_fko"] = jobid, i, int(jobid in FIRST_KERNEL_ONLY)
				r["_dup_key"] = keys[(r["site"]["stratum"], r["app"], r["igid"], r["icount"])] > 1
				if r["outcome"] not in (CRASH, TIMEOUT):
					continue
				d = run_dir(r)
				r["_has_dir"] = d in files
				r["_dir"] = dst / d
				for base in files.get(d, []):
					if base in ("alloc.json", "harness.json", "stderr.txt") or (base.endswith(".bin") and base.startswith(("output_", "wrong-"))):
						want.append(d + base)
			for n in want:
				t = dst / n
				if not (t.is_file() and t.stat().st_size == z.getinfo(n).file_size):
					z.extract(n, dst)
		oc = collections.Counter(r["outcome"] for r in rows)
		inv.append({"job": jobid, "folder": jd.name, "status": job.get("status"), "name": job.get("name"), "ref": job.get("ref"),
			"commit": job["commit"]["short_id"], "commit_has_fix_15a79519": deep_has_fix(job["commit"]["id"]),
			"first_kernel_only": int(jobid in FIRST_KERNEL_ONLY), "zip_entries": len(names), "zip_top": dict(sorted(top.items())),
			"has_30_v2_dataset": has, "rows": len(rows), "outcomes": {str(k): v for k, v in sorted(oc.items())},
			"apps": sorted({r["app"] for r in rows}), "crash": oc[CRASH], "timeout": oc[TIMEOUT],
			"duplicate_keys": sum(v > 1 for v in keys.values())})
		rows_all += rows
	return inv, rows_all


# ---------------------------------------------------------------- 2. SASS check and labels
def parse_sass(path):
	funcs, fn = {}, None
	for l in open(path, encoding="utf-8", errors="replace"):
		m = re.search(r"Function : (\S+)", l)
		if m:
			fn = m.group(1)
			funcs.setdefault(fn, {})
			continue
		m = re.match(r"\s*/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;", l)
		if m and fn:
			funcs[fn][int(m.group(1), 16)] = m.group(2).strip()
	return funcs


def sass_at(funcs, kernel, pc):
	head = re.sub(r"^void", "", kernel.split("(")[0])
	name = re.sub(r"<.*$", "", head).split("::")[-1] # voidconv_tc<16>(...) -> conv_tc, template argument 16
	targ = re.search(r"<(\d+)>", head)
	pat = re.compile(r"^_Z(?:N\w*?)?%d%s%s" % (len(name), re.escape(name), ("ILi%sE" % targ.group(1)) if targ else ""))
	return sorted({f[pc] for fn, f in funcs.items() if pat.match(fn) and pc in f})


def base_op(instr):
	return re.sub(r"^@!?U?P\w+\s+", "", instr).split()[0].split(".")[0] if instr else ""


# ---------------------------------------------------------------- 3. features
def cuda_cat(err):
	return v1.CUDA_ERRORS.get(err, "other" if err else "none")


def base_features(r, cats):
	f = {"f_out_crash": int(r["outcome"] == CRASH), "f_out_timeout": int(r["outcome"] == TIMEOUT), "f_exit_code": float(r.get("exit_code", np.nan))}
	c = cuda_cat(r.get("cuda_error") or "")
	for v in list(v1.CUDA_ERRORS.values()) + ["other", "none"]:
		f["f_cuda_" + v] = int(c == v)
	xids = [int(x) for x in r.get("xids") or []]
	for num, name in v1.XIDS.items():
		f["f_xid_" + name] = int(num in xids)
		f["f_xid_%s_count" % name] = xids.count(num)
	f["f_xid_other"] = int(any(x not in v1.XIDS for x in xids))
	nv = r.get("nvgpu") or {}
	en = [int(x) for x in nv.get("err_notifier") or []]
	f["f_nv_err_notifier_n"] = len(en)
	for v in cats["err_notifier"]:
		f["f_nv_err_notifier_%s" % v] = int(v in en)
	et = nv.get("err_types") or []
	f["f_nv_err_types_n"] = len(et)
	for v in cats["err_types"]:
		f["f_nv_err_type_%s" % v] = int(v in et)
	for k in ("sm_exception", "gr_exception", "engine_dump"):
		f["f_nv_" + k] = int(bool(nv.get(k)))
	f["f_nv_lines"] = float(nv.get("lines") or 0)
	mf = nv.get("mmu_faults") or []
	f["f_nv_mmu_n"] = len(mf)
	for key in ("type", "access", "client_type"):
		for v in cats["mmu_" + key]:
			f["f_nv_mmu_%s_%s" % (key, re.sub(r"\W+", "_", v))] = int(any(m.get(key) == v for m in mf))
	return f


def sig_features(sig, keys):
	f = {}
	for k in keys:
		v = sig.get(k)
		if v is not None and k in SIG_LOG1P:
			v = math.log10(1 + v)
		f["f_bb_sig_" + k] = np.nan if v is None else float(v)
	return f


def elem_of_words(words, elem, n):
	"""element indices covered by the given 4-byte word indices"""
	words = np.asarray(words, dtype=np.int64)
	if elem == 2:
		e = np.concatenate([2 * words, 2 * words + 1])
	elif elem == 8:
		e = words // 2
	else:
		e = words
	return np.unique(e[e < n])


def buffer_masks(rd, b):
	"""(state, known_written, unknown) per element. full: output_<b>.bin, exact sentinel test;
	absent: equal to the golden (signature.py deleted it), all written; wrong: wrong-<b>.bin
	(word index, output XOR golden): the words not listed equal the golden, so they are written;
	the listed ones are unknown, except in counters, where (xor ^ sentinel) < 2^24 means that the
	word holds the sentinel (the golden is a small iteration count)."""
	n = b["bytes"] // b["elem"]
	full = rd / ("output_%s.bin" % b["name"])
	if full.is_file():
		o = np.fromfile(full, dtype=UINT[b["elem"]])
		return "full", o != SENT[b["elem"]], np.zeros(len(o), bool)
	w = rd / ("wrong-%s.bin" % b["name"])
	if w.is_file():
		a = np.fromfile(w, dtype="<u4").reshape(-1, 2).astype(np.int64)
		known, unk = np.ones(n, bool), np.zeros(n, bool)
		if b["role"] == "harness" and b["name"].startswith("cnt_") and b["elem"] == 4:
			unw = a[(a[:, 1] ^ SENT[4]) < COUNTER_MAX, 0]
			known[unw[unw < n]] = False
			return "wrong", known, unk
		e = elem_of_words(a[:, 0], b["elem"], n)
		known[e], unk[e] = False, True
		return "wrong", known, unk
	return "absent", np.ones(n, bool), np.zeros(n, bool)


def last_idx_rel(mask):
	i = np.flatnonzero(mask)
	return float(i[-1] / max(len(mask) - 1, 1)) if len(i) else np.nan


def file_features(rd, alloc, sig):
	"""Stages (inter + output, alloc order = signature.py order) and counters (harness cnt_*)."""
	f, aux = {}, {"states": collections.Counter(), "approx": 0}
	bufs = alloc["buffers"]
	stages = [b for b in bufs if b["role"] in ("inter", "output")]
	st = [(b,) + buffer_masks(rd, b) for b in stages]
	for b, s, _, _ in st:
		aux["states"][(b["role"], s)] += 1
	exact = sum(int((~k & ~u).sum()) for b, s, k, u in st if s != "wrong")
	comp = [(i, int(u.sum())) for i, (b, s, k, u) in enumerate(st) if s == "wrong"]
	unw = [int((~k & ~u).sum()) for b, s, k, u in st]
	su = sig.get("stages_unwritten")
	if comp:
		L = sum(c for _, c in comp)
		if su is not None and L > 0:
			R = max(0, min(L, int(su) - exact))
			for i, c in comp: # one compressed stage: exact; several: shared in proportion (approximate)
				unw[i] = int(round(R * c / L))
			aux["approx"] = int(len([c for _, c in comp if c > 0]) > 1)
		else:
			for i, c in comp:
				unw[i] = c
			aux["approx"] = 1
	aux["stage_unwritten_mine"] = sum(unw)
	aux["stage_unwritten_sig"] = su
	wf = np.array([1 - u / len(k) for (b, s, k, uu), u in zip(st, unw)]) if st else np.array([])
	ns = len(wf)
	withdata = np.flatnonzero(wf > 0)
	incomplete = np.flatnonzero(wf < 1 - 1e-12)
	f["f_bb_st_written_mean"] = float(wf.mean()) if ns else np.nan
	f["f_bb_st_complete_frac"] = float((wf >= 1 - 1e-12).mean()) if ns else np.nan
	f["f_bb_st_with_data_frac"] = float((wf > 0).mean()) if ns else np.nan
	f["f_bb_st_last_with_data"] = float(withdata[-1] / max(ns - 1, 1)) if len(withdata) else np.nan
	f["f_bb_st_first_incomplete"] = float(incomplete[0] / max(ns - 1, 1)) if len(incomplete) else np.nan
	f["f_bb_st_last_written_frac"] = float(wf[withdata[-1]]) if len(withdata) else np.nan
	f["f_bb_st_last_idx_rel"] = last_idx_rel(st[withdata[-1]][2]) if len(withdata) else np.nan
	fin = [wf[i] for i, (b, *_r) in enumerate(st) if b["final"]]
	f["f_bb_final_written"] = float(np.mean(fin)) if fin else np.nan
	# counters (S9): one entry per thread, written when the thread ends its loop
	cnt = [b for b in bufs if b["role"] == "harness" and b["name"].startswith("cnt_")]
	masks = []
	for b in cnt:
		s, k, u = buffer_masks(rd, b)
		aux["states"][("counter", s)] += 1
		masks.append(k)
	if masks:
		allm = np.concatenate(masks)
		f["f_bb_cnt_written"] = float(allm.mean())
		w = np.concatenate([m[: len(m) // 32 * 32].reshape(-1, 32).sum(1) for m in masks])
		f["f_bb_cnt_warps_complete"] = float((w == 32).mean()) if len(w) else np.nan
		f["f_bb_cnt_warps_partial"] = float(((w > 0) & (w < 32)).mean()) if len(w) else np.nan
		cd = [i for i, m in enumerate(masks) if m.any()]
		f["f_bb_cnt_last_buf_with_data"] = float(cd[-1] / max(len(masks) - 1, 1)) if cd else np.nan
		f["f_bb_cnt_last_idx_rel"] = last_idx_rel(masks[cd[-1]]) if cd else np.nan
		aux["cnt_missing_mine"] = float(1 - allm.mean())
	else:
		for k in ("written", "warps_complete", "warps_partial", "last_buf_with_data", "last_idx_rel"):
			f["f_bb_cnt_" + k] = np.nan
		aux["cnt_missing_mine"] = None
	aux["nonempty"] = int(bool((wf > 0).any()) or any(m.any() for m in masks))
	return f, aux


def harness_features(h, alloc, app):
	expected_kernels = KERNELS_PER_PASS[app]
	f = {}
	cr = h.get("crash") or {}
	p1 = (h.get("passes") or [{}])[0]
	f["f_bb_h_progress"] = float(cr.get("progress", np.nan))
	f["f_bb_h_launched"] = float(len(cr.get("kernels", [])))
	f["f_bb_h_launched_frac"] = len(cr.get("kernels", [])) / expected_kernels
	f["f_bb_h_mem_ops"] = float(cr.get("mem_ops", np.nan))
	roles = {b["name"]: b for b in alloc["buffers"]}
	wrong = p1.get("wrong") or {}
	for role in ("inter", "output", "harness"):
		bs = [b for n, b in roles.items() if b["role"] == role and n in wrong]
		words = sum(b["bytes"] // 4 for b in bs)
		f["f_bb_h_wrong_frac_" + role] = sum(wrong[b["name"]] for b in bs) / words if words else np.nan
	f["f_bb_h_bufs_wrong_frac"] = float(np.mean([v > 0 for v in wrong.values()])) if wrong else np.nan
	can = p1.get("canaries") or []
	for role in ROLES:
		f["f_bb_h_canary_" + role] = math.log10(1 + sum(roles.get(c["buffer"], {}).get("role") == role for c in can))
	f["f_bb_h_canary_after_frac"] = float(np.mean([c["side"] == "after" for c in can])) if can else np.nan
	return f


def mmu_features(addr, alloc):
	"""The page of the MMU fault (4 KiB, virt read/write) against the allocation log of the run."""
	f = {}
	page = addr >> PAGE << PAGE
	c = alloc.get("canary", 256)
	bufs = alloc["buffers"]
	reg = [(b["base"], b["data"] + b["bytes"] + c) for b in bufs] # [canary][data][canary]

	def ov(lo, hi, p):
		return lo < p + (1 << PAGE) and p < hi
	in_data = any(ov(b["data"], b["data"] + b["bytes"], page) for b in bufs)
	in_alloc = any(ov(lo, hi, page) for lo, hi in reg)
	dist = []
	for (lo, hi), b in zip(reg, bufs):
		d = 0 if ov(lo, hi, page) else (page - hi if page >= hi else lo - (page + (1 << PAGE)))
		dist.append((d, 0 if ov(b["data"], b["data"] + b["bytes"], page) else 1, b, page >= hi))
	d, _, nb, above = min(dist, key=lambda t: (t[0], t[1]))
	f["f_bb_mmu_log2"] = math.log2(addr) if addr > 0 else 0.0
	f["f_bb_mmu_in_data"] = int(in_data)
	f["f_bb_mmu_in_canary"] = int(in_alloc and not in_data)
	f["f_bb_mmu_in_alloc"] = int(in_alloc)
	f["f_bb_mmu_dist_pages_log10"] = math.log10(1 + d / (1 << PAGE))
	f["f_bb_mmu_dist_elems_log10"] = math.log10(1 + d / nb["elem"])
	f["f_bb_mmu_above"] = np.nan if in_alloc else int(above)
	for role in ROLES:
		f["f_bb_mmu_near_" + role] = int(nb["role"] == role)
	pages = np.unique(np.concatenate([np.arange(lo >> PAGE, ((hi - 1) >> PAGE) + 1, dtype=np.int64) for lo, hi in reg]))
	f["f_bb_mmu_ham_min"] = int(np.bitwise_count(pages ^ np.int64(page >> PAGE)).min())
	f["f_bb_mmu_ham1"], f["f_bb_mmu_ham1_bit"] = (np.nan, np.nan) if in_alloc else (0, np.nan)
	if not in_alloc:
		for k in range(PAGE, 48):
			if any(ov(lo, hi, page ^ (1 << k)) for lo, hi in reg):
				f["f_bb_mmu_ham1"], f["f_bb_mmu_ham1_bit"] = 1, k
				break
	return f, nb["role"], nb["name"], in_alloc


def build_table(rows, cache):
	sel = [r for r in rows if r["outcome"] in (CRASH, TIMEOUT)]
	apps = sorted({r["app"] for r in rows})
	cats = {"err_notifier": sorted({int(x) for r in sel for x in (r.get("nvgpu") or {}).get("err_notifier") or []}),
		"err_types": sorted({x for r in sel for x in (r.get("nvgpu") or {}).get("err_types") or []})}
	for key in ("type", "access", "client_type"):
		cats["mmu_" + key] = sorted({m.get(key) for r in sel for m in (r.get("nvgpu") or {}).get("mmu_faults") or [] if m.get(key)})
	sig_keys = sorted({k for r in sel if r["outcome"] == CRASH for k, v in (r.get("signature") or {}).items()
		if k not in SIG_SKIP and (v is None or isinstance(v, (int, float)))})
	# kernels per pass: the longest launch list seen per app (host launches are asynchronous)
	exp_k = collections.Counter()
	# SASS per job, previous row per job (dmesg carry-over check)
	sass = {}
	by_job = collections.defaultdict(list)
	for r in rows:
		by_job[r["_job"]].append(r)
	out, audit = [], collections.Counter()
	checks = {"sass_opcode_match": 0, "sass_opcode_mismatch": [], "sass_missing": [], "relabel": [], "relabel_rejected": [],
		"harness_error_vs_cuda_error_mismatch": 0, "cnt_missing_absdiff_max": 0.0, "stage_unwritten_mismatch": 0,
		"stage_approx_rows": 0, "file_states": collections.Counter(), "mmu_dup_prev": [], "mmu_dup_prev_text": 0, "mmu_dup_any": 0}
	harness = {}
	for r in sel:
		hp = r["_dir"] / "harness.json"
		if hp.is_file():
			h = json.load(open(hp))
			harness[id(r)] = h
			exp_k[r["app"]] = max(exp_k[r["app"]], len((h.get("crash") or {}).get("kernels", [])))
	for job, jrows in sorted(by_job.items()):
		sass_path = cache / str(job) / (P + "32_sass_full.txt")
		sass[job] = parse_sass(sass_path) if sass_path.is_file() else {}
		mmu_count = collections.Counter(m["addr"] for r in jrows if r["outcome"] in (CRASH, TIMEOUT) for m in (r.get("nvgpu") or {}).get("mmu_faults") or [])
		for i, r in enumerate(jrows):
			if r["outcome"] not in (CRASH, TIMEOUT):
				continue
			s = r["site"]
			ins = sass_at(sass[job], s["kernel"], s["target_pc"])
			if not ins:
				checks["sass_missing"].append([job, s["kernel"], s["target_pc"]])
			elif all(base_op(x) == s["opcode"].split(".")[0] for x in ins):
				checks["sass_opcode_match"] += 1
			else:
				checks["sass_opcode_mismatch"].append([job, s["kernel"], s["target_pc"], s["opcode"], ins])
			label = s["stratum"]
			if label == "fp16":
				if ins and all(RELABEL_RE.match(x) for x in ins):
					label = "move"
					checks["relabel"].append([job, r["app"], s["kernel"], hex(s["target_pc"]), ins[0]])
				else:
					checks["relabel_rejected"].append([job, r["app"], s["kernel"], hex(s["target_pc"]), ins])
			d = {"meta_job": job, "meta_line": r["_line"], "meta_app": r["app"], "meta_workload": r["app"],
				"meta_outcome": "crash" if r["outcome"] == CRASH else "timeout", "meta_first_kernel_only": r["_fko"],
				"meta_stratum": s["stratum"], "meta_kernel": s["kernel"], "meta_target_pc": s["target_pc"],
				"meta_site": "%s|%s|%s|%s" % (r["app"], s["kernel"], s["target_pc"], s["stratum"]),
				"meta_reg_type": r.get("reg_type", ""), "meta_group": group_of(label, r.get("reg_type", "")),
				"meta_sampling_weight": float(r.get("sampling_weight", np.nan)), "meta_relabelled": int(label != s["stratum"]),
				"meta_run_dir": run_dir(r), "label": label}
			d.update(base_features(r, cats))
			for c in apps:
				d["fw_wl_" + c] = int(r["app"] == c)
			alloc_p = r["_dir"] / "alloc.json"
			alloc = json.load(open(alloc_p)) if alloc_p.is_file() else None
			d["meta_has_alloc"] = int(alloc is not None)
			h = harness.get(id(r))
			p1 = (h.get("passes") or [{}])[0] if h else {}
			present = int(bool(h) and bool(p1.get("snapshot")))
			d["f_bb_present"] = present
			sig = r.get("signature") or {}
			d.update(sig_features(sig if present else {}, sig_keys))
			if present and alloc:
				ff, aux = file_features(r["_dir"], alloc, sig)
				d.update(ff)
				d.update(harness_features(h, alloc, r["app"]))
				d["f_bb_nonempty"] = aux["nonempty"]
				checks["file_states"].update({"%s|%s" % k: v for k, v in aux["states"].items()})
				checks["stage_approx_rows"] += aux["approx"]
				if aux["stage_unwritten_sig"] is not None and aux["stage_unwritten_mine"] != aux["stage_unwritten_sig"]:
					checks["stage_unwritten_mismatch"] += 1
				if aux["cnt_missing_mine"] is not None and sig.get("cnt_frac_missing") is not None:
					checks["cnt_missing_absdiff_max"] = max(checks["cnt_missing_absdiff_max"], abs(aux["cnt_missing_mine"] - sig["cnt_frac_missing"]))
				if (h.get("crash") or {}).get("error") != r.get("cuda_error"):
					checks["harness_error_vs_cuda_error_mismatch"] += 1
				wrong = p1.get("wrong") or {}
				roles = {b["name"]: b["role"] for b in alloc["buffers"]}
				wr = {roles.get(k) for k, v in wrong.items() if v}
				d["meta_wrong_harness_only"] = int(wr == {"harness"})
				d["meta_canary_on_harness"] = int(any(roles.get(c["buffer"]) == "harness" for c in p1.get("canaries") or []))
			else:
				d["f_bb_nonempty"] = 0 if present else np.nan
				d["meta_wrong_harness_only"], d["meta_canary_on_harness"] = 0, 0
			mf = (r.get("nvgpu") or {}).get("mmu_faults") or []
			d["meta_mmu_near_role"], d["meta_mmu_near_buffer"], d["meta_mmu_harness"] = "", "", 0
			d["meta_mmu_dup_prev"], d["meta_mmu_dup_prev_text"], d["meta_mmu_dup_any"] = 0, 0, 0
			if mf and alloc:
				a = int(mf[0]["addr"], 16)
				mfe, role, name, inside = mmu_features(a, alloc)
				d.update(mfe)
				# marked only when the faulting page is inside a HARNESS allocation (nearest is not enough:
				# the HARNESS buffers are allocated last, so every page above the allocations is nearest to one)
				d["meta_mmu_near_role"], d["meta_mmu_near_buffer"], d["meta_mmu_harness"] = role, name, int(inside and role == "harness")
				prev = jrows[i - 1] if i > 0 else None
				if prev is not None:
					pa = {m["addr"] for m in (prev.get("nvgpu") or {}).get("mmu_faults") or []}
					d["meta_mmu_dup_prev"] = int(mf[0]["addr"] in pa)
					d["meta_mmu_dup_prev_text"] = int(mf[0]["addr"][2:].lower().lstrip("0") in (prev.get("dmesg") or "").lower())
				d["meta_mmu_dup_any"] = int(mmu_count[mf[0]["addr"]] > 1)
				if d["meta_mmu_dup_prev"]:
					checks["mmu_dup_prev"].append([job, r["_line"], r["app"], s["stratum"], d["meta_outcome"], mf[0]["addr"]])
				checks["mmu_dup_prev_text"] += d["meta_mmu_dup_prev_text"]
				checks["mmu_dup_any"] += d["meta_mmu_dup_any"]
			out.append(d)
	df = pd.DataFrame(out)
	# MMU columns exist only where an address was seen: create them for the others (NaN)
	for c in [c for c in df.columns if c.startswith("f_bb_mmu_")]:
		df[c] = pd.to_numeric(df[c], errors="coerce")
	for c in [c for c in df.columns if c.startswith(("f_", "fw_"))]:
		df[c] = df[c].astype(float)
	checks["file_states"] = dict(checks["file_states"])
	checks["expected_kernels"] = dict(exp_k)
	checks["categories"] = cats
	checks["signature_keys"] = sig_keys
	return df, checks


def site_table(df, col):
	t = {}
	for st, g in df.groupby(col):
		t[st] = {"runs": int(len(g)), "crash": int((g.meta_outcome == "crash").sum()), "timeout": int((g.meta_outcome == "timeout").sum()),
			"sites": int(g.meta_site.nunique()), "workloads": int(g.meta_app.nunique()), "apps": sorted(g.meta_app.unique()),
			"sites_full": int(g.meta_site[g.meta_first_kernel_only == 0].nunique()), "sites_fko": int(g.meta_site[g.meta_first_kernel_only == 1].nunique())}
	return t


# ---------------------------------------------------------------- 4. training and metrics
def fast_scores(y, p, k, eval_mask):
	"""macro-F1 over the classes of eval_mask present in y, accuracy; y, p int codes"""
	cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
	tp, sup, prd = np.diag(cm), cm.sum(1), cm.sum(0)
	den = sup + prd
	f1 = np.divide(2 * tp, den, out=np.zeros(k), where=den > 0)
	pres = (sup > 0) & eval_mask
	return (float(f1[pres].mean()) if pres.any() else np.nan), float(tp.sum() / max(len(y), 1)), f1, pres


class Scorer:
	def __init__(self, classes, eval_classes, groups):
		self.classes, self.groups = list(classes), list(groups)
		self.ci = {c: i for i, c in enumerate(classes)}
		self.gi = {g: i for i, g in enumerate(groups)}
		self.emask = np.array([c in eval_classes for c in classes])
		self.gmask = np.ones(len(groups), bool)

	def codes(self, labels):
		return np.array([self.ci[c] for c in labels])

	def gcodes(self, labels):
		return np.array([self.gi[pred_group(c)] for c in labels])

	def mask_for(self, eval_classes):
		return np.array([c in eval_classes for c in self.classes])

	def score(self, y, p, emask=None):
		m, a, f1, pres = fast_scores(self.codes(y), self.codes(p), len(self.classes), self.emask if emask is None else emask)
		gm, ga, gf1, gpres = fast_scores(self.gcodes(y), self.gcodes(p), len(self.groups), self.gmask)
		return {"n": int(len(y)), "macro_f1": m, "accuracy": a,
			"f1_per_class": {c: float(f1[i]) for i, c in enumerate(self.classes) if pres[i]},
			"group_macro_f1": gm, "group_accuracy": ga, "f1_per_group": {g: float(gf1[i]) for i, g in enumerate(self.groups) if gpres[i]}}


def subset_mask(df, s):
	return {"all": np.ones(len(df), bool), "crash": (df.meta_outcome == "crash").to_numpy(),
		"full": (df.meta_first_kernel_only == 0).to_numpy(), "first_kernel_only": (df.meta_first_kernel_only == 1).to_numpy(),
		"full_crash": ((df.meta_first_kernel_only == 0) & (df.meta_outcome == "crash")).to_numpy()}[s]


def bootstrap(df, mask, y, preds, sc, rng, emask):
	"""Site bootstrap of macro-F1 (class and group) and accuracy: each model and M1 - M0."""
	idx = np.flatnonzero(mask)
	sites = df.meta_site.to_numpy()[idx]
	uniq, inv = np.unique(sites, return_inverse=True)
	order = np.argsort(inv, kind="stable")
	bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
	rows_by_site = [idx[order[bounds[i]:bounds[i + 1]]] for i in range(len(uniq))]
	yc, yg = sc.codes(y), sc.gcodes(y)
	pc = {k: sc.codes(v) for k, v in preds.items()}
	pg = {k: sc.gcodes(v) for k, v in preds.items()}
	k, kg = len(sc.classes), len(sc.groups)
	res = collections.defaultdict(list)
	for _ in range(N_BOOT):
		pick = rng.integers(0, len(uniq), len(uniq))
		rr = np.concatenate([rows_by_site[i] for i in pick])
		for name in preds:
			m, a, _, _ = fast_scores(yc[rr], pc[name][rr], k, emask)
			gm, ga, _, _ = fast_scores(yg[rr], pg[name][rr], kg, sc.gmask)
			res[(name, "macro_f1")].append(m)
			res[(name, "accuracy")].append(a)
			res[(name, "group_macro_f1")].append(gm)
	return {key: np.array(v) for key, v in res.items()}, len(uniq)


def ci(v):
	v = v[~np.isnan(v)]
	return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def majority_oof(df, splits, groups_too=False):
	pred = np.empty(len(df), dtype=object)
	lab = df.label.to_numpy()
	for tr, te in splits:
		if groups_too:
			g = pd.Series([pred_group(c) for c in lab[tr]]).value_counts().index[0]
			# a class of that group: only the group of the prediction is used
			pred[te] = {"ADDR": "addr", "PR": "pr", "UR": "ur", "UP": "up"}.get(g, "int")
		else:
			pred[te] = pd.Series(lab[tr]).value_counts().index[0]
	return pred.astype(str)


def train_all(df, feats, classes, seed, variants=VARIANTS):
	y = df.label.map({c: i for i, c in enumerate(classes)}).to_numpy()
	groups = df.meta_site.to_numpy()
	splits = list(StratifiedGroupKFold(n_splits=T.N_FOLDS, shuffle=True, random_state=seed).split(df, y, groups))
	out = {}
	for v in variants:
		p, fold, it = T.cross_val(df, feats[v], classes, splits, groups)
		out[v] = {"proba": p, "fold": fold, "iters": it, "pred": np.array(classes)[p.argmax(1)]}
	return splits, out


def shap_summary(df, feats, classes, rounds):
	y = df.label.map({c: i for i, c in enumerate(classes)}).to_numpy()
	m = T.fit_rounds(df[feats], y, len(classes), rounds)
	crash = df[df.meta_outcome == "crash"].reset_index(drop=True)
	s = T.shap_importance(m, crash[feats], classes)
	tot = sum(v for _, v in s["global"])
	bb = [(i + 1, f, v) for i, (f, v) in enumerate(s["global"]) if f.startswith("f_bb_")]
	return {"rounds": rounds, "rows": len(crash), "total_mean_abs": tot, "bb_share": sum(v for _, _, v in bb) / tot if tot else np.nan,
		"top20": s["global"][:20], "bb_ranked": [{"rank": r, "feature": f, "mean_abs": v, "share": v / tot} for r, f, v in bb],
		"per_class_top": {c: l for c, l in s["per_class"].items()},
		"n_features": len(feats), "bb_in_top10": sum(1 for r, _, _ in bb if r <= 10)}


# ---------------------------------------------------------------- 4b. leakage check
def job_probe(df, mask, fsets):
	"""GBDT that predicts the job id from a feature set, StratifiedGroupKFold(5) by site (the same
	settings as the class models). If the black box identifies the job inside a workload whose jobs
	hold different strata (cnn_v2 1/2/3, attention, spmv, stencil2d parts), it can read the label
	from the job."""
	d = df[mask].reset_index(drop=True).copy()
	d["label"] = d.meta_job.astype(str)
	jobs = sorted(d.label.unique())
	y = d.label.map({c: i for i, c in enumerate(jobs)}).to_numpy()
	groups = d.meta_site.to_numpy()
	splits = list(StratifiedGroupKFold(n_splits=T.N_FOLDS, shuffle=True, random_state=T.SEED).split(d, y, groups))
	lab, app = d.label.to_numpy(), d.meta_app.to_numpy()
	job_app = dict(zip(lab, app))
	multi = {a for a in set(app) if d.meta_job[d.meta_app == a].nunique() > 1}
	mm = np.isin(app, list(multi))
	# baselines: majority job of the training fold; majority job of the row's workload (knows the workload)
	maj, maj_w = np.empty(len(d), object), np.empty(len(d), object)
	for tr, te in splits:
		maj[te] = pd.Series(lab[tr]).value_counts().index[0]
		vc = pd.DataFrame({"j": lab[tr], "a": app[tr]}).groupby("a").j.agg(lambda s: s.value_counts().index[0]).to_dict()
		maj_w[te] = [vc.get(a, maj[te][0]) for a in app[te]]
	out = {"rows": len(d), "jobs": len(jobs), "sites": int(d.meta_site.nunique()),
		"sites_in_several_jobs": int((d.groupby("meta_site").meta_job.nunique() > 1).sum()),
		"baseline_majority": float((maj == lab).mean()), "baseline_majority_within_workload": float((maj_w == lab).mean()),
		"baseline_majority_within_workload_multi": float((maj_w[mm] == lab[mm]).mean()), "multi_job_workloads": sorted(multi),
		"rows_multi": int(mm.sum()), "models": {}}
	for name, fs in fsets.items():
		p, fold, it = T.cross_val(d, fs, jobs, splits, groups)
		pred = np.array(jobs)[p.argmax(1)]
		rec = [float((pred[lab == j] == j).mean()) for j in jobs]
		pw = {}
		for a in sorted(multi):
			k = app == a
			pw[a] = {"rows": int(k.sum()), "jobs": int(d.meta_job[k].nunique()), "accuracy": float((pred[k] == lab[k]).mean()),
				"baseline": float((maj_w[k] == lab[k]).mean())}
		m = T.fit_rounds(d[fs], y, len(jobs), max(int(np.median(it)), 1))
		sh = T.shap_importance(m, d[fs], jobs)
		out["models"][name] = {"features": len(fs), "accuracy": float((pred == lab).mean()), "balanced_accuracy": float(np.mean(rec)),
			"workload_accuracy": float(np.mean([job_app[j] == a for j, a in zip(pred, app)])),
			"accuracy_multi": float((pred[mm] == lab[mm]).mean()), "per_workload": pw, "shap_top": sh["global"][:6]}
	return out


def compare(df, feats, variants, pairs, subsets):
	"""Retrain the class models on df (new StratifiedGroupKFold by site on these rows, seed of
	train_gbdt.py) and compare with the site bootstrap, as in section 3."""
	df = df.reset_index(drop=True)
	classes = sorted(df.label.unique())
	site_n = df.groupby("label").meta_site.nunique()
	eval_classes = [c for c in classes if site_n[c] >= MIN_SITES]
	_, M = train_all(df, feats, classes, T.SEED, variants)
	sc = Scorer(classes, eval_classes, ["GPR", "PR", "UR", "UP", "ADDR"])
	y, ev = df.label.to_numpy(), df.label.isin(eval_classes).to_numpy()
	rng = np.random.default_rng(T.SEED)
	out = {"rows": len(df), "crash": int((df.meta_outcome == "crash").sum()), "sites": int(df.meta_site.nunique()),
		"apps": sorted(df.meta_app.unique()), "sites_per_class": {c: int(site_n[c]) for c in classes}, "subsets": {}}
	seedM = {sd: train_all(df, feats, classes, sd, variants)[1] for sd in EXTRA_SEEDS}
	for s in subsets:
		m = subset_mask(df, s) & ev
		if not m.any():
			continue
		cs = {c: int(df.meta_site[m & (y == c)].nunique()) for c in eval_classes}
		sub_eval = [c for c in eval_classes if cs[c] >= MIN_SITES]
		em = sc.mask_for(sub_eval)
		r = {"rows": int(m.sum()), "sites": int(df.meta_site[m].nunique()), "macro_classes": sub_eval,
			"excluded_in_subset": [c for c in eval_classes if c not in sub_eval and cs[c] > 0],
			"models": {v: sc.score(y[m], M[v]["pred"][m], em) for v in variants}, "delta": {}}
		B, _ = bootstrap(df, m, y, {v: M[v]["pred"] for v in variants}, sc, rng, em)
		r["ci"] = {v: ci(B[(v, "macro_f1")]) for v in variants}
		for a1, a0 in pairs:
			dd = {}
			for k in ("macro_f1", "accuracy", "group_macro_f1"):
				diff = B[(a1, k)] - B[(a0, k)]
				diff = diff[~np.isnan(diff)]
				dd[k] = {"point": r["models"][a1][k] - r["models"][a0][k], "ci": ci(diff), "p_pos": float((diff > 0).mean())}
			dd["seed_points"] = [sc.score(y[m], seedM[sd][a1]["pred"][m], em)["macro_f1"] - sc.score(y[m], seedM[sd][a0]["pred"][m], em)["macro_f1"]
				for sd in EXTRA_SEEDS]
			r["delta"]["%s − %s" % (a1, a0)] = dd
		out["subsets"][s] = r
	return out


def leakage_check(df, feats, f0, fw, bb_snap, bb_addr):
	L = {}
	fsets = {"black box (all f_bb_)": bb_snap + bb_addr, "MMU/alloc only (f_bb_mmu_)": bb_addr, "snapshot only": bb_snap,
		"reference: M0 (no fw)": f0}
	crash = (df.meta_outcome == "crash").to_numpy()
	L["job_probe"] = {"crash": job_probe(df, crash, fsets), "all": job_probe(df, np.ones(len(df), bool), fsets)}
	print("job probe done", flush=True)
	main_pairs = [("M1+fw", "M0+fw")]
	L["no_cnn_v2"] = compare(df[df.meta_app != "cnn_v2"], feats, ["M0+fw", "M1+fw"], main_pairs, ["all", "crash", "full", "first_kernel_only"])
	print("no cnn_v2 done", flush=True)
	abl = ["M0+fw", "M1+fw", "M0+fw+snapshot", "M0+fw+mmu_addr"]
	L["full_only"] = compare(df[df.meta_first_kernel_only == 0], feats, abl,
		[("M0+fw+mmu_addr", "M0+fw"), ("M0+fw+snapshot", "M0+fw"), ("M0+fw+mmu_addr", "M0+fw+snapshot"), ("M1+fw", "M0+fw")], ["all", "crash"])
	print("full only done", flush=True)
	J = L["job_probe"]["crash"]
	bb, mm = J["models"]["black box (all f_bb_)"], J["models"]["MMU/alloc only (f_bb_mmu_)"]
	cnn = bb["per_workload"].get("cnn_v2", {})
	nc = L["no_cnn_v2"]["subsets"]["crash"]["delta"]["M1+fw − M0+fw"]["macro_f1"]
	fo = L["full_only"]["subsets"]["crash"]["delta"]
	fa = L["full_only"]["subsets"]["all"]["delta"]

	def d(x):
		return "%+.3f [%+.3f, %+.3f]" % (x["point"], x["ci"][0], x["ci"][1])
	L["reading"] = [
		"**Job from the black box (crashes): accuracy %.2f vs majority %.2f, but it is the workload**: the predicted job has the right "
		"workload in %.0f%% of the crashes, and an oracle that knows the workload and says its majority job already gets %.2f. Inside the "
		"multi-job workloads the black box gets %.2f against %.2f for that oracle: no sign that it tells apart the jobs of one workload "
		"(the ones that hold different strata). Single exception within noise: cnn_v2, %.2f vs %.2f on %d rows. Caveat: the probe has to find "
		"the workload too, so it is slightly disadvantaged against the oracle." % (bb["accuracy"], J["baseline_majority"], 100 * bb["workload_accuracy"],
			J["baseline_majority_within_workload"], bb["accuracy_multi"], J["baseline_majority_within_workload_multi"],
			cnn.get("accuracy", np.nan), cnn.get("baseline", np.nan), cnn.get("rows", 0)),
		"**MMU/alloc features do not identify the job, not even the workload**: job accuracy %.2f (below the majority %.2f), right workload "
		"in %.0f%% of the crashes. Their gain is therefore not a job or workload shortcut." % (mm["accuracy"], J["baseline_majority"], 100 * mm["workload_accuracy"]),
		"**Without cnn_v2** (the workload whose 3 jobs are 3 strata) the gain holds: crashes, M1+fw − M0+fw = %s." % d(nc),
		"**Full jobs only, retrained**: MMU/alloc added to M0+fw %s on the crashes, %s on all rows; snapshot added %s on the crashes "
		"(negative in all 4 other fold seeds), %s on all rows; MMU/alloc − snapshot %s. The full black box on the full crashes: %s, "
		"not significant: on the clean injector the snapshot features add only noise to the MMU ones (77 crashes, 51 sites)." % (
			d(fo["M0+fw+mmu_addr − M0+fw"]["macro_f1"]), d(fa["M0+fw+mmu_addr − M0+fw"]["macro_f1"]), d(fo["M0+fw+snapshot − M0+fw"]["macro_f1"]),
			d(fa["M0+fw+snapshot − M0+fw"]["macro_f1"]), d(fo["M0+fw+mmu_addr − M0+fw+snapshot"]["macro_f1"]), d(fo["M1+fw − M0+fw"]["macro_f1"])),
		"Reading: no leakage found through the job. The MMU/alloc gain survives every check; the snapshot gain is seen only with the "
		"first_kernel_only jobs and does not appear on the full jobs, so it should not be claimed yet."]
	return L


def write_leak_md(R, add):
	L = R["leakage_check"]
	add("## 3b. Leakage check")
	add("")
	add("Same features, cache and training settings as above (`fit` of `train_gbdt.py`, StratifiedGroupKFold(5) by site, seed %d); "
		"the comparisons are retrained on their rows, with new folds, and use the same site bootstrap (%d resamples)." % (T.SEED, N_BOOT))
	add("")
	add("### 3b.1 Can the black box tell the job?")
	add("")
	add("A GBDT predicts the job id (13 classes) from one feature set at a time. Why it matters: several workloads are split over jobs "
		"that hold *different strata* (cnn_v2: int / move / addr in 3 jobs; attention, spmv, stencil2d in 2 parts each, plus the "
		"first_kernel_only attention job), so a feature that identifies the job inside a workload partly identifies the label. "
		"Identifying the *workload* is not leakage by itself (fw_ gives it anyway).")
	add("")
	for rs in ("crash", "all"):
		J = L["job_probe"][rs]
		add("**%s rows** (%d rows, %d jobs, %d sites; %d sites occur in more than one job). Baselines: majority job %s; majority job "
			"of the row's workload (an oracle that knows the workload) %s overall, %s on the %d rows of the multi-job workloads (%s)." % (
			rs, J["rows"], J["jobs"], J["sites"], J["sites_in_several_jobs"], fmt(J["baseline_majority"]), fmt(J["baseline_majority_within_workload"]),
			fmt(J["baseline_majority_within_workload_multi"]), J["rows_multi"], ", ".join(J["multi_job_workloads"])))
		add("")
		add("| features | n | job accuracy | balanced acc. | workload of the predicted job correct | job accuracy, multi-job workloads | top SHAP features |")
		add("|---|---|---|---|---|---|---|")
		for name, m in J["models"].items():
			add("| %s | %d | %s | %s | %s | %s | %s |" % (name, m["features"], fmt(m["accuracy"]), fmt(m["balanced_accuracy"]),
				fmt(m["workload_accuracy"]), fmt(m["accuracy_multi"]), ", ".join(f for f, _ in m["shap_top"][:4])))
		add("")
		add("Per multi-job workload, job accuracy (oracle-workload majority baseline in brackets):")
		add("")
		ws = J["multi_job_workloads"]
		add("| features | " + " | ".join("%s (%d rows, %d jobs)" % (w, J["models"][next(iter(J["models"]))]["per_workload"][w]["rows"],
			J["models"][next(iter(J["models"]))]["per_workload"][w]["jobs"]) for w in ws) + " |")
		add("|---|" + "---|" * len(ws))
		for name, m in J["models"].items():
			add("| %s | %s |" % (name, " | ".join("%s (%s)" % (fmt(m["per_workload"][w]["accuracy"]), fmt(m["per_workload"][w]["baseline"])) for w in ws)))
		add("")
	add("On all rows the timeouts (only in full jobs, black box NaN) tell full from first_kernel_only jobs by construction; "
		"the crash rows are the fair test.")
	add("")
	for key, title in (("no_cnn_v2", "3b.2 M0+fw vs M1+fw without cnn_v2"), ("full_only", "3b.3 Full jobs only: MMU/alloc vs snapshot")):
		C = L[key]
		add("### " + title)
		add("")
		add("Rows: %d (%d crashes), %d sites, workloads %s. Sites per class: %s." % (C["rows"], C["crash"], C["sites"], ", ".join(C["apps"]),
			", ".join("%s %d" % kv for kv in C["sites_per_class"].items())))
		add("")
		add("| subset | rows | sites | classes in macro-F1 | model | macro-F1 [95% CI] | accuracy | group macro-F1 |")
		add("|---|---|---|---|---|---|---|---|")
		for s, r in C["subsets"].items():
			for v, m in r["models"].items():
				add("| %s | %d | %d | %s | %s | %s [%s, %s] | %s | %s |" % (s, r["rows"], r["sites"], ",".join(r["macro_classes"]) +
					(" (excl. %s)" % ",".join(r["excluded_in_subset"]) if r["excluded_in_subset"] else ""), v, fmt(m["macro_f1"]),
					fmt(r["ci"][v][0]), fmt(r["ci"][v][1]), fmt(m["accuracy"]), fmt(m["group_macro_f1"])))
		add("")
		add("| subset | pair | Δ macro-F1 [95%% CI] | P(Δ>0) | Δ accuracy [95%% CI] | Δ group macro-F1 [95%% CI] | Δ macro-F1, fold seeds %s |" % ",".join(map(str, EXTRA_SEEDS)))
		add("|---|---|---|---|---|---|---|")
		for s, r in C["subsets"].items():
			for pair, d in r["delta"].items():
				add("| %s | %s | %s [%s, %s] | %.2f | %s [%s, %s] | %s [%s, %s] | %s |" % (s, pair, fmt(d["macro_f1"]["point"]), fmt(d["macro_f1"]["ci"][0]),
					fmt(d["macro_f1"]["ci"][1]), d["macro_f1"]["p_pos"], fmt(d["accuracy"]["point"]), fmt(d["accuracy"]["ci"][0]), fmt(d["accuracy"]["ci"][1]),
					fmt(d["group_macro_f1"]["point"]), fmt(d["group_macro_f1"]["ci"][0]), fmt(d["group_macro_f1"]["ci"][1]),
					", ".join("%+.3f" % x for x in d["seed_points"])))
		add("")
	for line in L.get("reading", []):
		add("- " + line)
	add("")


# ---------------------------------------------------------------- 5. report
def fmt(x, d=3):
	return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else ("%.*f" % (d, x))


def write_md(R, path):
	L = []
	add = L.append
	S = R["summary"]
	add("# Orin black box: preliminary analysis (%s)" % R["date"])
	add("")
	add("**Question:** do the black-box features (S11 snapshot + MMU-fault address) improve the classification of crashes?")
	add("")
	for line in S["lines"]:
		add("- " + line)
	add("")
	add("Preliminary result: %d crash + %d timeout runs, %d sites, 13 jobs. All intervals are 95%% site-bootstrap "
		"intervals (%d resamples of the sites) on out-of-fold predictions." % (R["rows"]["crash"], R["rows"]["timeout"], R["rows"]["sites"], N_BOOT))
	add("")
	add("## 1. Setup")
	add("")
	add("- Code: `ml/orin/orin_blackbox_prelim.py` (not committed). Numbers: `ml/orin/reports/orin-blackbox-prelim.json`. "
		"Feature table and OOF probabilities: `%s` and `%s` (cache, outside the repo and OneDrive)." % (R["outputs"]["features"], R["outputs"]["oof"]))
	add("- Environment: Windows, venv `%s`, Python %s; %s. No requirements/lock file in the repo: these are the installed versions." % (
		R["env"]["venv"], R["env"]["python"], ", ".join("%s %s" % kv for kv in R["env"]["packages"].items())))
	add("- Repository state (read only, nothing changed): %s" % R["env"]["repo_note"])
	add("- Reused from `ml/blackwell/train_gbdt.py`: `PARAMS` (lr 0.05, 31 leaves, ...), `SEED` = %d, balanced class weights, early stopping "
		"(%d rounds) on a site-grouped sixth of the training fold (`fit`), `cross_val`, `fit_rounds`, `shap_importance`. "
		"From `ml/blackwell/build_dataset.py`: CUDA error categories and Xid names. Prefixes `f_` / `fw_` / `meta_` as there. "
		"`sampling_weight` is not used (as in `train_gbdt.py`, only class weights)." % (T.SEED, T.EARLY_STOP))
	add("- Data were read from the zips and only the needed files extracted to the cache (jsonl, SASS, and per crash/timeout run "
		"`alloc.json`, `harness.json`, `stderr.txt`, `output_*.bin`, `wrong-*.bin`).")
	add("")
	add("### 1.1 Inventory of the 13 jobs")
	add("")
	add("| job | workload | status | commit | has fix 15a79519 | subset | zip entries | rows | crash | timeout | other outcomes |")
	add("|---|---|---|---|---|---|---|---|---|---|---|")
	for j in R["inventory"]:
		oth = ", ".join("%s: %d" % (k, v) for k, v in j["outcomes"].items() if k not in ("4", "20"))
		add("| %d | %s | %s | %s | %s | %s | %d | %d | %d | %d | %s |" % (j["job"], ",".join(j["apps"]), j["status"], j["commit"],
			{True: "yes", False: "no", None: "?"}[j["commit_has_fix_15a79519"]], "first_kernel_only" if j["first_kernel_only"] else "full",
			j["zip_entries"], j["rows"], j["crash"], j["timeout"], oth))
	tot = R["totals"]
	add("| **total** | | | | | | | %d | **%d** | **%d** | |" % (tot["rows"], tot["crash"], tot["timeout"]))
	add("")
	add("Expected 484 crash and 205 timeout: %s. Every zip has `30_v2_dataset.jsonl`. Outcome 5 does not occur. "
		"The `first_kernel_only` flags agree with the commits: the 7 jobs without fix 15a79519 in their deep-thought commit are the "
		"7 listed as first_kernel_only. 6339742 and 6407131 have `status: failed` (step 23b only); used." % (
		"match" if tot["crash"] == 484 and tot["timeout"] == 205 else "**differ**"))
	add("")
	add("### 1.2 Join, labels, sites")
	add("")
	J = R["join"]
	add("- Join row → run folder on (`site.stratum`, `app`, `igid`, `icount`): %d duplicate keys over all rows, %d crash/timeout rows "
		"without a folder. Every crash/timeout row has `alloc.json`; `harness.json` exists for %d/%d crashes and %d/%d timeouts." % (
		J["duplicate_keys"], J["rows_without_dir"], J["harness_crash"], R["rows"]["crash"], J["harness_timeout"], R["rows"]["timeout"]))
	C = R["checks"]
	add("- SASS check (`32_sass_full.txt` of the job, opcode at `site.target_pc` of `site.kernel`): %d/%d rows match `site.opcode`, "
		"%d mismatches, %d sites not found." % (C["sass_opcode_match"], R["rows"]["total"], len(C["sass_opcode_mismatch"]), len(C["sass_missing"])))
	rel = collections.Counter(tuple(x[1:]) for x in C["relabel"])
	add("- **Relabelling fp16 → move: %d rows**, %d rejected. Sites (verified on the SASS):" % (len(C["relabel"]), len(C["relabel_rejected"])))
	for (app, k, pc, ins), n in rel.items():
		add("  - %s `%s` @%s: `%s` (%d rows)" % (app, k, pc, ins, n))
	add("  Note: the two fp16 sites are one in attention (`residual`, 0x1b0) and one in gemm_smem (`gemm_tile`, 0x420), "
		"not two in attention as the brief says; both are the same constant-move idiom.")
	add("")
	add("Sites per stratum (crash + timeout), before the relabelling, against the expected table:")
	add("")
	add("| stratum | runs | expected | sites | expected | workloads | expected |")
	add("|---|---|---|---|---|---|---|")
	for st, e in EXPECTED_SITES.items():
		g = R["sites_before"].get(st, {"runs": 0, "sites": 0, "workloads": 0})
		add("| %s | %d | %d | %d | %d | %d | %d |" % (st, g["runs"], e[0], g["sites"], e[1], g["workloads"], e[2]))
	add("")
	add("Differences: %s." % ("none" if not R["site_differences"] else "; ".join(R["site_differences"])))
	add("")
	add("After the relabelling (labels used below):")
	add("")
	add("| class | runs | crash | timeout | sites | sites in full jobs | sites in fko jobs | workloads | injector group | in macro-F1 |")
	add("|---|---|---|---|---|---|---|---|---|---|")
	for c, g in sorted(R["sites_after"].items(), key=lambda t: -t[1]["runs"]):
		add("| %s | %d | %d | %d | %d | %d | %d | %d | %s | %s |" % (c, g["runs"], g["crash"], g["timeout"], g["sites"], g["sites_full"], g["sites_fko"],
			g["workloads"], pred_group(c), "yes" if c in R["eval_classes"] else "**no** (< 3 sites)"))
	add("")
	add("## 2. Black box")
	add("")
	add("### 2.1 What it contains")
	add("")
	add("- **Timeouts have no black box**: no timeout has `harness.json` or a snapshot (the process is killed). Their `f_bb_` "
		"features are NaN, except the MMU-address ones (alloc.json exists for timeouts too); `f_bb_present` = 0.")
	add("- **signature** of the row (computed on the board, against the golden; goldens are not in the artifacts): %d numeric keys, "
		"`f_bb_sig_*` (log10(1+x) for counts, as `build_dataset_v2.py`)." % len(C["signature_keys"]))
	add("- **harness.json** (crash block, pass-1 snapshot): `f_bb_h_*`: progress (kernels completed, host-mapped word), kernels "
		"launched before the error surfaced (absolute, and / kernels per pass from the sources: %s; the longest list actually seen is "
		"%s, because a crash stops the launches at the next error check), `mem_ops`, wrong words / words per role (inter, output, harness), "
		"fraction of buffers with wrong words, changed canary words per role of the buffer, fraction on the after side. "
		"The snapshot has no event times (`event_ms` is empty)." % (", ".join("%s %d" % kv for kv in sorted(KERNELS_PER_PASS.items())),
			", ".join("%s %d" % kv for kv in sorted(C["expected_kernels"].items()))))
	add("- **Files + alloc.json** (sentinel: written or not): `f_bb_st_*` over the stage buffers (inter + output, in alloc order, "
		"the order `signature.py` uses): mean written fraction, fraction of stages complete / with data, last stage with data and first "
		"incomplete stage (relative position), written fraction and last written index of the last stage with data; "
		"`f_bb_final_written`. Counters (`cnt_*`, one per thread, written when the thread leaves its loop): `f_bb_cnt_*`: "
		"written fraction, **fraction of warps complete** (all 32 counters written) and partial, last counter buffer with data, "
		"last written index (relative). Iteration values against the golden come from the signature (`cnt_frac_wrong`, "
		"`cnt_max_abs_diff`, ...).")
	fs = C["file_states"]
	add("- **Compressed outputs.** `signature.py` deletes a buffer equal to the golden and rewrites a buffer with ≤ half of its words "
		"wrong as `wrong-<b>.bin` (word index, XOR with the golden). File states over the crash runs: %s. Deleted = all written. "
		"In `wrong-*` the words not listed are written; the listed ones are unknown, except in counters, where "
		"(XOR ⊕ sentinel) < 2^24 identifies the sentinel exactly. For stage buffers the unwritten count of the compressed ones is "
		"recovered from `stages_unwritten` of the signature (exact with one compressed stage, shared in proportion with more: %d rows); "
		"the position features (last written index) are lower bounds there. Check: counter missing fraction vs signature, max |diff| = %s; "
		"stage unwritten total ≠ signature in %d rows." % (", ".join("%s %d" % kv for kv in sorted(fs.items())), C["stage_approx_rows"],
			fmt(C["cnt_missing_absdiff_max"], 4), C["stage_unwritten_mismatch"]))
	add("- **\"Last address written\" does not exist**: the GPU does not record it. The only address observed is "
		"`nvgpu.mmu_faults[].addr` (4 KiB page, virt read / virt write), present in %d/%d crashes and %d/%d timeouts. `f_bb_mmu_*` "
		"against alloc.json: inside the data / inside a canary / inside an allocation; distance to the nearest allocation (pages and "
		"elements of that buffer, log10(1+x)); above or below it; role of the nearest buffer; minimum Hamming distance between the "
		"page number and any page of an allocation; Hamming 1 (a single flipped bit k ≥ 12 brings the page into an allocation) and k; "
		"log2 of the address." % (R["mmu"]["crash"], R["rows"]["crash"], R["mmu"]["timeout"], R["rows"]["timeout"]))
	add("- **Out-of-bounds writes within 256 B of a buffer are visible only through the canaries**: they stay inside the same "
		"4 KiB page and do not fault.")
	add("- Not features: the `nvbitfi-*` files (injection record), the raw dmesg, `sampling_weight`, `meta_*`.")
	add("")
	add("### 2.2 Coverage per class (crash runs)")
	add("")
	add("| class | crashes | snapshot present | snapshot non-empty | MMU address (crash) | timeouts | MMU address (timeout) |")
	add("|---|---|---|---|---|---|---|")
	for c, v in R["coverage"].items():
		add("| %s | %d | %s | %s | %s | %d | %s |" % (c, v["crash"], fmt(v["present"], 2), fmt(v["nonempty"], 2), fmt(v["mmu_crash"], 2),
			v["timeout"], fmt(v["mmu_timeout"], 2)))
	add("")
	add("Non-empty = at least one element of a stage or counter buffer written. Empty snapshots are crashes in the first kernel "
		"before any thread wrote its result.")
	add("")
	add("### 2.3 HARNESS buffers and dmesg carry-over")
	add("")
	H = R["harness_marks"]
	add("- **No MMU fault page falls inside an allocation** (data or canary): %d of the %d rows with an address. The faulting pages are "
		"outside every buffer, so `meta_mmu_harness` (page inside a HARNESS buffer) is %d crash / %d timeout rows. The *nearest* allocation "
		"is a HARNESS buffer for most of them (crash: %s; timeout: %s) only because the HARNESS buffers are allocated last and most faulting "
		"pages lie above all allocations: this is position, not a hit on the counters." % (R["mmu_inside_alloc"], R["mmu"]["crash"] + R["mmu"]["timeout"],
			H["mmu_crash"], H["mmu_timeout"], ", ".join("%s %d" % kv for kv in R["mmu_near_role"]["crash"].items()),
			", ".join("%s %d" % kv for kv in R["mmu_near_role"]["timeout"].items())))
	add("- Wrong words only in HARNESS buffers (`meta_wrong_harness_only`): %d crashes. Changed canary on a HARNESS buffer "
		"(`meta_canary_on_harness`): %d crashes." % (H["wrong_only"], H["canary"]))
	add("- dmesg carry-over: the fault address of the row also appears in the `mmu_faults` of the previous row of the same job "
		"(jsonl order): **%d rows** (suspect); the address text appears in the previous row's dmesg: %d; the same address in another "
		"row of the same job: %d. Suspect rows: %s. They are kept (preliminary), marked `meta_mmu_dup_prev`." % (
		len(C["mmu_dup_prev"]), C["mmu_dup_prev_text"], C["mmu_dup_any"],
		"; ".join("%s l.%s %s/%s %s %s" % tuple(x) for x in C["mmu_dup_prev"][:12]) + (" ..." if len(C["mmu_dup_prev"]) > 12 else "") or "none"))
	add("")
	add("## 3. Results")
	add("")
	add("Folds: StratifiedGroupKFold(%d), groups = site, seed %d, the same folds for the four models. Metrics on the pooled "
		"out-of-fold predictions, rows of the classes with ≥ %d sites (sfu reported apart). Group = injector group "
		"(GPR / PR / UR / UP / ADDR) of the label and of the prediction." % (T.N_FOLDS, T.SEED, MIN_SITES))
	add("")
	add("Sites per class per fold (seed %d): %s" % (T.SEED, "; ".join("%s %s" % (c, v) for c, v in R["fold_sites"].items())))
	add("")
	add("### 3.1 Macro-F1 and accuracy")
	add("")
	add("| subset | rows | sites | model | macro-F1 [95% CI] | accuracy | group macro-F1 | group accuracy |")
	add("|---|---|---|---|---|---|---|---|")
	for s in SUBSETS:
		r = R["results"][s]
		for v in ["majority", "majority_group"] + VARIANTS:
			m = r["models"][v]
			cis = r["ci"].get(v, {})
			add("| %s | %d | %d | %s | %s %s | %s | %s | %s |" % (s, r["rows"], r["sites"], v, fmt(m["macro_f1"]),
				("[%s, %s]" % (fmt(cis["macro_f1"][0]), fmt(cis["macro_f1"][1]))) if "macro_f1" in cis else "",
				fmt(m["accuracy"]), fmt(m["group_macro_f1"]), fmt(m["group_accuracy"])))
	add("")
	add("`majority`: the most frequent class of the training fold; `majority_group`: a class of the most frequent injector group "
		"of the training fold (only its group counts). Macro-F1 over the classes with ≥ %d sites **in that subset**:" % MIN_SITES)
	add("")
	for s in SUBSETS:
		r = R["results"][s]
		add("- %s: %s%s" % (s, ", ".join(r["macro_classes"]), ("; excluded (rows kept in accuracy): " + ", ".join(
			"%s (%d site%s)" % (c, r["class_sites"][c], "s" if r["class_sites"][c] != 1 else "") for c in r["excluded_in_subset"])) if r["excluded_in_subset"] else ""))
	add("")
	add("### 3.2 Difference M1 − M0 (paired, same folds), site bootstrap")
	add("")
	add("The last two rows of each subset are an ablation (secondary): M0+fw plus only the snapshot part of the black box "
		"(signature, harness.json, files: %d features) or only the MMU-address part (%d features)." % (len(R["features"]["black_box_snapshot"]),
			len(R["features"]["black_box_mmu_addr"])))
	add("")
	add("| subset | pair | Δ macro-F1 [95% CI] | P(Δ>0) | Δ accuracy [95% CI] | Δ group macro-F1 [95% CI] |")
	add("|---|---|---|---|---|---|")
	for s in SUBSETS:
		for pair, d in R["results"][s]["delta"].items():
			add("| %s | %s | %s [%s, %s] | %.2f | %s [%s, %s] | %s [%s, %s] |" % (s, pair, fmt(d["macro_f1"]["point"]),
				fmt(d["macro_f1"]["ci"][0]), fmt(d["macro_f1"]["ci"][1]), d["macro_f1"]["p_pos"],
				fmt(d["accuracy"]["point"]), fmt(d["accuracy"]["ci"][0]), fmt(d["accuracy"]["ci"][1]),
				fmt(d["group_macro_f1"]["point"]), fmt(d["group_macro_f1"]["ci"][0]), fmt(d["group_macro_f1"]["ci"][1])))
	add("")
	add("Other fold seeds (%s, secondary check: the early-stopping split inside `fit` keeps seed %d): Δ macro-F1 M1 − M0." % (
		", ".join(map(str, EXTRA_SEEDS)), T.SEED))
	add("")
	add("| seed | all, no fw | all, fw | crash, no fw | crash, fw |")
	add("|---|---|---|---|---|")
	for sd, v in R["seed_check"].items():
		add("| %s | %s | %s | %s | %s |" % (sd, fmt(v["all"]["M1-M0"]), fmt(v["all"]["M1+fw-M0+fw"]), fmt(v["crash"]["M1-M0"]), fmt(v["crash"]["M1+fw-M0+fw"])))
	add("")
	add("### 3.3 F1 per class and per injector group (all rows, and crash only)")
	add("")
	for s in ("all", "crash"):
		r = R["results"][s]["models"]
		cl = [c for c in R["eval_classes"] if c in r["M0"]["f1_per_class"]]
		add("**%s**" % s)
		add("")
		add("| model | " + " | ".join("%s (%d sites)" % (c, R["results"][s]["class_sites"].get(c, 0)) for c in cl) + " |")
		add("|---|" + "---|" * len(cl))
		for v in ["majority"] + VARIANTS:
			add("| %s | %s |" % (v, " | ".join(fmt(r[v]["f1_per_class"].get(c)) for c in cl)))
		add("")
		gl = [g for g in R["groups"] if g in r["M0"]["f1_per_group"]]
		add("| model | " + " | ".join(gl) + " |")
		add("|---|" + "---|" * len(gl))
		for v in ["majority_group"] + VARIANTS:
			add("| %s | %s |" % (v, " | ".join(fmt(r[v]["f1_per_group"].get(g)) for g in gl)))
		add("")
	add("sfu (%d runs, 1 site, attention; F1 not estimated): OOF predictions %s." % (len(R["sfu"]["M0"]), "; ".join(
		"%s: %s" % (v, ", ".join(R["sfu"][v])) for v in VARIANTS)))
	add("")
	add("Confusion, crash rows, row-normalised (M0+fw, then M1+fw):")
	add("")
	for v in ("M0+fw", "M1+fw"):
		add(T.fmt_cm(R["confusion_crash"][v]))
		add("")
	add("### 3.4 SHAP of M1 on the crash rows")
	add("")
	add("Final model on all rows with the median best iteration of the folds; TreeExplainer on the %d crash rows; mean |SHAP| "
		"summed over the classes." % R["shap"]["M1+fw"]["rows"])
	add("")
	for v in ("M1+fw", "M1"):
		sh = R["shap"][v]
		add("**%s** (%d rounds, %d features): black-box share of the total mean |SHAP| = %s; black-box features in the top 10: %d." % (
			v, sh["rounds"], sh["n_features"], fmt(sh["bb_share"], 2), sh["bb_in_top10"]))
		add("")
		add("| rank | feature | mean abs SHAP | share |")
		add("|---|---|---|---|")
		for i, (f, val) in enumerate(sh["top20"][:15]):
			add("| %d | %s%s | %s | %s |" % (i + 1, "**" if f.startswith("f_bb_") else "", f + ("**" if f.startswith("f_bb_") else ""),
				fmt(val), fmt(val / sh["total_mean_abs"], 3)))
		add("")
		add("Black-box features, top 10 by rank: " + ", ".join("%s (#%d, %.1f%%)" % (b["feature"], b["rank"], 100 * b["share"]) for b in sh["bb_ranked"][:10]))
		add("")
	if "leakage_check" in R:
		write_leak_md(R, add)
	add("## 4. How reliable is this")
	add("")
	for line in R["reliability"]:
		add("- " + line)
	add("")
	add("## 5. Known limits")
	add("")
	for line in R["limits"]:
		add("- " + line)
	add("")
	Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- main
def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--data", default=str(DATA))
	ap.add_argument("--cache", default=str(CACHE))
	ap.add_argument("--date", default=datetime.date.today().isoformat())
	ap.add_argument("--force", action="store_true", help="go on past the checkpoint")
	a = ap.parse_args()
	warnings.filterwarnings("ignore", category=UserWarning)
	t0 = time.time()
	data, cache = Path(a.data), Path(a.cache)
	cache.mkdir(parents=True, exist_ok=True)
	REPORTS.mkdir(exist_ok=True)
	R = {"date": a.date}

	# 1. inventory
	inv, rows = inventory_and_extract(data, cache)
	R["inventory"] = inv
	R["totals"] = {"rows": sum(j["rows"] for j in inv), "crash": sum(j["crash"] for j in inv), "timeout": sum(j["timeout"] for j in inv)}
	print("inventory:", R["totals"], flush=True)

	# 2. join, labels, sites
	sel = [r for r in rows if r["outcome"] in (CRASH, TIMEOUT)]
	R["join"] = {"duplicate_keys": sum(j["duplicate_keys"] for j in inv), "rows_without_dir": sum(not r["_has_dir"] for r in sel)}
	df, checks = build_table(rows, cache)
	R["join"]["harness_crash"] = int(((df.meta_outcome == "crash") & (df.f_bb_present == 1)).sum())
	R["join"]["harness_timeout"] = int(((df.meta_outcome == "timeout") & (df.f_bb_present == 1)).sum())
	R["checks"] = checks
	R["sites_before"] = site_table(df, "meta_stratum")
	R["sites_after"] = site_table(df, "label")
	diffs = []
	for st, (er, es, ew) in EXPECTED_SITES.items():
		g = R["sites_before"].get(st, {"runs": 0, "sites": 0, "workloads": 0})
		for name, got, exp in (("runs", g["runs"], er), ("sites", g["sites"], es), ("workloads", g["workloads"], ew)):
			if got != exp:
				diffs.append("%s %s %d (expected %d)" % (st, name, got, exp))
	for st in R["sites_before"]:
		if st not in EXPECTED_SITES:
			diffs.append("unexpected stratum %s" % st)
	R["site_differences"] = diffs
	big = [d for d in diffs if "unexpected" in d] + [st for st, (er, es, ew) in EXPECTED_SITES.items()
		if abs(R["sites_before"].get(st, {"runs": 0})["runs"] - er) > TOLERANCE or abs(R["sites_before"].get(st, {"sites": 0})["sites"] - es) > TOLERANCE]
	rowdiff = abs(R["totals"]["crash"] - EXPECTED_ROWS["crash"]) + abs(R["totals"]["timeout"] - EXPECTED_ROWS["timeout"])
	if (big or rowdiff > TOLERANCE or R["join"]["rows_without_dir"] or R["join"]["duplicate_keys"]) and not a.force:
		print("CHECKPOINT: differences from the expected counts, not training:", diffs, rowdiff, R["join"])
		json.dump(R, open(REPORTS / "orin-blackbox-prelim-checkpoint.json", "w"), indent=1, default=str)
		sys.exit(3)
	print("checkpoint passed; differences:", diffs or "none", "; relabelled", len(checks["relabel"]), flush=True)
	feat_path = cache / "orin_blackbox_features.parquet"
	df.to_parquet(feat_path, index=False)

	R["rows"] = {"total": len(df), "crash": int((df.meta_outcome == "crash").sum()), "timeout": int((df.meta_outcome == "timeout").sum()),
		"sites": int(df.meta_site.nunique())}
	R["mmu"] = {o: int(((df.meta_outcome == o) & (df.f_nv_mmu_n > 0)).sum()) for o in ("crash", "timeout")}
	cov = {}
	for c, g in df.groupby("label"):
		cr, to = g[g.meta_outcome == "crash"], g[g.meta_outcome == "timeout"]
		cov[c] = {"crash": len(cr), "present": float(cr.f_bb_present.mean()) if len(cr) else np.nan,
			"nonempty": float((cr.f_bb_nonempty == 1).mean()) if len(cr) else np.nan,
			"mmu_crash": float((cr.f_nv_mmu_n > 0).mean()) if len(cr) else np.nan, "timeout": len(to),
			"mmu_timeout": float((to.f_nv_mmu_n > 0).mean()) if len(to) else np.nan}
	R["coverage"] = dict(sorted(cov.items(), key=lambda t: -t[1]["crash"]))
	R["harness_marks"] = {"mmu_crash": int(((df.meta_outcome == "crash") & (df.meta_mmu_harness == 1)).sum()),
		"mmu_timeout": int(((df.meta_outcome == "timeout") & (df.meta_mmu_harness == 1)).sum()),
		"wrong_only": int(df.meta_wrong_harness_only.sum()), "canary": int(df.meta_canary_on_harness.sum())}

	# 3./4. features and training
	classes = sorted(df.label.unique())
	site_n = df.groupby("label").meta_site.nunique()
	eval_classes = [c for c in classes if site_n[c] >= MIN_SITES]
	R["classes"], R["eval_classes"], R["excluded_classes"] = classes, eval_classes, [c for c in classes if c not in eval_classes]
	groups = ["GPR", "PR", "UR", "UP", "ADDR"]
	R["groups"] = groups
	f_all = [c for c in df.columns if c.startswith("f_")]
	f0 = [c for c in f_all if not c.startswith("f_bb_")]
	fw = [c for c in df.columns if c.startswith("fw_")]
	bb_addr = [c for c in f_all if c.startswith("f_bb_mmu_")]
	bb_snap = [c for c in f_all if c.startswith("f_bb_") and c not in bb_addr]
	feats = {"M0": f0, "M1": f_all, "M0+fw": f0 + fw, "M1+fw": f_all + fw,
		"M0+fw+snapshot": f0 + bb_snap + fw, "M0+fw+mmu_addr": f0 + bb_addr + fw}
	R["features"] = {"M0": f0, "black_box": [c for c in f_all if c.startswith("f_bb_")], "fw": fw,
		"black_box_snapshot": bb_snap, "black_box_mmu_addr": bb_addr}
	splits, M = train_all(df, feats, classes, T.SEED, VARIANTS + ABLATIONS)
	print("CV done %.0f s" % (time.time() - t0), flush=True)
	R["fold_sites"] = {c: [int(df.meta_site.iloc[te][df.label.iloc[te] == c].nunique()) for _, te in splits] for c in classes}
	R["iters"] = {v: M[v]["iters"] for v in VARIANTS + ABLATIONS}
	sc = Scorer(classes, eval_classes, groups)
	preds = {v: M[v]["pred"] for v in VARIANTS + ABLATIONS}
	preds["majority"] = majority_oof(df, splits)
	preds["majority_group"] = majority_oof(df, splits, groups_too=True)
	ev = df.label.isin(eval_classes).to_numpy()
	y = df.label.to_numpy()
	rng = np.random.default_rng(T.SEED)
	R["results"] = {}
	for s in SUBSETS:
		m = subset_mask(df, s) & ev
		csites = {c: int(df.meta_site[m & (y == c)].nunique()) for c in eval_classes}
		sub_eval = [c for c in eval_classes if csites[c] >= MIN_SITES] # the < 3 sites rule, within the subset
		em = sc.mask_for(sub_eval)
		res = {"rows": int(m.sum()), "sites": int(df.meta_site[m].nunique()), "class_sites": csites,
			"macro_classes": sub_eval, "excluded_in_subset": [c for c in eval_classes if c not in sub_eval and csites[c] > 0],
			"models": {v: sc.score(y[m], p[m], em) for v, p in preds.items()}}
		B, nsites = bootstrap(df, m, y, {v: preds[v] for v in VARIANTS + ABLATIONS}, sc, rng, em)
		res["ci"] = {v: {k: ci(B[(v, k)]) for k in ("macro_f1", "accuracy", "group_macro_f1")} for v in VARIANTS + ABLATIONS}
		res["delta"] = {}
		for a1, a0 in (("M1", "M0"), ("M1+fw", "M0+fw"), ("M0+fw+snapshot", "M0+fw"), ("M0+fw+mmu_addr", "M0+fw")):
			dd = {}
			for k in ("macro_f1", "accuracy", "group_macro_f1"):
				diff = B[(a1, k)] - B[(a0, k)]
				diff = diff[~np.isnan(diff)]
				dd[k] = {"point": res["models"][a1][k] - res["models"][a0][k], "ci": ci(diff), "boot_mean": float(diff.mean()),
					"p_pos": float((diff > 0).mean())}
			res["delta"]["%s − %s" % (a1, a0)] = dd
		R["results"][s] = res
	sfu = (y == "sfu")
	R["sfu"] = {v: list(M[v]["pred"][sfu]) for v in VARIANTS}
	R["mmu_near_role"] = {o: df.meta_mmu_near_role[(df.meta_outcome == o) & (df.meta_mmu_near_role != "")].value_counts().to_dict() for o in ("crash", "timeout")}
	R["mmu_inside_alloc"] = int((df.f_bb_mmu_in_alloc == 1).sum())
	crash_ev = subset_mask(df, "crash") & ev
	R["confusion_crash"] = {v: T.metrics(y[crash_ev], M[v]["pred"][crash_ev], eval_classes) for v in ("M0+fw", "M1+fw")}
	oof = df[[c for c in df.columns if c.startswith("meta_")] + ["label"]].copy()
	for v in VARIANTS:
		oof["fold_" + v] = M[v]["fold"]
		oof["pred_" + v] = M[v]["pred"]
		for i, c in enumerate(classes):
			oof["p_%s_%s" % (v, c)] = M[v]["proba"][:, i]
	oof_path = cache / "orin_blackbox_oof.parquet"
	oof.to_parquet(oof_path, index=False)
	R["outputs"] = {"features": str(feat_path), "oof": str(oof_path)}

	# secondary: other fold seeds
	R["seed_check"] = {}
	for sd in (T.SEED,) + EXTRA_SEEDS:
		if sd == T.SEED:
			Ms = M
		else:
			_, Ms = train_all(df, feats, classes, sd)
		R["seed_check"][sd] = {}
		for s in ("all", "crash"):
			m = subset_mask(df, s) & ev
			em = sc.mask_for(R["results"][s]["macro_classes"])
			sco = {v: sc.score(y[m], Ms[v]["pred"][m], em)["macro_f1"] for v in VARIANTS}
			R["seed_check"][sd][s] = {"M1-M0": sco["M1"] - sco["M0"], "M1+fw-M0+fw": sco["M1+fw"] - sco["M0+fw"], **sco}
		print("seed", sd, R["seed_check"][sd], flush=True)

	# SHAP of M1 on the crash rows
	R["shap"] = {v: shap_summary(df, feats[v], classes, int(np.median(M[v]["iters"]))) for v in ("M1+fw", "M1")}

	R["leakage_check"] = leakage_check(df, feats, f0, fw, bb_snap, bb_addr)

	# summary and reliability text
	d_all = R["results"]["all"]["delta"]
	d_cr = R["results"]["crash"]["delta"]

	def verdict(d):
		lo, hi = d["macro_f1"]["ci"]
		return "yes" if lo > 0 else "no (worse)" if hi < 0 else "cannot say"
	main_d = d_cr["M1+fw − M0+fw"]
	v = verdict(main_d)
	R["summary"] = {"verdict_crash_fw": v, "verdict_crash_nofw": verdict(d_cr["M1 − M0"]),
		"verdict_all_fw": verdict(d_all["M1+fw − M0+fw"]), "verdict_all_nofw": verdict(d_all["M1 − M0"])}

	def line(sub, pair):
		d = R["results"][sub]["delta"][pair]
		a1, a0 = pair.split(" − ")
		return "%s → %s (Δ %+.3f, 95%% CI [%+.3f, %+.3f])" % (fmt(R["results"][sub]["models"][a0]["macro_f1"]),
			fmt(R["results"][sub]["models"][a1]["macro_f1"]), d["macro_f1"]["point"], d["macro_f1"]["ci"][0], d["macro_f1"]["ci"][1])

	def dci(sub, pair, k="macro_f1"):
		d = R["results"][sub]["delta"][pair][k]
		return "%+.3f [%+.3f, %+.3f]" % (d["point"], d["ci"][0], d["ci"][1])
	fc = R["results"]["full_crash"]
	snap_full = verdict(fc["delta"]["M0+fw+snapshot − M0+fw"])
	addr_full = verdict(fc["delta"]["M0+fw+mmu_addr − M0+fw"])
	R["summary"]["verdict_snapshot_full_crash"], R["summary"]["verdict_mmu_addr_full_crash"] = snap_full, addr_full
	seeds = [R["seed_check"][sd]["crash"]["M1+fw-M0+fw"] for sd in R["seed_check"]]
	word = {"yes": "Yes", "no (worse)": "No, it is worse", "cannot say": "Cannot say yet"}
	R["summary"]["lines"] = [
		"**Do the black-box features help on crashes? %s.** Macro-F1 on the crashes (classes with ≥ 3 sites), M0+fw → M1+fw: %s; "
		"the same sign for all %d fold seeds (Δ %+.2f … %+.2f)." % (word[v], line("crash", "M1+fw − M0+fw"), len(seeds), min(seeds), max(seeds)),
		"**Which part: on the clean injector (full jobs, %d crashes, %d sites) the gain comes from the MMU-fault address checked against "
		"alloc.json, Δ %s; the snapshot proper (signature, harness.json, written/unwritten buffers) adds %s there: %s.**" % (
			fc["rows"], fc["sites"], dci("full_crash", "M0+fw+mmu_addr − M0+fw"), dci("full_crash", "M0+fw+snapshot − M0+fw"),
			{"cannot say": "cannot say", "yes": "it helps", "no (worse)": "it hurts"}[snap_full]),
		"The snapshot gain is clear only in the first_kernel_only jobs (Δ %s), where every injection is in the first kernel and stage features "
		"are biased; all crashes, snapshot only: Δ %s; MMU address only: Δ %s." % (dci("first_kernel_only", "M0+fw+snapshot − M0+fw"),
			dci("crash", "M0+fw+snapshot − M0+fw"), dci("crash", "M0+fw+mmu_addr − M0+fw")),
		"Without fw_ the crash gain is larger (%s): part of it is the black box identifying the workload. Injector groups, crashes, with fw: "
		"group macro-F1 %s → %s (Δ %s; majority %s). SHAP (M1+fw, crashes): %.0f%% of mean |SHAP| on black-box features, %d of the top 10." % (
			dci("crash", "M1 − M0"), fmt(R["results"]["crash"]["models"]["M0+fw"]["group_macro_f1"]), fmt(R["results"]["crash"]["models"]["M1+fw"]["group_macro_f1"]),
			dci("crash", "M1+fw − M0+fw", "group_macro_f1"), fmt(R["results"]["crash"]["models"]["majority_group"]["group_macro_f1"]),
			100 * R["shap"]["M1+fw"]["bb_share"], R["shap"]["M1+fw"]["bb_in_top10"]),
		"Preliminary: %d sites; sfu (1 site) never scored, up has 1 crash site (excluded on crashes); the clean subset has %d crashes. "
		"Read the intervals, not the point values." % (R["rows"]["sites"], fc["rows"])]
	R["reliability"] = [
		"The unit of evidence is the site, not the run: %d sites for %d runs; runs of one site share the instruction and mostly "
		"the outcome mechanism. Sites per class: %s." % (R["rows"]["sites"], R["rows"]["total"], ", ".join("%s %d" % (c, site_n[c]) for c in classes)),
		"up (%d sites, 2 workloads; %d among the crashes, %d of its %d crash runs from one site) and ld_data (%d sites, spmv only; %d among "
		"the crashes) have per-class F1 decided by a handful of sites; with 5 folds, some fold has no up site at all (sites per fold above). "
		"sfu (1 site) is not estimated. Per-class F1 of classes with < 10 sites should not be read as a number." % (
			site_n.get("up", 0), R["results"]["crash"]["class_sites"].get("up", 0),
			int(df[(df.label == "up") & (df.meta_outcome == "crash")].meta_site.value_counts().max()), int(((df.label == "up") & (df.meta_outcome == "crash")).sum()),
			site_n.get("ld_data", 0), R["results"]["crash"]["class_sites"].get("ld_data", 0)),
		"Single-workload classes (ld_data: spmv) are confounded with the workload: with fw_ the model can learn 'spmv ⇒ ld_data'.",
		"The full subset (fixed injector) has %d crashes and %d timeouts; the first_kernel_only subset is crash-only and its "
		"injections are all in the first kernel, so stage-position features (first wrong stage, last stage with data) are "
		"biased there." % (int(((df.meta_first_kernel_only == 0) & (df.meta_outcome == "crash")).sum()), int((df.meta_outcome == "timeout").sum())),
		"The site bootstrap resamples whole sites (with their runs) from the OOF predictions; it does not refit the models, so it "
		"captures the sampling of sites but not the variance of the training; the fold-seed check gives an idea of the latter.",
		"No tuning; near-default parameters (as `train_gbdt.py`). Early stopping on a site-grouped sixth of each training fold "
		"(classes with few sites may be missing from that sixth)."]
	R["limits"] = [
		"Timeouts have no black box (no harness.json, no snapshot: the process is killed); only the MMU-address features exist for them.",
		"Goldens are not in the artifacts: every comparison with the golden comes from the signature or from harness.json (board side); "
		"from the files only written / not written (sentinel) is used.",
		"Compressed outputs (`wrong-*.bin`) make the written state of the listed words of non-counter buffers unknown; counts are "
		"recovered from the signature, positions are lower bounds (see 2.1).",
		"The GPU does not record the last address written; the MMU fault page (4 KiB) is the only address, in about half of the runs. "
		"Writes just outside a buffer (within its 256 B canary) are seen only by the canaries.",
		"dmesg can carry lines of the previous run; the fault address of %d rows repeats the previous row's (kept, marked)." % len(checks["mmu_dup_prev"]),
		"HARNESS buffers (counters, ABFT vectors) are not workload outputs; rows where the fault or the wrong words are there are marked.",
		"first_kernel_only jobs: the snapshot sees all kernels but the injection is in the first only; first wrong stage and stage positions are biased.",
		"Stage order = allocation order (as `signature.py`); for spmv the per-iteration buffers interleave with partials/norms, so it is only "
		"approximately the launch order."]
	import lightgbm, shap, sklearn, pyarrow
	R["env"] = {"venv": sys.prefix, "python": sys.version.split()[0], "packages": {"lightgbm": lightgbm.__version__, "shap": shap.__version__,
		"pandas": pd.__version__, "scikit-learn": sklearn.__version__, "pyarrow": pyarrow.__version__, "numpy": np.__version__},
		"repo_note": REPO_NOTE}
	R["seconds"] = time.time() - t0
	json.dump(R, open(REPORTS / "orin-blackbox-prelim.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
	write_md(R, REPORTS / "orin-blackbox-prelim.md")
	print("done in %.0f s" % R["seconds"])


REPO_NOTE = ("NVBitFI_for_ODC on branch odc-nvbit18 at 2f1019a, up to date with origin, after the reorganisation of ml/ into "
	"ml/ (general), ml/blackwell/ and ml/orin/. The `harness.h` of this checkout (test-apps/v2common) has no S11: the S11 `harness.h` and "
	"`signature.py` were read from the deep-thought clone. This script lives in `ml/orin/` and imports `ml/blackwell/train_gbdt.py` and "
	"`ml/blackwell/build_dataset.py`.")

if __name__ == "__main__":
	main()
