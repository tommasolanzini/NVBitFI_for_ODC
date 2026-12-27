#!/usr/bin/env python3
# Stage-1 dataset of the v2 pilot: one row per visible run (SDC, crash, timeout). No GPU.
#
#   ~/thesis/venv-ml/bin/python ml/blackwell/build_dataset_v2.py [root[:root...]] [out.parquet]
#
# Input: the result JSONL files of <root>/dummy0 (scripts/run_v2_pilot.py, and the full
# campaign scripts/run_v2_full.py, whose cells v2full-* are the pilot cells with new seeds:
# several roots separated by ":" are one dataset, meta_campaign tells them apart); each record
# holds the observable signature computed in the run directory (test-apps/v2common/
# signature.py). Labels: ml/label_map.yaml through ml/labels.py, as v1.
#
# Columns, as ml/blackwell/build_dataset.py:
#   f_      features of v1, same names and meaning (outcome, CUDA error, Xid, output
#           signature of the final output). f_xid31_*: computed from the allocation log
#           of the run (S6), exact 64-bit bases, instead of the golden profile
#   f_v2_   new signatures: sentinel, stages, counters, ABFT, inputs, canaries, passes,
#           crash progress (T10)
#   fw_     workload one-hot
#   meta_   metadata; NEVER an input. meta_sampling_weight: weight of the site-stratified
#           draw (v2_lists.py); meta_liveness_weight: bit x time weight of registers
#   meta_ss_ site as stratum (final analysis, 2026-12-03): the pilot / full campaign draw sites
#           uniformly, the top-up (scripts/run_v2_topup.py, root logs/topup-v2-*) takes the top
#           sites to >= 20 runs; the combined data are weighted with the site as stratum, per
#           (workload, register stratum), over the valid runs m_p of site p in ALL the roots:
#             meta_ss_weight      = (n_p / N) / (m_p / M)   per-instance weight
#             meta_ss_live_weight = (W_p / W) / (m_p / M)   bit x time weight (W_p: live bit x
#                                   time of the site, as run_v2_topup.site_weights; addr: n_p)
#           both normalised to mean 1 over the valid runs of the stratum; meta_site_W, meta_site_n,
#           meta_site_runs (m_p), meta_stratum_W (W, all the sites, sampled or not), meta_stratum_n
#           (N). Memory runs: 1. meta_draw_weight: the weight of the campaign's own draw.
# Forbidden as input, as v1: the injection record, location check, Masked subclasses,
# liveness and sampling weights, suspended_s, seeds, hashes, runtime.

import glob, json, math, os, re, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ML = os.path.dirname(HERE)  # ml/
ROOT = os.path.dirname(ML)
sys.path.insert(0, HERE)
sys.path.insert(0, ML)  # labels
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import labels  # noqa: E402
import paths as P  # noqa: E402
import xid_features as xf  # noqa: E402
import build_dataset as v1  # noqa: E402
import liveness_report as lr  # noqa: E402

PILOT = P.logs("pilot-v2-2026-11-25")
OUT = P.data("stage1_v2.parquet")
V2 = ["gemm_smem", "gemm_tc", "cnn_v2", "attention", "spmv", "stencil2d", "reduce"]
SDC, MASKED = (16, 17, 18), (1, 2, 3)
SITE_LINE = 128
COREDUMP = os.environ.get("COREDUMP", "0") == "1" # campaigns run with NVBITFI_COREDUMP=1

# signature key -> v1 feature name (final output; v1 used the fp32 outputs)
V1_FROM_SIG = {"final_frac_wrong": "f_frac_wrong", "final_frac_nonfinite": "f_frac_nonfinite",
	"final_log10_max_rel": "f_log10_max_rel", "final_log10_med_rel": "f_log10_med_rel",
	"final_bit_sign": "f_bit_sign", "final_bit_exponent": "f_bit_exponent", "final_bit_mantissa": "f_bit_mantissa",
	"final_msb_max": "f_msb_max", "final_hamming_mean": "f_hamming_mean",
	"final_pattern_single": "f_pattern_single", "final_pattern_row": "f_pattern_row", "final_pattern_column": "f_pattern_column",
	"final_pattern_block": "f_pattern_block", "final_pattern_scattered": "f_pattern_scattered",
	"final_frac_rows": "f_frac_rows", "final_frac_cols": "f_frac_cols", "final_bbox_fill": "f_bbox_fill",
	"final_eq_warp32": "f_eq_warp32", "final_in_tile16": "f_bbox_in_tile16"}
# signature key -> new feature (f_v2_<key>)
V2_SIG = ["final_frac_unwritten", "final_log10_bad", "stages_wrong_frac", "first_wrong_stage", "stage_growth_log10",
	"stages_unwritten", "cnt_frac_wrong", "cnt_frac_missing", "cnt_max_abs_diff", "cnt_warps", "cnt_full_warp",
	"abft_available", "abft_bad_cols", "abft_bad_rows", "abft_vectors_changed", "inputs_changed", "inputs_words",
	"inputs_max_bits", "inputs_bits_per_word", "const_changed", "canary_words", "canary_min_distance", "canary_before",
	"canary_bits_mean", "canary_on_input", "pass2_correct", "pass2_inputs_changed"]
# Not features: crash_progress and the presence of harness.json. Under the injector a kernel
# error ends the process inside the tool (exit(1) after the record), before the harness can
# write harness.json, so on FI crashes they are always missing; under beam the harness writes
# them. A feature must be the same in FI and beam.
PERSISTENCE = ["none", "transient", "persistent", "persistent_memory", "persistent_beyond"]
LOG1P = {"stages_unwritten", "cnt_max_abs_diff", "cnt_warps", "abft_bad_cols", "abft_bad_rows", "inputs_words", "canary_words"}


def outcome_class(o):
	return "sdc" if o in SDC else "masked" if o in MASKED else "crash" if o in (5, 20) else "timeout" if o == 4 else "other"


# ---- Xid 31 with the allocation log of the run (S6): exact bases
def xid31_alloc(addr, alloc):
	f = {"f_xid31_above_2_47": int(addr >= 1 << 47)}
	if not alloc:
		return f
	P = xf.PAGE
	ranges = [(b["base"], b["base"] + b["bytes"] + 2 * alloc["canary"]) for b in alloc["buffers"]]
	page = addr >> P << P

	def inside(a):
		return any(lo < a + (1 << P) and a < hi for lo, hi in ranges)
	f["f_xid31_low23_in_buf"] = int(inside(page))
	end = max(hi for _, hi in ranges)
	eob = ((end - 1) >> xf.CHUNK) + 1 << xf.CHUNK
	f["f_xid31_end_of_block"] = int(page == eob)
	pages = np.unique(np.concatenate([np.arange(lo >> P, ((hi - 1) >> P) + 1, dtype=np.int64) for lo, hi in ranges]))
	f["f_xid31_hamming_min"] = int(min(bin(int(p << P) ^ page).count("1") for p in pages[:: max(1, len(pages) // 4096)]))
	if f["f_xid31_low23_in_buf"] or f["f_xid31_end_of_block"]:
		return f
	for k in range(P, 48):
		if inside(page ^ (1 << k)):
			f.update({"f_xid31_bit_to_buf": 1, "f_xid31_k": k})
			return f
	f["f_xid31_bit_to_buf"] = 0
	return f


def xid_features(app, dmesg, alloc):
	f = xf.features("__none__", dmesg) # Xid 13 and access type; the v1 address part needs a profile
	for k in ("f_xid31_low23_in_buf", "f_xid31_end_of_block", "f_xid31_hamming_min", "f_xid31_bit_to_buf", "f_xid31_k"):
		f[k] = np.nan
	m = [x for x in xf.RE_FAULT.finditer((dmesg or "").replace("; ", "\n"))]
	if m:
		f.update(xid31_alloc(int(m[0].group(1).replace("_", ""), 16), alloc))
	return f


# ---- lightweight GPU coredump (S11, scripts/coredump.py): quantities that a beam run has too
CD_EXC = ["invalid_address", "misaligned", "out_of_range", "illegal_instruction", "stack_overflow", "other"]
CD_OPS = ["LDG", "STG", "LD", "ST", "LDS", "STS", "LDSM", "LDL", "STL", "ATOMG", "ATOM", "ATOMS", "RED", "REDG", "LDGSTS"]
CD_ACCESS = ["load", "store", "atomic", "other"]
CD_SPACE = ["global", "shared", "local", "generic", "constant"]
# errorpc checked on pilot crashes (scripts/v2_coredump_check.py): if it can land in NVBit
# code, the instruction is not used and only the address is (decision of 2026-11-27)
CD_USE_INSTR = os.environ.get("CD_USE_INSTR", "1") == "1"


def cd_address(a, alloc):
	"""Address of the faulting access against the allocation log of the run."""
	f = {"f_cd_addr_log2": float(np.log2(a + 1)), "f_cd_addr_above_2_47": int(a >= 1 << 47)}
	if not alloc:
		return f
	c = alloc["canary"]
	bufs = [(b["data"], b["data"] + b["bytes"], b["elem"], b["bytes"]) for b in alloc["buffers"]]
	f["f_cd_addr_in_buf"] = int(any(lo <= a < hi for lo, hi, _, _ in bufs))
	f["f_cd_addr_in_canary"] = int(not f["f_cd_addr_in_buf"] and any(lo - c <= a < hi + c for lo, hi, _, _ in bufs))
	f["f_cd_addr_misaligned"] = np.nan
	for lo, hi, el, _ in bufs:
		if lo <= a < hi:
			f["f_cd_addr_misaligned"] = int((a - lo) % el != 0)
	# one bit from a valid pointer: a ^ 2^k inside a buffer; bit position against the element
	# size (below: a misaligned element) and the buffer size (above: beyond the buffer)
	# (inside a buffer, the neighbour must also be aligned: only a misaligned access counts)
	f.update({"f_cd_one_bit": 0, "f_cd_bit": np.nan, "f_cd_bit_rel_elem": np.nan, "f_cd_bit_rel_size": np.nan, "f_cd_bit_below_elem": np.nan})
	if f["f_cd_addr_in_buf"] and not f["f_cd_addr_misaligned"]:
		f["f_cd_one_bit"] = np.nan # a valid aligned address: nothing to explain
		return f
	for k in range(64):
		v = a ^ (1 << k)
		hit = next(((lo, el, n) for lo, hi, el, n in bufs if lo <= v < hi and (v - lo) % el == 0), None)
		if hit:
			lo, el, n = hit
			f.update({"f_cd_one_bit": 1, "f_cd_bit": k, "f_cd_bit_rel_elem": k - np.log2(el),
				"f_cd_bit_rel_size": k - np.log2(n), "f_cd_bit_below_elem": int(k < np.log2(el))})
			break
	return f


def cd_features(cd, alloc):
	names = (["f_cd_present"] + ["f_cd_exc_" + e for e in CD_EXC] + ["f_cd_addr_ok", "f_cd_addr_log2", "f_cd_addr_above_2_47",
		"f_cd_addr_in_buf", "f_cd_addr_in_canary", "f_cd_addr_misaligned", "f_cd_one_bit", "f_cd_bit", "f_cd_bit_rel_elem",
		"f_cd_bit_rel_size", "f_cd_bit_below_elem"])
	if CD_USE_INSTR:
		names += ["f_cd_op_" + o for o in CD_OPS + ["other"]] + ["f_cd_access_" + x for x in CD_ACCESS] + ["f_cd_space_" + x for x in CD_SPACE]
	f = dict.fromkeys(names, np.nan)
	f["f_cd_present"] = int(bool(cd and cd.get("exception")))
	if not f["f_cd_present"]:
		return f
	for e in CD_EXC:
		f["f_cd_exc_" + e] = int(cd.get("exception_cat") == e)
	if CD_USE_INSTR and cd.get("opcode"):
		op = cd["opcode"].split(".")[0]
		for o in CD_OPS:
			f["f_cd_op_" + o] = int(op == o)
		f["f_cd_op_other"] = int(op not in CD_OPS)
		for x in CD_ACCESS:
			f["f_cd_access_" + x] = int(cd.get("access") == x)
		for x in CD_SPACE:
			f["f_cd_space_" + x] = int(cd.get("space") == x)
	f["f_cd_addr_ok"] = int(bool(cd.get("address_ok")))
	# shared and local addresses are window offsets, not pointers of the allocation log
	if cd.get("address_ok") and cd.get("address") is not None and cd.get("space") in ("global", "generic"):
		f.update(cd_address(int(cd["address"]), alloc))
	return f


def base_features(app, r):
	oc = outcome_class(r["outcome"])
	f = {"f_out_sdc": int(oc == "sdc"), "f_out_crash": int(oc == "crash"), "f_out_timeout": int(oc == "timeout")}
	err = r.get("cuda_error") or ""
	for v in v1.CUDA_ERRORS.values():
		f["f_cuda_" + v] = int(v1.CUDA_ERRORS.get(err) == v)
	f["f_cuda_other"] = int(bool(err) and err not in v1.CUDA_ERRORS)
	xids = [int(x) for x in r.get("xids") or []]
	for num, name in v1.XIDS.items():
		c = xids.count(num)
		f["f_xid_" + name] = int(c > 0)
		f["f_xid_%s_count" % name] = c
	f["f_xid_other"] = int(any(x not in v1.XIDS for x in xids))
	for w in V2:
		f["fw_wl_" + w] = int(app == w)
	return f


def sig_features(sig):
	f = {}
	for k, name in V1_FROM_SIG.items():
		v = sig.get(k)
		f[name] = np.nan if v is None else float(v)
	n_bad = sig.get("final_log10_bad")
	f["f_log10_wrong"] = np.nan if n_bad is None else float(n_bad)
	for k in V2_SIG:
		v = sig.get(k)
		if v is not None and k in LOG1P:
			v = math.log10(1 + v)
		f["f_v2_" + k] = np.nan if v is None else float(v)
	pers = sig.get("persistence")
	for p in PERSISTENCE:
		f["f_v2_persist_" + p] = int(pers == p)
	f["f_v2_crash_in_rerun"] = int(bool(pers) and pers.startswith("crash_in_pass"))
	return f


def run_dirs(root):
	"""(record, run directory, injector)"""
	for path in sorted(glob.glob(root + "/dummy0/v2*reg-*/logs/*/results-*.jsonl")):
		cell = path.split("/dummy0/")[1].split("/")[0]
		app = path.split("/logs/")[1].split("/")[0]
		for line in open(path, encoding="utf-8"):
			r = json.loads(line)
			yield r, "%s/dummy0/%s/logs/%s/%s-group%s-model%s-icount%s" % (root, cell, app, app, r["igid"], r.get("bfm", 0), r["icount"]), "reg", cell
	for path in sorted(glob.glob(root + "/dummy0/v2*mem-*/results-mode*.jsonl")):
		cell = path.split("/dummy0/")[1].split("/")[0]
		mode = re.search(r"results-mode(\w)", path).group(1)
		for line in open(path, encoding="utf-8"):
			r = json.loads(line)
			yield r, "%s/dummy0/%s/runs-mode%s/icount%s" % (root, cell, mode, r["icount"]), "mem", cell


_LIVE = {}


def live_weight(root, app, r):
	if app not in _LIVE:
		p = "%s/liveness/%s/liveness.jsonl" % (root, app)
		_LIVE[app] = lr.site_table(lr.load(p)) if os.path.isfile(p) else None
	t = _LIVE[app]
	if t is None or r.get("reg_type") not in lr.BITS or r.get("group") in ("addr", "addr_store"):
		return np.nan
	try:
		w = lr.weight(t, r)
	except (KeyError, ValueError, TypeError):
		return np.nan
	return np.nan if w is None else w


def buffer_role(alloc, idx, offset):
	"""Role of the buffer of a memory target and whether the word is in a canary."""
	if not alloc or idx is None or idx < 0 or idx >= len(alloc["buffers"]):
		return "", ""
	b = alloc["buffers"][idx]
	c = alloc["canary"]
	canary = offset is not None and (offset < c or offset >= c + b["bytes"])
	return b["role"], int(canary)


def campaign_of(root):
	b = os.path.basename(root)
	return "pilot-v2" if b.startswith("pilot-v2") else "topup-v2" if b.startswith("topup-v2") else "full-v2"


def all_runs(roots):
	for root in roots:
		for r, rd, inj, cell in run_dirs(root):
			# one cell name for the pilot and the full campaign (v2full-reg-x -> v2reg-x)
			yield root, r, rd, inj, cell.replace("v2full-reg-", "v2reg-").replace("v2full-mem-", "v2mem-").replace("v2topup-reg-", "v2reg-")


SS_COLS = ["meta_draw_weight", "meta_ss_weight", "meta_ss_live_weight", "meta_site_W", "meta_site_n", "meta_site_runs", "meta_stratum_W", "meta_stratum_n"]


def site_stratum_weights(df):
	"""meta_ss_* columns (header): site as stratum over the valid runs of all the roots."""
	import run_v2_topup as TU
	import v2_lists
	df["meta_draw_weight"] = df.meta_sampling_weight
	for c in SS_COLS[1:]:
		df[c] = np.nan
	mem = df.meta_injector == "mem"
	df.loc[mem, ["meta_ss_weight", "meta_ss_live_weight"]] = 1.0
	reg = df[~mem & (df.meta_stratum != "")]
	for (app, st), g in reg.groupby(["meta_app", "meta_stratum"]):
		prof = v2_lists.read_pcprofile("%s/profiles/pc-%s.txt" % (PILOT, app))
		table = lr.site_table(lr.load("%s/liveness/%s/liveness.jsonl" % (PILOT, app)))
		W = TU.site_weights(prof, table, st)
		N, Wtot = sum(e["n_p"] for e in W.values()), sum(e["W"] for e in W.values())
		keys = list(zip(g.meta_site_kernel, g.meta_site_pc.astype(int)))
		missing = {k for k in keys if k not in W}
		assert not missing, (app, st, list(missing)[:3])
		valid = g.meta_valid.to_numpy() == 1
		m = pd.Series([k for k, v in zip(keys, valid) if v]).value_counts().to_dict()
		M = sum(m.values())
		n_p = np.array([W[k]["n_p"] for k in keys], float)
		W_p = np.array([W[k]["W"] for k in keys], float)
		m_p = np.array([m.get(k, 0) for k in keys], float)
		with np.errstate(divide="ignore", invalid="ignore"):
			sw = np.where(m_p > 0, (n_p / N) / (m_p / M), np.nan)
			lw = np.where(m_p > 0, (W_p / Wtot) / (m_p / M), np.nan) if Wtot > 0 else sw
		sw = sw / np.nanmean(sw[valid])
		lw = lw / np.nanmean(lw[valid]) if np.nansum(lw[valid]) > 0 else lw
		df.loc[g.index, "meta_ss_weight"] = sw
		df.loc[g.index, "meta_ss_live_weight"] = lw
		df.loc[g.index, "meta_site_W"] = W_p
		df.loc[g.index, "meta_site_n"] = n_p
		df.loc[g.index, "meta_site_runs"] = m_p
		df.loc[g.index, "meta_stratum_W"] = Wtot
		df.loc[g.index, "meta_stratum_n"] = N
	return df


def main():
	roots = [os.path.abspath(x) for x in sys.argv[1].split(":")] if len(sys.argv) > 1 else [PILOT]
	dest = sys.argv[2] if len(sys.argv) > 2 else OUT
	rows, problems, unmapped, outcomes = [], [], {}, {}
	for root, r, rd, inj, cell in all_runs(roots):
		camp = campaign_of(root)
		app = r["app"]
		oc = outcome_class(r["outcome"])
		outcomes[(inj, oc)] = outcomes.get((inj, oc), 0) + 1
		alloc = None
		for p in (rd + "/alloc.json", P.apps_data(app, "golden_alloc.json")):
			if os.path.isfile(p):
				alloc = json.load(open(p, encoding="utf-8"))
				break
		injected = bool(r.get("injected")) and r.get("suspended_s", 0) <= 0.5
		row = {"injector": inj, "group": r.get("group") if inj == "reg" else r.get("structure"), "reg_class": r.get("reg_type", ""),
			"opcode": r.get("opcode", ""), "mem_mode": r.get("mode", ""), "fault_model": "single_bit", "app": app,
			"outcome_class_for_rates": oc, "valid_for_rates": int(injected and oc != "other")}
		cls = labels.label(row)
		if cls is None:
			key = (inj, row["group"], row["reg_class"], row["opcode"])
			unmapped[key] = unmapped.get(key, 0) + 1
			continue
		site = ("%s|%s|%s" % (app, r.get("kernel"), r.get("pc")) if inj == "reg" else
			"%s|mem_%s|buf%s|line%d" % (app, r.get("structure"), r.get("buffer"), int(r.get("offset") or 0) // SITE_LINE))
		role, canary = buffer_role(alloc, r.get("buffer"), r.get("offset")) if inj == "mem" and r.get("structure") == "global" else ("", "")
		d = {"meta_run_id": "%s/%s/%d" % (camp, cell, r["icount"]), "meta_campaign": camp, "meta_cell": cell, "meta_icount": r["icount"],
			"meta_app": app, "meta_workload": app, "meta_kernel": str((r.get("kernel") if inj == "reg" else r.get("kernel_name")) or ""),
			"meta_kernel_index": r.get("kcount", r.get("flip_kernel")), "meta_pc": r.get("pc"), "meta_opcode": r.get("opcode", ""),
			"meta_injector": inj, "meta_group": row["group"], "meta_igid": r.get("igid", ""), "meta_reg_class": row["reg_class"],
			"meta_mem_mode": row["mem_mode"], "meta_buffer": r.get("buffer", ""), "meta_buffer_role": role, "meta_canary": canary,
			"meta_offset": r.get("offset"), "meta_stratum": (r.get("site") or {}).get("stratum", ""),
			"meta_site_kernel": (r.get("site") or {}).get("kernel", ""), "meta_site_pc": (r.get("site") or {}).get("target_pc", -1),
			"meta_stratum_instances": (r.get("site") or {}).get("stratum_instances", np.nan),
			"meta_sampling_weight": r.get("sampling_weight", 1.0), "meta_liveness_weight": live_weight(root, app, r) if inj == "reg" else 1.0,
			"meta_outcome_class_for_rates": oc, "meta_valid": row["valid_for_rates"], "meta_site": site,
			"label": cls, "split": "train", "trainable": 1}
		if not row["valid_for_rates"] or oc not in ("sdc", "crash", "timeout"):
			rows.append(dict(d, _visible=0))
			continue
		d.update(base_features(app, r))
		d.update(xid_features(app, r.get("dmesg") or "", alloc))
		if COREDUMP:
			d.update(cd_features(r.get("coredump"), alloc))
		sig = r.get("signature") or {}
		if not sig:
			problems.append(("no_signature", d["meta_run_id"]))
		d.update(sig_features(sig))
		d["_visible"] = 1
		rows.append(d)
	df = site_stratum_weights(pd.DataFrame(rows))
	allruns = df[["meta_run_id", "meta_campaign", "meta_app", "meta_injector", "meta_group", "meta_stratum", "meta_stratum_instances", "meta_site", "meta_outcome_class_for_rates",
		"meta_valid", "meta_sampling_weight", "meta_liveness_weight", "label"] + SS_COLS]
	os.makedirs(os.path.dirname(dest), exist_ok=True)
	allruns.to_parquet(dest.replace(".parquet", "_allruns.parquet"), index=False)
	df = df[df["_visible"] == 1].drop(columns="_visible").reset_index(drop=True)
	for c in ("meta_icount", "meta_offset", "meta_kernel_index"):
		df[c] = pd.to_numeric(df[c], errors="coerce")
	for c in ("meta_buffer", "meta_canary", "meta_igid", "meta_pc"):
		df[c] = df[c].astype(str)
	df.to_parquet(dest, index=False)
	feats = [c for c in df.columns if c.startswith("f_")]
	json.dump({"source": [P.rel(x) for x in roots], "rows": len(df), "all_runs": len(allruns), "features": feats,
		"v2_features": [c for c in feats if c.startswith("f_v2_")], "workload_features": [c for c in df.columns if c.startswith("fw_")],
		"problems": problems, "unmapped": {"|".join(map(str, k)): v for k, v in unmapped.items()},
		"outcomes": {"%s|%s" % k: v for k, v in outcomes.items()}}, open(dest.replace(".parquet", ".json"), "w", encoding="utf-8"), indent=1)
	print("%d visible rows (%d runs), %d features (%d v2) -> %s" % (len(df), len(allruns), len(feats), sum(c.startswith("f_v2_") for c in feats), dest))
	print("unmapped:", unmapped or "none")
	print("problems:", len(problems), problems[:5])


if __name__ == "__main__":
	main()
