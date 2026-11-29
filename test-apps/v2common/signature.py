#!/usr/bin/env python3
"""Observable signature of a v2 run (T10, docs/workloads-v2-design.md section 3).

Run by scripts/run_one_injection.py in the run directory, after the classification:
prints one JSON object (stored as "signature" in the results JSONL), then compresses the
outputs: a buffer equal to the golden is deleted, a wrong one becomes wrong-<name>.bin
(uint32 pairs: word index, output XOR golden), as the large v1 workloads. A buffer with
more than half of its words wrong stays as output_<name>.bin.

Everything here comes from files the workload writes (outputs, harness.json, alloc.json):
the same data exist in a beam run. Nothing from the injector.

    python3 signature.py <workload dir>       (the per-workload signature.py calls this)
"""
import json, math, os, sys
import numpy as np

SENT = {2: 0x7E5A, 4: 0x7FBADBAD, 8: 0x7FF4BADBADBADBAD}
UINT = {2: "<u2", 4: "<u4", 8: "<u8"}
FLOAT = {2: "<f2", 4: "<f4", 8: "<f8"}
BITS = {2: 16, 4: 32, 8: 64}
MANT = {2: 10, 4: 23, 8: 52} # mantissa bits: lower = mantissa, up to the top bit = exponent
REL_FLOOR = 1e-10
# 2D shape of the buffers with a matrix layout (rows, columns); the others are (1, n)
SHAPES = {
	"gemm_smem": {"C": (288, 288)},
	"gemm_tc": {"D": (256, 256), "AB": (256, 256)},
	"cnn_v2": {"probs": (32, 10), "logits": (32, 10), "ln": (32, 1024), "act1": (32, 16384), "pool1": (32, 4096),
		"act2": (32, 8192), "pool2": (32, 2048), "act3": (32, 4096), "pool3": (32, 1024)},
	"attention": {"Y": (256, 256), "P": (256, 256), "O": (256, 256), "QKV": (256, 768)},
	"spmv": {},
	"stencil2d": {"grid_a": (512, 512), "grid_b": (512, 512)},
	"reduce": {},
}
# ABFT (S10): matrix checked, its size, and the ABFT vector buffer (r = 1^T A B, c = A B 1)
ABFT = {"gemm_smem": ("C", 288), "gemm_tc": ("AB", 256)}


def load(path, elem):
	return np.fromfile(path, dtype=UINT[elem]) if os.path.isfile(path) else None


def msb(x, elem):
	"""Index of the highest differing bit, 0..bits-1."""
	x = x.astype(np.uint64)
	out = np.zeros(len(x), dtype=np.int64)
	for b in range(BITS[elem]):
		out[(x >> np.uint64(b)) & np.uint64(1) == 1] = b
	return out


def geometry(idx, shape):
	nr, nc = shape
	r, c = idx // nc, idx % nc
	bh, bw = r.max() - r.min() + 1, c.max() - c.min() + 1
	if len(idx) == 1:
		pat = "single"
	elif bh == 1:
		pat = "row"
	elif bw == 1:
		pat = "column"
	else:
		pat = "block" if len(idx) / (bh * bw) >= 0.5 else "scattered"
	f = {"pattern_" + p: int(pat == p) for p in ("single", "row", "column", "block", "scattered")}
	f.update({"frac_rows": len(np.unique(r)) / nr, "frac_cols": len(np.unique(c)) / nc, "bbox_fill": len(idx) / (bh * bw),
		"eq_warp32": int(len(idx) == 32 and bh == 1 and bw == 32 and c.min() % 32 == 0),
		"in_tile16": int(r.min() // 16 == r.max() // 16 and c.min() // 16 == c.max() // 16)})
	return f


def value_features(o, g, elem):
	"""Wrong elements of one or more outputs: o, g arrays of the same width."""
	f = {}
	sent = o == SENT[elem]
	wrong = (o != g) & ~sent
	f["n_unwritten"] = int(sent.sum())
	f["n_wrong"] = int(wrong.sum())
	if wrong.any():
		ow, gw = o[wrong], g[wrong]
		xor = ow ^ gw
		mb = msb(xor, elem)
		ham = np.array([bin(int(v)).count("1") for v in xor[:4096]])
		with np.errstate(all="ignore"):
			x, y = ow.view(FLOAT[elem]).astype(np.float64), gw.view(FLOAT[elem]).astype(np.float64)
			fin = np.isfinite(x) & np.isfinite(y)
			rel = np.abs(x - y)[fin] / np.maximum(np.abs(y[fin]), 1e-30)
		f.update({"frac_nonfinite": float((~np.isfinite(x)).mean()), "bit_sign": float((mb == BITS[elem] - 1).mean()),
			"bit_exponent": float(((mb >= MANT[elem]) & (mb < BITS[elem] - 1)).mean()), "bit_mantissa": float((mb < MANT[elem]).mean()),
			"msb_max": float(mb.max() / (BITS[elem] - 1)), "hamming_mean": float(ham.mean() / BITS[elem]),
			"log10_max_rel": math.log10(max(float(rel.max()), REL_FLOOR)) if len(rel) else None,
			"log10_med_rel": math.log10(max(float(np.median(rel)), REL_FLOOR)) if len(rel) else None})
	return f


def counters(name, o, g):
	"""S9: iteration counters of one harness buffer."""
	missing = o == SENT[4]
	wrong = (o != g) & ~missing
	f = {"n_wrong": int(wrong.sum()), "n_missing": int(missing.sum()), "n": len(o)}
	if wrong.any():
		d = o[wrong].astype(np.int64) - g[wrong].astype(np.int64)
		idx = np.flatnonzero(wrong)
		f.update({"max_abs_diff": int(np.abs(d).max()), "frac_more": float((d > 0).mean()), "warps": int(len(np.unique(idx // 32))),
			"full_warp": int(len(idx) % 32 == 0 and len(np.unique(idx // 32)) == len(idx) // 32)})
	return f


def abft(workload, run, golden):
	"""S10: consistency of the checked matrix with the ABFT vectors computed on the GPU."""
	if workload not in ABFT:
		return None
	mat, n = ABFT[workload]
	m = load(run + "/output_%s.bin" % mat, 4)
	rc = load(run + "/output_abft_rc.bin", 8)
	mg = load(golden + "/golden_output_%s.bin" % mat, 4)
	rcg = load(golden + "/golden_output_abft_rc.bin", 8)
	if m is None or rc is None or len(m) != n * n or len(rc) != 2 * n:
		return {"available": 0}

	def residual(mm, v):
		x = mm.view("<f4").astype(np.float64).reshape(n, n)
		y = v.view("<f8")
		with np.errstate(all="ignore"):
			return x.sum(axis=0) - y[:n], x.sum(axis=1) - y[n:]
	rr, rcol = residual(m, rc)
	gr, gc = residual(mg, rcg)
	tol = 10 * max(np.abs(gr).max(), np.abs(gc).max(), 1e-9)
	bad_c = ~(np.abs(rr - gr) <= tol) # NaN counts as inconsistent
	bad_r = ~(np.abs(rcol - gc) <= tol)
	return {"available": 1, "bad_cols": int(bad_c.sum()), "bad_rows": int(bad_r.sum()),
		"vectors_changed": int(not np.array_equal(rc, rcg)), "sentinel_in_vectors": int((rc == SENT[8]).any())}


def compress(run, golden, buffers):
	for b in buffers:
		path = run + "/output_%s.bin" % b["name"]
		if not os.path.isfile(path):
			continue
		o = np.fromfile(path, dtype="<u4")
		g = load(golden + "/golden_output_%s.bin" % b["name"], 4)
		if g is None or len(g) != len(o):
			continue
		idx = np.flatnonzero(o != g)
		if len(idx) == 0:
			os.remove(path)
		elif len(idx) <= len(o) // 2:
			np.stack([idx.astype("<u4"), (o[idx] ^ g[idx]).astype("<u4")], axis=1).tofile(run + "/wrong-%s.bin" % b["name"])
			os.remove(path)


def signature(app_dir, run="."):
	workload = os.path.basename(os.path.normpath(app_dir))
	alloc_path = run + "/alloc.json" if os.path.isfile(run + "/alloc.json") else app_dir + "/golden_alloc.json"
	alloc = json.load(open(alloc_path))
	bufs = alloc["buffers"]
	h = json.load(open(run + "/harness.json")) if os.path.isfile(run + "/harness.json") else None
	out = {"v2": 1, "harness_json": int(h is not None)}
	shapes = SHAPES.get(workload, {})
	# Pass 1 data (S2, S3, S4, S7)
	if h is not None:
		passes = h.get("passes", [])
		p1 = passes[0] if passes else None
		crash = h.get("crash")
		nk = len(crash["kernels"]) if crash else (p1["kernels"] if p1 else 0)
		out["crash_pass"] = crash["pass"] if crash else 0
		out["crash_progress"] = (crash["progress"] / max(nk, 1)) if crash else None
		out["persistence"] = h.get("persistence") if not crash else ("crash_in_pass%d" % crash["pass"] if crash["pass"] > 1 else None)
		out["n_passes"] = len(passes) + (1 if crash and crash["pass"] > len(passes) else 0)
		if p1:
			inp = p1.get("inputs", {})
			out["inputs_changed"] = len(inp)
			out["inputs_words"] = sum(v["words"] for v in inp.values())
			out["inputs_max_bits"] = max([v["max_bits"] for v in inp.values()] or [0])
			out["inputs_bits_per_word"] = (sum(v["bits"] for v in inp.values()) / out["inputs_words"]) if out["inputs_words"] else None
			out["const_changed"] = sum(1 for k in inp if k.startswith("const:"))
			can = p1.get("canaries", [])
			out["canary_words"] = len(can)
			if can:
				out["canary_min_distance"] = min(c["distance"] for c in can)
				out["canary_before"] = sum(c["side"] == "before" for c in can) / len(can)
				out["canary_bits_mean"] = sum(c["bits"] for c in can) / len(can)
				roles = {b["name"]: b["role"] for b in bufs}
				out["canary_on_input"] = int(any(roles.get(c["buffer"]) in ("input", "weight") for c in can))
		if len(passes) > 1:
			out["pass2_correct"] = int(passes[1]["correct"])
			out["pass2_inputs_changed"] = len(passes[1].get("inputs", {}))
	golden = app_dir
	# Outputs, stages (S1, S5), counters (S9), ABFT (S10): pass 1 files
	stages = [b for b in bufs if b["role"] in ("inter", "output")]
	finals = [b for b in bufs if b["final"]]
	stage_wrong = []
	for b in stages:
		o = load(run + "/output_%s.bin" % b["name"], b["elem"])
		g = load(golden + "/golden_output_%s.bin" % b["name"], b["elem"])
		stage_wrong.append(None if o is None or g is None or len(o) != len(g) else int((o != g).sum()))
	if any(w is not None for w in stage_wrong):
		ws = [w or 0 for w in stage_wrong]
		wrong_idx = [i for i, w in enumerate(ws) if w]
		out["stages_wrong_frac"] = len(wrong_idx) / len(ws)
		out["first_wrong_stage"] = (wrong_idx[0] / max(len(ws) - 1, 1)) if wrong_idx else None
		out["stage_growth_log10"] = math.log10(ws[-1] / ws[wrong_idx[0]]) if wrong_idx and ws[-1] else None
		out["stages_unwritten"] = 0
		for b in stages:
			o = load(run + "/output_%s.bin" % b["name"], b["elem"])
			if o is not None:
				out["stages_unwritten"] += int((o == SENT[b["elem"]]).sum())
	# final outputs: widest wrong one for geometry, values pooled per element width
	best = None
	tot = {"n_wrong": 0, "n_unwritten": 0, "n": 0}
	for b in finals:
		o = load(run + "/output_%s.bin" % b["name"], b["elem"])
		g = load(golden + "/golden_output_%s.bin" % b["name"], b["elem"])
		if o is None or g is None or len(o) != len(g):
			continue
		vf = value_features(o, g, b["elem"])
		tot["n_wrong"] += vf["n_wrong"]
		tot["n_unwritten"] += vf["n_unwritten"]
		tot["n"] += len(o)
		if vf["n_wrong"] + vf["n_unwritten"] and (best is None or vf["n_wrong"] + vf["n_unwritten"] > best[1]["n_wrong"] + best[1]["n_unwritten"]):
			best = (b, vf, np.flatnonzero(o != g))
	if tot["n"]:
		out["final_frac_wrong"] = tot["n_wrong"] / tot["n"]
		out["final_frac_unwritten"] = tot["n_unwritten"] / tot["n"]
		out["final_log10_bad"] = math.log10(tot["n_wrong"] + tot["n_unwritten"]) if tot["n_wrong"] + tot["n_unwritten"] else None
	if best:
		b, vf, idx = best
		for k, v in vf.items():
			if k not in ("n_wrong", "n_unwritten"):
				out["final_" + k] = v
		for k, v in geometry(idx, shapes.get(b["name"], (1, len(load(golden + "/golden_output_%s.bin" % b["name"], b["elem"]))))).items():
			out["final_" + k] = v
	cw = cm = cn = 0
	cmax, warps, fullw = 0, 0, 0
	for b in bufs:
		if b["role"] != "harness" or not b["name"].startswith("cnt_"):
			continue
		o, g = load(run + "/output_%s.bin" % b["name"], 4), load(golden + "/golden_output_%s.bin" % b["name"], 4)
		if o is None or g is None or len(o) != len(g):
			continue
		c = counters(b["name"], o, g)
		cw, cm, cn = cw + c["n_wrong"], cm + c["n_missing"], cn + c["n"]
		cmax = max(cmax, c.get("max_abs_diff", 0))
		warps += c.get("warps", 0)
		fullw = max(fullw, c.get("full_warp", 0))
	if cn:
		out.update({"cnt_frac_wrong": cw / cn, "cnt_frac_missing": cm / cn, "cnt_max_abs_diff": cmax, "cnt_warps": warps, "cnt_full_warp": fullw})
	a = abft(workload, run, golden)
	if a:
		for k, v in a.items():
			out["abft_" + k] = v
	compress(run, golden, bufs)
	return out


if __name__ == "__main__":
	print(json.dumps(signature(os.path.abspath(sys.argv[1]))))
