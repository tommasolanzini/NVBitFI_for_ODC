#!/usr/bin/env python3
# Validation of the v2 workloads before the pilot (P0 and P6 of docs/workloads-v2-design.md):
#
#   v2_validate.py golden <out dir> [runs]   runs without any tool: exit 0, stdout and every
#                                            output (final, stages, counters, ABFT) bit-exact
#                                            with the golden, no re-execution; then one run
#                                            with FI_FORCE_PASSES=1: passes 2 and 3 correct
#   v2_validate.py census <pilot root>       sites per class from the profiler (P1): at least
#                                            5 sites per class in at least 2 workloads (up apart)
#
# Writes <out dir>/golden.json or <root>/census-check.json and exits 1 if a check fails.

import filecmp, glob, json, os, shutil, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
V2 = ["gemm_smem", "gemm_tc", "cnn_v2", "attention", "spmv", "stencil2d", "reduce"]
MIN_SITES = 5


def run(app, d, env_extra=None):
	shutil.rmtree(d, True)
	os.makedirs(d)
	app_dir = "%s/test-apps/%s" % (ROOT, app)
	env = {k: v for k, v in os.environ.items() if k != "LD_PRELOAD"}
	env.update(APP_DIR=app_dir, **(env_extra or {}))
	t0 = time.monotonic()
	r = subprocess.run([app_dir + "/" + app], cwd=d, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
	return r, time.monotonic() - t0


def check_run(app, d, r, passes):
	app_dir = "%s/test-apps/%s" % (ROOT, app)
	bad = []
	if r.returncode:
		bad.append("exit %d: %s" % (r.returncode, r.stdout.strip()[-200:]))
	if r.stdout != open(app_dir + "/golden_stdout.txt").read():
		bad.append("stdout differs")
	for g in glob.glob(app_dir + "/golden_output_*.bin"):
		o = d + "/" + os.path.basename(g)[len("golden_"):]
		if not os.path.isfile(o) or not filecmp.cmp(g, o, shallow=False):
			bad.append(os.path.basename(o) + " differs")
	try:
		h = json.load(open(d + "/harness.json"))
		if len(h["passes"]) != passes:
			bad.append("%d passes, expected %d" % (len(h["passes"]), passes))
		for p in h["passes"]:
			if not p["correct"] or any(p["wrong"].values()) or p["inputs"] or p["canaries"]:
				bad.append("pass %d not clean: %s" % (p["pass"], json.dumps({k: p[k] for k in ("correct", "wrong", "inputs", "canaries")})[:300]))
			if p["progress"] != p["kernels"]:
				bad.append("pass %d: progress %d of %d kernels" % (p["pass"], p["progress"], p["kernels"]))
	except (OSError, ValueError, KeyError) as e:
		bad.append("harness.json: %s" % e)
	return bad


def golden(out, n):
	res, ok = {}, True
	for app in V2:
		bad, secs = [], []
		for i in range(n):
			d = "%s/%s/run%d" % (out, app, i)
			r, s = run(app, d)
			secs.append(s)
			bad += ["run %d: %s" % (i, b) for b in check_run(app, d, r, 1)]
		d = "%s/%s/forced" % (out, app)
		r, s = run(app, d, {"FI_FORCE_PASSES": "1"})
		bad += ["forced: %s" % b for b in check_run(app, d, r, 3)]
		res[app] = {"runs": n, "problems": bad, "seconds_mean": sum(secs) / len(secs), "seconds_forced": s}
		ok &= not bad
		print(app, "OK" if not bad else "FAIL", "%.2f s" % res[app]["seconds_mean"], bad[:3], flush=True)
	json.dump(res, open(out + "/golden.json", "w"), indent=1)
	return ok


def census_check(root):
	sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
	import v2_lists
	c = {a: v2_lists.census("%s/profiles/pc-%s.txt" % (root, a)) for a in V2}
	res, ok = {}, True
	for s in v2_lists.STRATA:
		wl = [a for a in V2 if c[a][s] >= MIN_SITES]
		res[s] = {"sites": {a: c[a][s] for a in V2}, "workloads_with_%d" % MIN_SITES: wl}
		passed = len(wl) >= 2 or s == "up"
		ok &= passed
		print("%-9s %s %s" % (s, "OK  " if passed else "FAIL", " ".join("%s:%d" % (a, c[a][s]) for a in V2)))
	json.dump(res, open(root + "/census-check.json", "w"), indent=1)
	return ok


if __name__ == "__main__":
	if sys.argv[1] == "golden":
		os.makedirs(sys.argv[2], exist_ok=True)
		sys.exit(0 if golden(os.path.abspath(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 10) else 1)
	elif sys.argv[1] == "census":
		sys.exit(0 if census_check(os.path.abspath(sys.argv[2])) else 1)
