#!/usr/bin/env python3
# Check of the lightweight coredump under the injectors (decision of 2026-11-27): re-runs
# crashes of the v2 pilot with the core enabled, and verifies that
#   - the run reproduces (same outcome and same injection as in the pilot);
#   - the process ends as without the core (skip_abort: same exit code and CUDA error);
#   - errorpc lies in the application: it resolves to a kernel of the workload, and the
#     instruction at that offset in the original SASS (cuobjdump) is the one in the core.
#     If not (NVBit code, e.g. a trampoline), only the address can be used as a feature.
#
#   v2_coredump_check.py [--root PILOT] [--out DIR] [-n 50] [--mem 10] [--seed 1]
#
# Writes <out>/check.jsonl (one line per run) and <out>/summary.json.

import argparse, glob, json, os, random, re, shutil, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coredump

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CRASH = (4, 5, 20) # timeout, crash outcomes of params.py (only crashes are selected)


def sass(binary):
	"""{mangled function: {offset: instruction without spaces}} from cuobjdump."""
	out = subprocess.run(["cuobjdump", "-sass", binary], stdout=subprocess.PIPE, universal_newlines=True).stdout
	res, cur = {}, None
	for line in out.splitlines():
		m = re.match(r"\s*Function : (\S+)", line)
		if m:
			cur = res.setdefault(m.group(1), {})
			continue
		m = re.match(r"\s*/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;", line)
		if m and cur is not None:
			cur[int(m.group(1), 16)] = norm(m.group(2))
	return res


def norm(s):
	return re.sub(r"\s+", "", s or "")


def app_pc(cd, table):
	"""(errorpc in the application, reason)."""
	if not cd or cd.get("errorpc") is None:
		return False, "no errorpc"
	if not cd.get("function"):
		return False, "errorpc outside every function"
	f = table.get(cd["function"])
	if f is None:
		return False, "function %s not in the workload" % cd["function"]
	ins = f.get(cd["offset"])
	if ins is None:
		return False, "offset 0x%x not an instruction of %s" % (cd["offset"], cd["function"])
	if ins != norm(cd["instr"]):
		return False, "instruction differs: sass %s, core %s" % (ins, norm(cd["instr"]))
	return True, "ok"


def sh(cmd, env, log):
	with open(log, "a") as f:
		return subprocess.call(cmd, shell=True, env=env, stdout=f, stderr=subprocess.STDOUT)


def pick(root, n, nmem, seed):
	"""Pilot crashes, spread over (workload, stratum): round robin over the cells."""
	rng = random.Random(seed)
	reg, mem = {}, []
	for f in glob.glob(root + "/dummy0/v2reg-*/logs/*/results-*.jsonl"):
		cell = f.split("/dummy0/")[1].split("/")[0]
		for line in open(f):
			r = json.loads(line)
			if r["outcome"] in (5, 20):
				reg.setdefault(cell, []).append((cell, r))
	for f in glob.glob(root + "/dummy0/v2mem-*/results-mode*.jsonl"):
		cell = f.split("/dummy0/")[1].split("/")[0]
		for line in open(f):
			r = json.loads(line)
			if r["outcome"] in (5, 20):
				mem.append((cell, r))
	for v in reg.values():
		rng.shuffle(v)
	cells = sorted(reg)
	rng.shuffle(cells)
	out = []
	while len(out) < n - min(nmem, len(mem)) and any(reg.values()):
		for c in cells:
			if reg[c] and len(out) < n - min(nmem, len(mem)):
				out.append(("reg",) + reg[c].pop())
	rng.shuffle(mem)
	return out + [("mem",) + x for x in mem[:nmem]]


def rerun_reg(root, out, cell, r, env):
	app = r["app"]
	src = "%s/dummy0/%s" % (root, cell)
	home = "%s/%s-%d" % (out, cell, r["icount"])
	shutil.rmtree(home, True)
	os.makedirs(home + "/logs/" + app)
	for d in ("injector", "profiler", "test-apps", "common"):
		os.symlink(ROOT + "/" + d, home + "/" + d)
	# the current scripts (with the coredump), and the cell section of the pilot params.py
	shutil.copytree(ROOT + "/scripts", home + "/scripts", ignore=shutil.ignore_patterns("__pycache__"))
	cell_params = open(src + "/scripts/params.py").read().split("# ---- this cell", 1)[1]
	with open(home + "/scripts/params.py", "a") as f:
		f.write("\n# ---- this cell" + cell_params)
	shutil.copy("%s/logs/%s/nvbitfi-igprofile.txt" % (src, app), home + "/logs/" + app)
	e = dict(env, NVBITFI_HOME=home, NVBITFI_SITE=json.dumps(r["site"]))
	args = [r["inj_mode"], r["igid"], r["bfm"], app, r["kernel"], r["kcount"], r["inst_id"], r["op_seed"], r["bit_seed"], r["icount"]]
	t0 = time.time()
	sh("cd %s/scripts && python3 run_one_injection.py %s" % (home, " ".join("'%s'" % a for a in args)), e, home + "/check.log")
	sec = time.time() - t0
	res = glob.glob(home + "/logs/%s/results-*.jsonl" % app)
	new = json.loads(open(res[0]).readline()) if res else None
	# before/after are not compared: address registers hold virtual addresses, which change
	# from one process to the next; same pc, mask and thread is the same injection
	same = new is not None and all(new.get(k) == r.get(k) for k in ("outcome", "opcode", "pc", "mask", "tid", "kcount", "cta"))
	return new, same, sec


def rerun_mem(root, out, cell, r, env):
	app = r["app"]
	src = "%s/dummy0/%s" % (root, cell)
	base = "%s/%s-%d" % (out, cell, r["icount"])
	shutil.rmtree(base, True)
	os.makedirs(base)
	for f in ("mem-profile.json", "kernel-timing.json", "exposure.json", "exposure-shared.json"):
		if os.path.isfile(src + "/" + f):
			shutil.copy(src + "/" + f, base)
	mode = cell[-1]
	t = next(json.loads(l) for l in open("%s/injection-list-mode%s.jsonl" % (src, mode)) if json.loads(l)["icount"] == r["icount"])
	json.dump(t, open(base + "/target.json", "w"))
	t0 = time.time()
	sh("cd %s/scripts && python3 run_mem_campaign.py one %s %s %s/target.json" % (ROOT, app, base, base), env, base + "/check.log")
	sec = time.time() - t0
	p = base + "/results-manual.jsonl"
	new = json.loads(open(p).readline()) if os.path.isfile(p) else None
	same = new is not None and all(new.get(k) == r.get(k) for k in ("outcome", "buffer", "offset", "bit"))
	return new, same, sec


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--root", default=ROOT + "/logs/pilot-v2-2026-11-25")
	ap.add_argument("--out", default=ROOT + "/logs/coredump-check-2026-11-27")
	ap.add_argument("-n", type=int, default=50)
	ap.add_argument("--mem", type=int, default=10)
	ap.add_argument("--seed", type=int, default=1)
	a = ap.parse_args()
	os.makedirs(a.out, exist_ok=True)
	env = dict(os.environ, NVBITFI_COREDUMP="1")
	for tool in ("injector", "mem_injector"):
		if sh("make -C %s/%s ARCH=sm_120 DUMMY=0" % (ROOT, tool), env, a.out + "/build.log"):
			sys.exit("build of %s failed" % tool)
	tables = {}
	done = set()
	if os.path.isfile(a.out + "/check.jsonl"):
		done = {(json.loads(l)["cell"], json.loads(l)["icount"]) for l in open(a.out + "/check.jsonl")}
	for kind, cell, r in pick(a.root, a.n, a.mem, a.seed):
		if (cell, r["icount"]) in done:
			continue
		app = r["app"]
		if app not in tables:
			tables[app] = sass("%s/test-apps/%s/%s" % (ROOT, app, app))
		new, same, sec = (rerun_reg if kind == "reg" else rerun_mem)(a.root, a.out, cell, r, env)
		cd = (new or {}).get("coredump")
		ok, why = app_pc(cd, tables[app])
		row = {"kind": kind, "cell": cell, "icount": r["icount"], "app": app, "reproduced": same, "same_values": new is not None and new.get("before") == r.get("before"),
			"outcome_pilot": r["outcome"], "outcome": (new or {}).get("outcome"),
			"exit_pilot": r.get("exit_code"), "exit": (new or {}).get("exit_code"),
			"cuda_error_pilot": r.get("cuda_error"), "cuda_error": (new or {}).get("cuda_error"),
			"inj_pc": r.get("pc"), "inj_opcode": r.get("opcode"), "seconds": round(sec, 2),
			"seconds_pilot": r.get("runtime_s"), "coredump": cd, "app_pc": ok, "why": why}
		with open(a.out + "/check.jsonl", "a") as f:
			f.write(json.dumps(row) + "\n")
		print("%s %s icount %s: reproduced %s, core %s, app pc %s (%s), %s, address_ok %s" % (kind, cell, r["icount"], same,
			cd is not None, ok, why, (cd or {}).get("exception"), (cd or {}).get("address_ok")), flush=True)
	rows = [json.loads(l) for l in open(a.out + "/check.jsonl")]
	s = {"runs": len(rows), "reproduced": sum(x["reproduced"] for x in rows),
		"same_exit_and_error": sum(x["exit"] == x["exit_pilot"] and x["cuda_error"] == x["cuda_error_pilot"] for x in rows),
		"with_core": sum(x["coredump"] is not None for x in rows), "app_pc": sum(x["app_pc"] for x in rows),
		"address_ok": sum(bool((x["coredump"] or {}).get("address_ok")) for x in rows),
		"why": {}, "exceptions": {}, "mean_seconds": sum(x["seconds"] for x in rows) / max(1, len(rows)),
		"mean_seconds_pilot": sum(x["seconds_pilot"] or 0 for x in rows) / max(1, len(rows))}
	for x in rows:
		s["why"][x["why"].split(":")[0]] = s["why"].get(x["why"].split(":")[0], 0) + 1
		e = (x["coredump"] or {}).get("exception")
		s["exceptions"][str(e)] = s["exceptions"].get(str(e), 0) + 1
	json.dump(s, open(a.out + "/summary.json", "w"), indent=1)
	print(json.dumps(s, indent=1))


if __name__ == "__main__":
	main()
