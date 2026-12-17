#!/usr/bin/env python3
# Full campaign of the v2 workloads (decisions of 2026-11-27 and 2026-11-29): the pilot cells
# (run_v2_pilot.py) with a number of runs per cell that brings each class to about 150
# calibration rows per (workload, outcome) cell, i.e. ~300 visible rows. The pilot runs count
# (--reuse-pilot): same workload binaries and injector sources as the pilot (checked on
# 2026-11-29), so the campaign only adds new runs with new seeds.
# No coredump: under NVBit the driver disables it (P7, ml/blackwell/reports/pilot-v2-2026-11-27.md), and
# its stderr message would change the outcome classification, so the coredump variables are
# removed from the environment of every run.
#
# The campaign runs in sessions of a few hours:
#
#   run_v2_full.py plan [--cap N] [--target R] [--reuse-pilot]   writes <root>/plan.json, once
#   run_v2_full.py session [--hours 3] [--dry-run] [--smoke N]   one session
#   run_v2_full.py status                                         progress, no GPU
#
# plan: runs per cell from the visible SDC and crash rates of the pilot,
#   n_sdc = min(cap, max(runs for R SDC rows, 100)),
#   n     = min(cap, max(runs for R SDC rows, runs for R crash rows if <= cap, 100));
#   memory classes have two cells (modes a+b for mem_global, u+s for mem_shared), so R/2 each.
#   With --reuse-pilot the campaign runs n - pilot runs (n_sdc - pilot runs in the SDC phases).
#   The plan is frozen: a session refuses to start if plan.json changed after the first one.
#
# Order of the work (phases), each cell list drawn once for its whole n (i.i.d. draws, so the
# first n_sdc entries are a sample too, run in the SDC phases, the rest in the crash phase):
#   1 sdc          cells whose SDC target is reachable within the cap, up to n_sdc
#   2 sdc_capped   cells whose SDC target is beyond the cap, up to n_sdc = cap
#   3 crash        cells whose crash target needs more runs than n_sdc, up to n
# After phase 1 every cell whose SDC target is reachable is at its target: interim SDC analysis,
# scripts/v2_interim_sdc.sh (no GPU). Phase 2 takes the capped cells to the cap; phase 3 is
# small, since the crash targets within the cap are mostly met by n_sdc already.
# Decision of 2026-11-30: phase 2 is skipped (the bottleneck is the coverage of the high-liveness
# sites, scripts/run_v2_topup.py, not more runs in the capped cells). Sessions run only the
# phases of --phases (default: sdc); when phase 1 is done the session ends and runs
# scripts/v2_interim_sdc.sh once (marker <root>/interim-sdc.done; --no-interim skips it).
# "runs planned / left" and "hours left" count the active phases only.
#
# A session:
#   - nvidia-smi works, the usual preflight (dmesg, mains power, lid, disk, no other GPU process);
#   - the hashes of config/baseline.json (written by the first session): workload binaries and
#     sources, injector sources, the frozen tool builds, the run scripts, driver, CUDA, plan.
#     Any difference: the session stops. The tools are built once, in the first session, with
#     DUMMY=0 and DUMMY=2, and kept in <root>/bin; later sessions install those copies
#     (nvcc builds are not bit-identical, so rebuilding would change the hashes);
#   - the work in batches: the next tasks that fit in the time left; DUMMY=2 gate (20 runs per
#     cell, <root>/gates/sNN) of the cells of the batch, then the runs with DUMMY=0 until the
#     deadline (start + hours). The runs in progress at the deadline finish and are recorded;
#     the next session resumes from the JSONL files;
#   - at the end: runs done in the session, runs left, hours left, SDC cells at their target;
#     then scripts/v2_backup.sh (the root with the frozen builds of bin/, to ~/thesis/backups).
#
# Exit code: 0 session over (deadline or campaign done), 2 stopped by a check or a gate
# (reason in <root>/STOPPED.txt).

import argparse, glob, json, math, os, shutil, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("NVBITFI_HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) # params.py needs it
import run_final_block as fb
import run_v2_pilot as pv

ROOT = fb.ROOT
PILOT = ROOT + "/logs/pilot-v2-2026-11-25"
DEFAULT_ROOT = ROOT + "/logs/full-v2-2026-11-27"
GATE = 20
MIN_BATCH_S = 600 # no gate is started with less than this time left
PHASES = ["sdc", "sdc_capped", "crash"]
ACTIVE = ["sdc"] # --phases
TOOLS = ["injector", "mem_injector"]
DRIVER_SCRIPTS = ("run_v2_full.py", "v2_coredump_check.py", "run_v2_topup.py") # not run by the runs: may change between sessions
COREDUMP_VARS = ("NVBITFI_COREDUMP", "CUDA_ENABLE_COREDUMP_ON_EXCEPTION", "CUDA_ENABLE_LIGHTWEIGHT_COREDUMP",
	"CUDA_COREDUMP_FILE", "CUDA_COREDUMP_GENERATION_FLAGS", "CUDA_ENABLE_USER_TRIGGERED_COREDUMP")
WORKLOAD_FILES = ("*.cu", "*.h", "Makefile", "run.sh", "sdc_check.sh", "signature.py", "golden_*", "finals.txt")
SOURCE_FILES = ("*.cu", "*.h", "*.c", "*.cpp", "Makefile", "*.mk", "*.py", "*.sh")


class Cell(pv.Cell):
	"""A pilot cell of the full campaign: n = size of its list (all the new runs of the cell),
	limit = how many of them this phase runs."""
	def __init__(self, tool, app, n, stratum=None, mode=None, sec=1.2, limit=None):
		super().__init__(tool, app, n, stratum=stratum, mode=mode)
		self.sec = sec
		self.limit = n if limit is None else limit

	@property
	def name(self):
		return super().name.replace("v2reg-", "v2full-reg-").replace("v2mem-", "v2full-mem-")

	def seconds(self):
		return self.limit * self.sec

	def scaled(self, n):
		return Cell(self.tool, self.app, n, self.stratum, self.mode, self.sec)


def cell_of(pilot_name, x, limit):
	f = pilot_name.split("-")
	if f[0] == "v2reg":
		return Cell("reg", "-".join(f[1:-1]), x["new_runs"], stratum=f[-1], sec=x["seconds_per_run"], limit=limit)
	return Cell("mem", "-".join(f[1:-1]), x["new_runs"], mode=f[-1][-1], sec=x["seconds_per_run"], limit=limit)


# ---------------------------------------------------------------- plan

def pilot_records(pilot, cell):
	fs = glob.glob("%s/dummy0/%s/logs/*/results-*.jsonl" % (pilot, cell)) + glob.glob("%s/dummy0/%s/results-mode*.jsonl" % (pilot, cell))
	return [json.loads(l) for f in fs for l in open(f)]


def fb_sdc():
	import params as p
	return {p.OUT_DIFF, p.DMESG_OUT_DIFF, p.STDOUT_ONLY_DIFF, p.DMESG_STDOUT_ONLY_DIFF, p.STDERR_ONLY_DIFF,
		p.DMESG_STDERR_ONLY_DIFF, p.APP_SPECIFIC_CHECK_FAIL, p.DMESG_APP_SPECIFIC_CHECK_FAIL}


def visible(records):
	sdc = fb_sdc()
	return sum(r.get("outcome") in sdc for r in records), sum(r.get("outcome") in (4, 5, 20) for r in records)


def pilot_rates(pilot):
	"""{pilot cell: (runs, visible sdc, visible crash/timeout, seconds per run)}."""
	st = [json.loads(l) for l in open(pilot + "/status.jsonl") if '"stage": "dummy0"' in l]
	out = {}
	for e in st:
		sdc, crash = visible(pilot_records(pilot, e["cell"]))
		out[e["cell"]] = (e["runs"], sdc, crash, e["seconds"] / e["runs"])
	return out


def make_plan(a):
	if os.path.isfile(a.root + "/plan.json") and os.path.isfile(a.root + "/config/baseline.json"):
		sys.exit("the campaign has started (config/baseline.json): the plan is frozen")
	plan = {"cap": a.cap, "target_visible_rows": a.target, "reuse_pilot": a.reuse_pilot, "cells": {}}
	for cell, (runs, sdc, crash, sec) in sorted(pilot_rates(a.pilot).items()):
		t = a.target / 2 if cell.startswith("v2mem-") else a.target
		ns = math.ceil(t / (sdc / runs)) if sdc else 0
		nc = math.ceil(t / (crash / runs)) if crash else 0
		n = min(a.cap, max(ns, nc if nc <= a.cap else 0, 100))
		n_sdc = min(n, max(ns, 100))
		minus = runs if a.reuse_pilot else 0
		plan["cells"][cell] = {"n": n, "n_sdc": n_sdc, "new_runs": max(0, n - minus), "new_sdc": max(0, n_sdc - minus),
			"pilot_runs": runs, "pilot_sdc": sdc, "pilot_crash": crash, "target_rows": t,
			"seconds_per_run": round(sec, 3),
			"sdc_reachable": bool(sdc) and ns <= a.cap, "sdc_reached": bool(sdc) and n >= ns, "crash_reached": bool(crash) and n >= nc}
	c = plan["cells"].values()
	plan["runs"] = sum(x["new_runs"] for x in c)
	plan["hours"] = sum(x["new_runs"] * x["seconds_per_run"] for x in c) / 3600
	plan["hours_gate_once"] = sum(GATE * x["seconds_per_run"] for x in c if x["new_runs"]) / 3600
	plan["sdc_reached"] = "%d/%d" % (sum(x["sdc_reached"] for x in c), len(plan["cells"]))
	plan["crash_reached"] = "%d/%d" % (sum(x["crash_reached"] for x in c), len(plan["cells"]))
	os.makedirs(a.root, exist_ok=True)
	json.dump(plan, open(a.root + "/plan.json", "w"), indent=1)
	print(json.dumps({k: v for k, v in plan.items() if k != "cells"}, indent=1))


# ---------------------------------------------------------------- tasks and progress

def tasks(plan):
	"""[(phase, Cell, limit)] in the order of the work."""
	reg_first = lambda kv: (not kv[0].startswith("v2reg-"), kv[0])
	cells = sorted(plan["cells"].items(), key=reg_first)
	out = []
	for cell, x in cells:
		if x["sdc_reachable"] and x["new_sdc"]:
			out.append(("sdc", cell_of(cell, x, x["new_sdc"]), x["new_sdc"]))
	for cell, x in cells:
		if not x["sdc_reachable"] and x["new_sdc"]:
			out.append(("sdc_capped", cell_of(cell, x, x["new_sdc"]), x["new_sdc"]))
	for cell, x in cells:
		if x["new_runs"] > x["new_sdc"]:
			out.append(("crash", cell_of(cell, x, x["new_runs"]), x["new_runs"]))
	return [t for t in out if t[0] in ACTIVE]


def cell_records(root, c):
	if c.tool == "reg":
		fs = glob.glob("%s/dummy0/%s/logs/%s/results-*.jsonl" % (root, c.name, c.app))
	else:
		fs = ["%s/dummy0/%s/results-mode%s.jsonl" % (root, c.name, c.mode)]
	return [json.loads(l) for f in fs if os.path.isfile(f) for l in open(f) if l.strip()]


def done_of(root, c, limit):
	return sum(r["icount"] <= limit for r in cell_records(root, c))


def measured_factor(root, plan):
	"""Measured / planned seconds over the cells of this campaign (status.jsonl), 1 if none."""
	p = root + "/status.jsonl"
	sec = {}
	for cell, x in plan["cells"].items():
		sec[cell_of(cell, x, 0).name] = x["seconds_per_run"]
	real = want = 0.0
	if os.path.isfile(p):
		for l in open(p):
			e = json.loads(l)
			if e.get("stage") == "dummy0" and e.get("cell") in sec and e.get("new_runs"):
				real += e["seconds"]
				want += e["new_runs"] * sec[e["cell"]]
	return real / want if want > 60 else 1.0


def status(root, plan, quiet=False):
	f = measured_factor(root, plan)
	ts = tasks(plan)
	rows, left_s, left_runs, done_runs, planned_runs = [], 0.0, 0, 0, 0
	for phase, c, limit in ts:
		d = done_of(root, c, limit)
		prev = 0 if phase != "crash" else plan["cells"][pilot_name(c)]["new_sdc"]
		todo = max(0, limit - max(d, prev))
		planned_runs += limit - prev
		rows.append((phase, c.name, min(d, limit), limit))
		left_runs += todo
		left_s += todo * c.sec * f
	for cell, x in plan["cells"].items():
		done_runs += done_of(root, cell_of(cell, x, x["new_runs"]), x["new_runs"])
	# SDC cells at their target: planned runs done; visible SDC rows (pilot + full) >= target
	planned = {"sdc": [0, 0], "sdc_capped": [0, 0]}
	for phase, c, limit in ts:
		if phase in planned:
			planned[phase][1] += 1
			planned[phase][0] += done_of(root, c, limit) >= limit
	with_sdc = [cell for cell, x in plan["cells"].items() if x["pilot_sdc"]]
	rows_ok = 0
	for cell in with_sdc:
		x = plan["cells"][cell]
		sdc, _ = visible(pilot_records(PILOT, cell) + cell_records(root, cell_of(cell, x, x["new_runs"])))
		rows_ok += sdc >= x["target_rows"]
	gate_s = gate_seconds(root)
	s = {"phases": ",".join(ACTIVE), "runs_done": done_runs, "runs_planned": planned_runs, "runs_planned_all_phases": plan["runs"], "runs_left": left_runs,
		"hours_left": round(left_s / 3600, 2), "speed_factor": round(f, 3),
		"gate_minutes_per_session": round(gate_s / 60, 1) if gate_s is not None else None,
		"sdc_cells_planned_runs_done": "%d/%d reachable, %d/%d capped" % (planned["sdc"][0], planned["sdc"][1], planned["sdc_capped"][0], planned["sdc_capped"][1]),
		"sdc_cells_with_target_rows": "%d/%d" % (rows_ok, len(with_sdc)),
		"sdc_targets_done": planned["sdc"][0] == planned["sdc"][1],
		"sdc_phases_done": planned["sdc"][0] == planned["sdc"][1] and planned["sdc_capped"][0] == planned["sdc_capped"][1],
		"next": next(("%s %s %d/%d" % r for r in rows if r[2] < r[3]), "nothing: campaign done")}
	if not quiet:
		print(json.dumps(s, indent=1))
	return s, rows


def pilot_name(c):
	return c.name.replace("v2full-reg-", "v2reg-").replace("v2full-mem-", "v2mem-")


def gate_seconds(root):
	p = root + "/sessions.jsonl"
	if not os.path.isfile(p):
		return None
	g = [json.loads(l).get("gate_seconds", 0) for l in open(p)]
	return sum(g) / len(g) if g else None


# ---------------------------------------------------------------- baseline

def files_to_hash():
	out = []
	for app in pv.V2:
		d = "%s/test-apps/%s" % (ROOT, app)
		out.append("%s/%s" % (d, app))
		for pat in WORKLOAD_FILES:
			out += glob.glob("%s/%s" % (d, pat))
	for pat in SOURCE_FILES:
		out += glob.glob(ROOT + "/test-apps/v2common/" + pat)
		for d in TOOLS + ["common"]:
			out += glob.glob("%s/%s/%s" % (ROOT, d, pat))
	out += [f for f in glob.glob(ROOT + "/scripts/*.py") if os.path.basename(f) not in DRIVER_SCRIPTS]
	return sorted(set(out))


def versions():
	def run(cmd):
		try:
			return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True).stdout.strip()
		except OSError:
			return None
	return {"driver": run(["nvidia-smi", "--query-gpu=driver_version,name", "--format=csv,noheader"]),
		"nvcc": (run(["nvcc", "--version"]) or "").splitlines()[-1:], "cuda-gdb": (run(["cuda-gdb", "--version"]) or "").splitlines()[:1]}


def snapshot(root):
	h = {os.path.relpath(f, ROOT): fb.sha256_file(f) for f in files_to_hash()}
	for f in sorted(glob.glob(root + "/bin/*.so")):
		h[os.path.relpath(f, ROOT)] = fb.sha256_file(f)
	h[os.path.relpath(root + "/plan.json", ROOT)] = fb.sha256_file(root + "/plan.json")
	return {"files": h, "versions": versions(), "kernel": os.uname().release}


def compare(base, now):
	bad = []
	for f in sorted(set(base["files"]) | set(now["files"])):
		if base["files"].get(f) != now["files"].get(f):
			bad.append("%s: %s -> %s" % (f, (base["files"].get(f) or "missing")[:12], (now["files"].get(f) or "missing")[:12]))
	for k in base["versions"]:
		if base["versions"][k] != now["versions"].get(k):
			bad.append("%s: %s -> %s" % (k, base["versions"][k], now["versions"].get(k)))
	return bad


# ---------------------------------------------------------------- driver

class Driver(pv.Driver):
	def __init__(self, a, session):
		super().__init__(a)
		for k in COREDUMP_VARS:
			self.env.pop(k, None)
		self.session = session
		self.limit = None
		self.frozen = os.path.isfile(self.root + "/config/baseline.json")

	def binary(self, tool, dummy):
		return "%s/bin/%s-dummy%d.so" % (self.root, tool, dummy)

	def build(self, tool, dummy):
		"""The frozen build of the first session, copied in place; built only by the first session."""
		if tool in self.dummy_built and self.dummy_built[tool] == dummy:
			return
		if tool not in TOOLS:
			raise fb.Stop("%s is not built by the full campaign (profiles are the pilot ones)" % tool)
		frozen = self.binary(tool, dummy)
		if not os.path.isfile(frozen):
			if self.frozen:
				raise fb.Stop("%s missing: the tools are built only by the first session" % frozen)
			super().build(tool, dummy)
			os.makedirs(os.path.dirname(frozen), exist_ok=True)
			shutil.copy2("%s/%s/%s.so" % (ROOT, tool, tool), frozen)
		dest = "%s/%s/%s.so" % (ROOT, tool, tool)
		tmp = dest + ".tmp"
		shutil.copy2(frozen, tmp)
		os.replace(tmp, dest)
		if fb.sha256_file(dest) != fb.sha256_file(frozen):
			raise fb.Stop("copy of %s differs from the frozen build" % dest)
		self.dummy_built[tool] = dummy
		self.record_hash(dest, kind="tool", dummy=dummy, session=self.session)

	def make_home(self, home, app, igid, bfm, n):
		super().make_home(home, app, igid, bfm, n)
		if self.limit is not None: # the list has n entries, this phase runs the first limit
			with open(home + "/scripts/params.py", "a") as f:
				f.write("THRESHOLD_JOBS = %d\n" % self.limit)

	def run_reg(self, c, stage, base):
		self.limit = c.limit
		try:
			return super().run_reg(c, stage, base)
		finally:
			self.limit = None

	def run_mem(self, c, stage, base):
		self.build("mem_injector", self.tool_dummy(stage))
		profile = "%s/profiles/mem-%s" % (self.root, c.app)
		cell = "%s/%s" % (base, c.name)
		os.makedirs(cell, exist_ok=True)
		for f in ("mem-profile.json", "kernel-timing.json", "exposure.json", "exposure-shared.json"):
			if os.path.isfile(profile + "/" + f):
				shutil.copy(profile + "/" + f, cell)
		out = cell + "/driver.log"
		cmd = "cd %s/scripts && " % ROOT
		if not os.path.isfile("%s/injection-list-mode%s.jsonl" % (cell, c.mode)):
			cmd += "python3 run_mem_campaign.py list %s %s --mode %s -n %d --seed %d && " % (c.app, cell, c.mode, c.n, c.seed(stage))
		cmd += "python3 run_mem_campaign.py run %s %s --mode %s --limit %d" % (c.app, cell, c.mode, c.limit)
		rc = self.sh(cmd, self.env, out)
		if rc == fb.STOP_AT_EXIT:
			self.check_deadline("during " + c.name)
		if rc:
			raise fb.Stop("%s failed, see %s" % (c.name, out))
		path = "%s/results-mode%s.jsonl" % (cell, c.mode)
		return fb.load_jsonl(path) if os.path.isfile(path) else []

	def run_cell(self, c, stage):
		"""As run_final_block, with the gates of each session in their own folder."""
		self.check_deadline("before " + c.name)
		self.preflight()
		base = "%s/%s" % (self.root, stage) if stage == "dummy0" else "%s/gates/%s/%s" % (self.root, self.session, stage)
		os.makedirs(base, exist_ok=True)
		before = len(cell_records(self.root, c)) if stage == "dummy0" else 0
		start = time.monotonic()
		tmp_before = fb.cf.nvbit_tmp_entries()
		try:
			records = (self.run_reg if c.tool == "reg" else self.run_mem)(c, stage, base)
		finally:
			for e in fb.cf.nvbit_tmp_entries() - tmp_before:
				fb.cf.remove_tmp_entry(e)
		seconds = time.monotonic() - start
		suspended = sum(r.get("suspended_s", 0) > fb.SUSPENDED_S for r in records)
		self.log(stage=stage, session=self.session, cell=c.name, runs=len(records), of=c.limit, new_runs=len(records) - before,
			seconds=round(seconds, 1), suspended=suspended, gpu=self.gpu_state())
		if suspended:
			raise fb.Stop("%s: %d runs with the machine suspended" % (c.name, suspended))
		return records

	def gate(self, cells):
		for c in cells:
			g = c.scaled(min(GATE, self.a.smoke or GATE))
			self.check_gate(g, self.run_cell(g, "dummy1"))


def batch(root, plan, deadline, factor, smoke):
	"""The next tasks that fit in the time left (at least one)."""
	left = deadline - time.time()
	out, s = [], 0.0
	for phase, c, limit in tasks(plan):
		if smoke:
			limit = min(limit, smoke) # the crash tasks are then already done: the chain of the SDC phases only
			c = Cell(c.tool, c.app, c.n, c.stratum, c.mode, c.sec, limit)
		d = done_of(root, c, limit)
		if d >= limit:
			continue
		sec = c.sec * factor
		out.append((phase, c, limit))
		s += (limit - d) * sec + GATE * sec
		if s >= left:
			break
	return out


def session(a):
	plan = json.load(open(a.root + "/plan.json"))
	start = time.time()
	deadline = start + a.hours * 3600
	a.stop_at = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(deadline))
	n = len(glob.glob(a.root + "/gates/s*")) + 1
	name = "s%02d" % n
	if a.dry_run:
		s, rows = status(a.root, plan, quiet=True)
		for r in rows:
			print("  %-12s %-44s %5d/%d" % r)
		print("session %s until %s (dry run): first batch %s" % (name, a.stop_at,
			[(p, c.name) for p, c, _ in batch(a.root, plan, deadline, measured_factor(a.root, plan), a.smoke)]))
		print(json.dumps(s, indent=1))
		return 0
	os.makedirs(a.root + "/gates/" + name, exist_ok=True)
	os.makedirs(a.root + "/config", exist_ok=True)
	for d in ("profiles", "liveness"): # the pilot profiles: same census, same per-PC counts
		if not os.path.isdir("%s/%s" % (a.root, d)):
			shutil.copytree("%s/%s" % (PILOT, d), "%s/%s" % (a.root, d), symlinks=True)
	drv = Driver(a, name)
	before, _ = status(a.root, plan, quiet=True)
	stopped = a.root + "/STOPPED.txt"
	if os.path.exists(stopped):
		os.rename(stopped, "%s.%s" % (stopped, time.strftime("%Y%m%d-%H%M%S")))
	rc, reason, gate_s = 0, "deadline", 0.0
	try:
		gpu = subprocess.run(["nvidia-smi", "-L"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
		if gpu.returncode or "GPU" not in gpu.stdout:
			raise fb.Stop("nvidia-smi does not see the GPU (module not loaded? sudo modprobe nvidia): " + gpu.stdout.strip()[:200])
		drv.preflight(first=True)
		drv.save_config()
		base_path = a.root + "/config/baseline.json"
		if not drv.frozen: # first session: build and freeze the tools, then the baseline
			for t in TOOLS:
				for d in (2, 0):
					drv.build(t, d)
			json.dump(dict(snapshot(a.root), session=name, time=time.strftime("%Y-%m-%dT%H:%M:%S")), open(base_path, "w"), indent=1)
			drv.frozen = True
			drv.log(event="baseline written", session=name)
		bad = compare(json.load(open(base_path)), snapshot(a.root))
		if bad:
			raise fb.Stop("hashes differ from the first session (%d): %s" % (len(bad), "; ".join(bad[:8])))
		if json.load(open(base_path))["kernel"] != os.uname().release:
			drv.log(event="warning", session=name, reason="kernel %s, first session %s" % (os.uname().release, json.load(open(base_path))["kernel"]))
		drv.log(event="session start", session=name, until=a.stop_at)
		gated = set()
		while True:
			if deadline - time.time() < MIN_BATCH_S:
				reason = "deadline (less than %d min left, no new batch)" % (MIN_BATCH_S // 60)
				break
			b = batch(a.root, plan, deadline, measured_factor(a.root, plan), a.smoke)
			if not b:
				reason = "campaign done" if ACTIVE == PHASES else "phases %s done" % ",".join(ACTIVE)
				break
			cells = [c for _, c, _ in b if c.name not in gated]
			t0 = time.monotonic()
			drv.log(event="gate", session=name, cells=[c.name for c in cells])
			drv.gate(cells)
			gate_s += time.monotonic() - t0
			gated |= {c.name for c in cells}
			for phase, c, limit in b:
				records = drv.run_cell(c, "dummy0")
				if sum(r["icount"] <= limit for r in records) < limit:
					raise fb.Stop("%s has %d runs of %d" % (c.name, len(records), limit))
	except fb.Stop as e:
		if str(e).startswith("deadline"):
			reason = "deadline"
		else:
			rc, reason = 2, str(e)
	except (OSError, ValueError, KeyError, IndexError) as e: # also a bug of this script: never a silent end
		rc, reason = 2, "%s: %s" % (type(e).__name__, e)
	finally:
		for tool, dummy in list(drv.dummy_built.items()): # never leave a DUMMY tool behind
			if dummy:
				try:
					drv.build(tool, 0)
				except fb.Stop as e:
					rc, reason = 2, reason + "; " + str(e)
	if rc:
		with open(stopped, "w") as f:
			f.write(reason + "\n")
	after, _ = status(a.root, plan, quiet=True)
	summary = {"session": name, "start": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(start)), "end": time.strftime("%Y-%m-%dT%H:%M:%S"),
		"hours": round((time.time() - start) / 3600, 2), "end_reason": reason, "runs_this_session": after["runs_done"] - before["runs_done"],
		"gate_seconds": round(gate_s, 1)}
	summary.update(after)
	with open(a.root + "/sessions.jsonl", "a") as f:
		f.write(json.dumps(summary) + "\n")
	summary["gate_minutes_per_session"] = after["gate_minutes_per_session"] = round(gate_seconds(a.root) / 60, 1)
	drv.log(event="session end", **{k: v for k, v in summary.items() if k != "session"}, session=name)
	print("\n==== session %s: %s" % (name, reason))
	print("runs this session:   %d (gate %.1f min)" % (summary["runs_this_session"], gate_s / 60))
	print("runs done / planned: %d / %d (left %d)" % (after["runs_done"], after["runs_planned"], after["runs_left"]))
	print("hours left:          %.1f (speed factor %.2f, sessions of %g h: about %d)" % (after["hours_left"], after["speed_factor"], a.hours,
		math.ceil(after["hours_left"] / max(0.1, a.hours - gate_s / 3600)) if after["hours_left"] else 0))
	print("SDC cells at target: planned runs %s; visible SDC rows >= target %s" % (after["sdc_cells_planned_runs_done"], after["sdc_cells_with_target_rows"]))
	if after["sdc_targets_done"]:
		print("all reachable SDC targets done: the interim SDC analysis can run (scripts/v2_interim_sdc.sh)")
	print("next:                %s" % after["next"])
	# backup of the campaign root, with the frozen builds of bin/ (logs/ is not in git)
	bk = subprocess.run(["bash", ROOT + "/scripts/v2_backup.sh", a.root], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
	print("backup:              %s" % (bk.stdout.strip().splitlines() or ["?"])[-1])
	if bk.returncode:
		print("BACKUP FAILED:\n" + bk.stdout)
		drv.log(event="backup failed", session=name, output=bk.stdout[-500:])
		rc = rc or 2
	# interim SDC analysis (CPU only), once, when phase 1 is done
	marker = a.root + "/interim-sdc.done"
	if after["sdc_targets_done"] and not rc and not a.smoke and not a.no_interim and not os.path.exists(marker):
		print("interim SDC analysis: scripts/v2_interim_sdc.sh (CPU, about an hour)", flush=True)
		drv.log(event="interim start", session=name)
		t0 = time.time()
		it = subprocess.run(["bash", ROOT + "/scripts/v2_interim_sdc.sh"], cwd=ROOT)
		drv.log(event="interim end", session=name, rc=it.returncode, seconds=round(time.time() - t0))
		if it.returncode:
			print("INTERIM ANALYSIS FAILED (rc %d): rerun scripts/v2_interim_sdc.sh" % it.returncode)
			rc = 2
		else:
			with open(marker, "w") as f:
				f.write("%s session %s\n" % (time.strftime("%Y-%m-%dT%H:%M:%S"), name))
			print("interim SDC analysis done: logs/interim-sdc-*, ml/blackwell/reports/*-interim*")
	return rc


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("command", choices=["plan", "session", "status"])
	ap.add_argument("--root", default=DEFAULT_ROOT)
	ap.add_argument("--pilot", default=PILOT)
	ap.add_argument("--cap", type=int, default=1000)
	ap.add_argument("--target", type=int, default=300)
	ap.add_argument("--reuse-pilot", action="store_true")
	ap.add_argument("--hours", type=float, default=3.0)
	ap.add_argument("--dry-run", action="store_true")
	ap.add_argument("--smoke", type=int, help="every task runs at most N runs (the chain only)")
	ap.add_argument("--gate-dummy", type=int, choices=[0, 1, 2])
	ap.add_argument("--phases", default="sdc", help="comma-separated phases to run (%s); default sdc" % ",".join(PHASES))
	ap.add_argument("--no-interim", action="store_true", help="do not run scripts/v2_interim_sdc.sh after phase 1")
	a = ap.parse_args()
	ACTIVE[:] = [p for p in PHASES if p in a.phases.split(",")]
	if not ACTIVE or set(a.phases.split(",")) - set(PHASES):
		sys.exit("--phases: one or more of " + ",".join(PHASES))
	a.root = os.path.abspath(a.root)
	a.stop_at = None
	if a.command == "plan":
		return make_plan(a)
	if not os.path.isfile(a.root + "/plan.json"):
		sys.exit("no plan: run_v2_full.py plan --cap 1000 --reuse-pilot")
	if a.command == "status":
		s, rows = status(a.root, json.load(open(a.root + "/plan.json")), quiet=True)
		for r in rows:
			print("  %-12s %-44s %5d/%d" % r)
		print(json.dumps(s, indent=1))
		return 0
	return session(a)


if __name__ == "__main__":
	sys.exit(main())
