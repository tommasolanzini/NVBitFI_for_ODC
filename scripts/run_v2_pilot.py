#!/usr/bin/env python3
# Pilot campaign of the v2 workloads on Blackwell (docs/workloads-v2-design.md, section 7).
# Same driver as run_final_block.py (DUMMY=2 gate before every part, disk and power
# checks before every cell, deadline), with the v2 cells:
#
#   register cells: one per (workload, stratum), site-stratified lists (v2_lists.py), each
#                   run records its target PC and sampling weight
#   memory cells:   run_mem_campaign.py modes a/b (global) and u/s (shared), as v1
#
#   run_v2_pilot.py [--root DIR] [--dry-run] [--smoke N] [--part P] [--gate-dummy D] [--stop-at TIME]
#
# The gate of a register cell also checks: pass 2 and 3 forced (FI_FORCE_PASSES=1) and
# correct, so injection and counting stay in pass 1 (T1); instances of the target PC equal
# to the per-PC profile (T5); groupInstrs equal to the profile.

import argparse, glob, json, os, re, shutil, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_final_block as fb
import v2_lists

ROOT = fb.ROOT
V2 = ["gemm_smem", "gemm_tc", "cnn_v2", "attention", "spmv", "stencil2d", "reduce"]
DEFAULT_ROOT = ROOT + "/logs/pilot-v2-2026-11-25"
S_REG = 1.0 # seconds per run, for --dry-run only (to be measured)
S_MEM = 1.6
SHM_APPS = ["gemm_smem", "gemm_tc", "cnn_v2", "attention", "stencil2d", "reduce"]


class Cell(fb.Cell):
	def __init__(self, tool, app, n, stratum=None, mode=None):
		super().__init__(tool, app, n, igid=v2_lists.GROUP.get(stratum), bfm=0 if stratum else None, mode=mode)
		self.stratum = stratum

	@property
	def name(self):
		if self.tool == "reg":
			return "v2reg-%s-%s" % (self.app, self.stratum)
		return "v2mem-%s-mode%s" % (self.app, self.mode)

	def seconds(self):
		return self.n * (S_REG if self.tool == "reg" else S_MEM)

	def scaled(self, n):
		return Cell(self.tool, self.app, n, self.stratum, self.mode)


def reg_cells(census, n):
	return [Cell("reg", a, n, stratum=s) for a in V2 for s in v2_lists.STRATA if census.get(a, {}).get(s, 0) > 0]


def mem_cells(n):
	return [Cell("mem", a, n, mode=m) for a in V2 for m in ("a", "b")] + [Cell("mem", a, n, mode=m) for a in SHM_APPS for m in ("u", "s")]


def parts(census):
	return [fb.part("registers, site-stratified", reg_cells(census, 20), reg_cells(census, 100)),
		fb.part("memory", mem_cells(20), mem_cells(200))]


def profile_by_launch(path):
	"""{launch index: {group or opcode: count}}: v2 workloads launch a kernel more than once,
	so run_final_block.parse_profile (by kernel name, last launch wins) does not apply."""
	out = {}
	for line in open(path):
		if "kernel_name" in line:
			idx = int(re.search(r"index: (\d+);", line).group(1))
			out[idx] = {g: int(c) for g, c in re.findall(r"\b([a-z_0-9]+): (\d+),", line)}
	return out


def gate_problems_v2(records, n, profile, pcprof):
	# v1 checks with the group count compared per launch (below), not per kernel name
	bad = [b for b in fb.gate_problems_reg(records, n, {}, "") if "profile says" not in b]
	group = records[0]["group"] if records else ""
	for r in records:
		want = profile.get(int(r.get("kcount", -1)), {}).get(group)
		if r["outcome"] in fb.MASKED and want is not None and r.get("group_instrs") != want:
			bad.append("icount %s: %s instances, profile says %s" % (r.get("icount"), r.get("group_instrs"), want))
	counts = {}
	for idx, k, sites in pcprof:
		for s in sites:
			counts[(idx, s["pc"])] = s["count"]
	for r in records:
		tag = "icount %s" % r.get("icount")
		site = r.get("site", {})
		want = counts.get((int(r.get("kcount", -1)), site.get("target_pc")))
		if r["outcome"] in fb.MASKED and want is not None and r.get("pc_instances") != want:
			bad.append("%s: %s instances of pc 0x%x, profile says %s" % (tag, r.get("pc_instances"), site.get("target_pc", -1), want))
		sig = r.get("signature") or {}
		if sig.get("n_passes") != 3 or sig.get("pass2_correct") != 1 or sig.get("persistence") != "none":
			bad.append("%s: forced passes not all correct (%s passes, pass 2 correct %s)" % (tag, sig.get("n_passes"), sig.get("pass2_correct")))
		for k in ("inputs_changed", "canary_words", "stages_unwritten"):
			if sig.get(k):
				bad.append("%s: %s = %s in DUMMY" % (tag, k, sig.get(k)))
	return bad


class Driver(fb.Driver):
	def save_config(self):
		d = self.root + "/config"
		os.makedirs(d, exist_ok=True)
		stamp = time.strftime("%Y%m%d-%H%M%S")
		head = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], stdout=subprocess.PIPE, universal_newlines=True).stdout.strip()
		diff = subprocess.run(["git", "-C", ROOT, "diff", "HEAD"], stdout=subprocess.PIPE, universal_newlines=True).stdout
		with open("%s/git-%s.txt" % (d, stamp), "w") as f:
			f.write("head %s\n" % head)
		with open("%s/uncommitted-%s.diff" % (d, stamp), "w") as f:
			f.write(diff)
		shutil.copytree(ROOT + "/test-apps/v2common", "%s/v2common-%s" % (d, stamp))
		for app in V2:
			self.record_hash("%s/test-apps/%s/%s" % (ROOT, app, app), kind="workload")
		drv = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,name", "--format=csv,noheader"], stdout=subprocess.PIPE, universal_newlines=True).stdout.strip()
		with open("%s/system-%s.txt" % (d, stamp), "w") as f:
			f.write("driver: %s\nkernel: %s\n" % (drv, os.uname().release))

	def reg_profile(self, app):
		path = "%s/profiles/reg-%s.txt" % (self.root, app)
		if not os.path.isfile(path):
			super().reg_profile(app)
			shutil.copy("%s/profiles/reg-%s/logs/%s/nvbitfi-pcprofile.txt" % (self.root, app, app), "%s/profiles/pc-%s.txt" % (self.root, app))
		return path

	def run_reg(self, c, stage, base):
		profile = self.reg_profile(c.app)
		pcprof = "%s/profiles/pc-%s.txt" % (self.root, c.app)
		self.build("injector", self.tool_dummy(stage))
		home = "%s/%s" % (base, c.name)
		self.make_home(home, c.app, c.igid, c.bfm, c.n)
		logs = "%s/logs/%s" % (home, c.app)
		os.makedirs(logs + "/injection-list", exist_ok=True)
		shutil.copy(profile, logs + "/nvbitfi-igprofile.txt")
		lst = "%s/injection-list/modeinst_value-igid%d.bfm0.%d.txt" % (logs, c.igid, c.n)
		if not os.path.isfile(lst):
			v2_lists.make_list(v2_lists.read_pcprofile(pcprof), c.stratum, c.n, c.seed(stage), lst)
		env = dict(self.env, NVBITFI_HOME=home)
		if stage == "dummy1":
			env["FI_FORCE_PASSES"] = "1" # T1 check: passes 2-3 run and stay correct
		out = home + "/driver.log"
		rc = self.sh("cd %s/scripts && python3 run_injections.py standalone" % home, env, out)
		if rc == fb.STOP_AT_EXIT:
			self.check_deadline("during " + c.name)
		if rc:
			raise fb.Stop("%s failed, see %s" % (c.name, out))
		files = glob.glob(logs + "/results-*.jsonl")
		return fb.load_jsonl(files[0]) if files else []

	def check_gate(self, c, records):
		if c.tool == "reg":
			bad = gate_problems_v2(records, c.n, profile_by_launch("%s/profiles/reg-%s.txt" % (self.root, c.app)),
				v2_lists.read_pcprofile("%s/profiles/pc-%s.txt" % (self.root, c.app)))
		else:
			bad = fb.gate_problems_mem(records, c.n)
		if bad:
			raise fb.Stop("gate of %s is not 100%% Masked: %d problems, first ones: %s" % (c.name, len(bad), "; ".join(bad[:5])))


def census(root):
	out = {}
	for a in V2:
		p = "%s/profiles/pc-%s.txt" % (root, a)
		if os.path.isfile(p):
			out[a] = v2_lists.census(p)
	return out


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--root", default=DEFAULT_ROOT)
	ap.add_argument("--dry-run", action="store_true")
	ap.add_argument("--smoke", type=int)
	ap.add_argument("--part", type=int)
	ap.add_argument("--gate-dummy", type=int, choices=[0, 1, 2])
	ap.add_argument("--stop-at")
	ap.add_argument("--profiles-only", action="store_true", help="profile the 7 workloads and print the census (P1)")
	a = ap.parse_args()
	a.root = os.path.abspath(a.root)
	os.makedirs(a.root + "/profiles", exist_ok=True)
	os.makedirs(a.root + "/config", exist_ok=True)
	d = Driver(a)
	if a.profiles_only:
		for app in V2:
			d.reg_profile(app)
		c = census(a.root)
		json.dump(c, open(a.root + "/census.json", "w"), indent=1)
		print(json.dumps(c, indent=1))
		return 0
	c = census(a.root)
	if len(c) != len(V2):
		sys.exit("profiles missing: run with --profiles-only first")
	ps = parts(c)
	if a.part is not None:
		ps = [ps[a.part]]
	if a.smoke:
		ps = fb.scale(ps, a.smoke)
	if a.dry_run:
		fb.dry_run(7, ps)
		return 0
	return d.run_block(ps)


if __name__ == "__main__":
	sys.exit(main())
