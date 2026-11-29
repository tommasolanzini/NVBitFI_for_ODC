#!/usr/bin/env python3
# Campaign driver of the memory-data injector (mem_injector/). Results and
# their configuration go in one directory, as for the other campaigns.
#
#   run_mem_campaign.py profile <app> <dir>
#   run_mem_campaign.py list <app> <dir> --mode a|b|s|u -n N --seed S
#   run_mem_campaign.py run <app> <dir> --mode a|b|s|u
#   run_mem_campaign.py one <app> <dir> <file with one target as JSON>
#   run_mem_campaign.py avf <app> <dir>    AVF of shared memory, from mode u
#   run_mem_campaign.py rates <app> <dir> --floor-us F   mode b, both bounds of the time weights
#
# Multi-cell upsets, at list time: --mcu adj_bits --k 3, or --mcu adj_words --k 2 --step 4
#
# Reuses the classification of run_one_injection.py, so that the outcomes mean
# the same as in the register campaigns. Build first:
#   make -C mem_injector ARCH=sm_120 DUMMY=0

import argparse, datetime, json, os, shutil, signal, subprocess, sys, time

import params as p
import common_functions as cf
import run_one_injection as roi
import mem_plan as mp

TOOL = p.NVBITFI_HOME + "/mem_injector/mem_injector.so"


def prepare_env(app):
	cf.set_env(app, False)
	os.environ["PRELOAD_FLAG"] = "LD_PRELOAD=" + TOOL


def run_workload(app, run_dir):
	cmd = p.script_dir[app] + "/" + p.run_script + " " + p.apps[app][4]
	return subprocess.Popen(cmd, shell=True, executable="/bin/bash", preexec_fn=os.setsid, cwd=run_dir)


def save_hashes(app, base):
	cf.save_hashes(base + "/config/hashes.jsonl", app, TOOL)


def phase_run(app, base, phase, name=None):
	run_dir = base + "/profile-" + (name or phase)
	shutil.rmtree(run_dir, True)
	os.makedirs(run_dir)
	os.environ["MEMINJ_PHASE"] = phase
	os.environ["MEMINJ_EVENTS"] = run_dir + "/events.jsonl"
	with cf.RunTmp():
		rc = run_workload(app, run_dir).wait()
	del os.environ["MEMINJ_PHASE"], os.environ["MEMINJ_EVENTS"]
	if rc != 0:
		sys.exit("%s run failed with exit code %d" % (phase, rc))
	return mp.load_events(run_dir + "/events.jsonl")


# Durations of the kernels: clean runs, no tool, of the copy of the workload that
# repeats each launch (tests/kernel_timing). The workload itself launches once.
TIMING_RUNS = 10


NCU_JSON = p.NVBITFI_HOME + "/logs/scaling-2026-11-10/ncu/ncu.json" # scripts/run_ncu.py


def measure_kernel_timing(app, base):
	binary = p.NVBITFI_HOME + "/tests/kernel_timing/repeat_" + app
	if not os.path.exists(binary):
		# large variants have no repeat_<app>: GPU-side durations measured with ncu, no tool
		if os.path.isfile(NCU_JSON) and app in json.load(open(NCU_JSON))["workloads"]:
			return mp.kernel_timing_from_ncu(NCU_JSON, app)
		sys.exit(binary + " not found: run make -C tests/kernel_timing")
	run_dir = base + "/profile-kernel-timing"
	shutil.rmtree(run_dir, True)
	os.makedirs(run_dir)
	env = {k: v for k, v in os.environ.items() if k != "LD_PRELOAD"}
	env["CUDA_MODULE_LOADING"] = "EAGER"
	outputs = []
	for i in range(TIMING_RUNS):
		r = subprocess.run([binary], cwd=run_dir, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
		if r.returncode != 0:
			sys.exit("%s failed with exit code %d" % (binary, r.returncode))
		outputs.append(r.stderr)
		open("%s/stderr-%d.txt" % (run_dir, i), "w").write(r.stderr)
	return mp.kernel_timing(outputs)


def cmd_profile(a, base):
	prepare_env(a.app)
	os.makedirs(base, exist_ok=True)
	timing = measure_kernel_timing(a.app, base)
	json.dump(timing, open(base + "/kernel-timing.json", "w"), indent=1)
	print(json.dumps(timing, indent=1))
	save_hashes(a.app, base)
	runs = [phase_run(a.app, base, "timing", "timing-%d" % i) for i in range(TIMING_RUNS)]
	events = mp.merge_profiles(mp.mean_timeline(runs), phase_run(a.app, base, "count"))
	events = mp.apply_kernel_timing(events, timing)
	json.dump(events, open(base + "/mem-profile.json", "w"), indent=1)
	x = mp.exposure(events)
	json.dump(x, open(base + "/exposure.json", "w"), indent=1)
	print(json.dumps(x, indent=1))
	if mp.kernels_with_shm(events):
		x = mp.shared_exposure(events)
		json.dump(x, open(base + "/exposure-shared.json", "w"), indent=1)
		print(json.dumps(x, indent=1))
	for b in mp.buffers_of(events).values():
		print("buffer", b)


def list_path(base, mode):
	return base + "/injection-list-mode" + mode + ".jsonl"


def cmd_list(a, base):
	events = json.load(open(base + "/mem-profile.json"))
	with open(list_path(base, a.mode), "w") as f:
		if a.mode == mp.MODE_UNIFORM:
			targets = mp.sample_uniform(events, a.n, a.seed)
		elif a.mode == mp.MODE_AFTER_STORE:
			targets = mp.sample_after_store(events, a.n, a.seed)
		else:
			targets = mp.sample_targets(events, a.mode, a.n, a.seed)
		if a.mcu:
			targets = mp.apply_mcu(targets, events, a.mcu, a.k, a.step, a.seed)
		for i, t in enumerate(targets, 1):
			t["icount"] = i
			t["seed"] = a.seed
			f.write(json.dumps(t) + "\n")


def to_int(v, default=-1):
	try:
		return int(v, 0)
	except (TypeError, ValueError):
		return default


# All the words hit, from the lines
# "memCell<N>: delta applied old new readsOld readsNew writes first hostReads hostWrites smOld smNew"
def cells_from_log(log):
	cells = []
	for n in range(to_int(log.get("numCells"), 0)):
		f = log.get("memCell%d" % n, "").split()
		if len(f) == 12:
			cells.append({"delta": int(f[0]), "applied": int(f[1]), "old_word": f[2], "new_word": f[3],
				"reads_old": int(f[4]), "reads_new": int(f[5]), "writes_after": int(f[6]), "first_access": int(f[7]),
				"host_reads": int(f[8]), "host_writes": int(f[9]), "sms_old": int(f[10], 16), "sms_new": int(f[11], 16)})
	return cells


def record_from_log(log):
	r = {
		"structure": log.get("structure", ""), "timing_mode": log.get("mode", ""),
		"buffer": to_int(log.get("bufferId")), "buffer_size": to_int(log.get("bufferSize")),
		"offset": to_int(log.get("offset")), "bit": to_int(log.get("bit")),
		"old_word": log.get("oldWord", ""), "new_word": log.get("newWord", ""),
		"target_event": to_int(log.get("targetEvent")), "flip_kernel": to_int(log.get("flipKernel")),
		"dyn_instr": to_int(log.get("dynInstr")), "pc": log.get("pcOffset", ""),
		"tid": to_int(log.get("tid")), "cta": to_int(log.get("ctaID")), "sm": to_int(log.get("smID")),
		"warp_slot": to_int(log.get("warpID")), "lane": to_int(log.get("laneID")),
		"reads_old": to_int(log.get("readsOld"), 0), "reads_new": to_int(log.get("readsNew"), 0),
		"loads": to_int(log.get("loads")), "writes_after": to_int(log.get("writesAfter"), 0),
		"sms_old": to_int(log.get("smOld"), 0), "sms_new": to_int(log.get("smNew"), 0),
		"sms_loads": to_int(log.get("smLoads"), 0), "first_access": to_int(log.get("firstAccess"), 0),
		"host_reads": to_int(log.get("hostReads"), 0), "host_writes": to_int(log.get("hostWrites"), 0),
		"read_kernels": mp.kernels_from_mask(to_int(log.get("readKernels"), 0)),
		"injected": bool(log.get("errorInjected", False)) and "newWord" in log,
		"mcu_k_applied": to_int(log.get("mcuK"), 1), "cells_requested_tool": to_int(log.get("cellsRequested"), 1),
		"cells": cells_from_log(log),
	}
	if r["structure"] == "shared":
		# offset and bit actually flipped: in mode s the thread picks them
		mask = to_int(log.get("shmMask"), 0)
		r.update({"target_sm": to_int(log.get("targetSM")), "offset": to_int(log.get("shmWordOffset")),
			"bit": (mask & -mask).bit_length() - 1 if mask else -1, "mask": hex(mask), "buffer": -1, "buffer_size": -1,
			"unseen_shared_instrs": to_int(log.get("unseenSharedInstrs"), 0),
			"residents": to_int(log.get("residents")), "chosen_cta": to_int(log.get("chosenCta"))})
	return r


def run_target(a, base, t, out_name):
	icount = str(t.get("icount", 0))
	run_dir = "%s/runs-mode%s/icount%s" % (base, t["mode"], icount)
	shutil.rmtree(run_dir, True)
	os.makedirs(run_dir)
	open(run_dir + "/" + p.injection_seeds, "w").write(mp.target_to_info(t))

	# the classification of run_one_injection.py works in the current directory
	roi.stdout_fname = run_dir + "/" + p.stdout_file
	roi.stderr_fname = run_dir + "/" + p.stderr_file
	roi.new_directory = run_dir
	start = datetime.datetime.now()
	suspended_before = cf.suspended_seconds()
	dmesg_before = roi.cmdline("dmesg")
	cwd = os.getcwd()
	os.chdir(run_dir)
	with cf.RunTmp(), roi.coredump_env(run_dir): # NVBit temporary files removed also after a crash or a timeout
		pr = run_workload(a.app, run_dir)
		timeout_flag, retcode = roi.is_timeout(a.app, pr)
	dmesg_delta = roi.get_dmesg_delta(dmesg_before, roi.cmdline("dmesg")).replace("\n", "; ").replace(":", "-")
	log = roi.read_inj_log()
	rec = dict(t)
	rec.update(record_from_log(log))
	if timeout_flag:
		cat = p.TIMEOUT
	else:
		cat = roi.classify_injection(a.app, "mem", t.get("kernel_name", ""), t.get("kernel", -1), t.get("inst", -1), 0, t["bit"], retcode, dmesg_delta)
	rec.update({"app": a.app, "outcome": cat, "outcome_str": p.CAT_STR[cat - 1],
		"exit_code": retcode, "xids": roi.get_xids(dmesg_delta), "dmesg": dmesg_delta,
		"cuda_error": roi.get_cuda_error(open(p.inj_run_log).read() if os.path.isfile(p.inj_run_log) else "") or roi.get_cuda_error(open(p.stdout_file).read() if os.path.isfile(p.stdout_file) else ""),
		"signature": roi.get_signature(a.app),
		"coredump": roi.coredump.collect(run_dir) if os.environ.get("NVBITFI_COREDUMP") == "1" else None,
		"suspended_s": round(cf.suspended_seconds() - suspended_before, 3),
		"runtime_s": (datetime.datetime.now() - start).total_seconds()})
	rec["masked_subclass"] = mp.masked_subclass(rec) if cat in (p.MASKED_OTHER,) else None
	os.chdir(cwd)
	with open(base + "/" + out_name, "a") as f:
		f.write(json.dumps(rec) + "\n")
	print("icount=%s mode=%s buffer=%d offset=%d bit=%d sm=%d cta=%d outcome=%s reads old/new/all=%d/%d/%d host=%d first=%d subclass=%s" % (icount, t["mode"], rec["buffer"], rec["offset"], rec["bit"], rec["sm"], rec["cta"],
		p.CAT_STR[cat - 1], rec["reads_old"], rec["reads_new"], rec["loads"], rec["host_reads"], rec["first_access"], rec["masked_subclass"]))
	time.sleep(0.2)


def cmd_run(a, base):
	prepare_env(a.app)
	save_hashes(a.app, base)
	out = "results-mode%s.jsonl" % a.mode
	done = set()
	if os.path.isfile(base + "/" + out):
		done = {json.loads(line)["icount"] for line in open(base + "/" + out)}
	for i, line in enumerate(open(list_path(base, a.mode))):
		if a.limit is not None and i >= a.limit:
			break # only the first entries of the list (the draws are i.i.d., a prefix is a sample)
		t = json.loads(line)
		if t["icount"] not in done:
			stop_at = os.environ.get("NVBITFI_STOP_AT") # deadline, as in run_injections.py
			if stop_at and time.time() >= float(stop_at):
				print("NVBITFI_STOP_AT reached: stopping before icount %s, the next launch resumes here" % t["icount"])
				sys.exit(3)
			run_target(a, base, t, out)


def cmd_one(a, base):
	prepare_env(a.app)
	run_target(a, base, json.load(open(a.target)), "results-manual.jsonl")


def cmd_avf(a, base):
	results = [json.loads(line) for line in open(base + "/results-mode" + mp.MODE_UNIFORM + ".jsonl")]
	exposure = json.load(open(base + "/exposure-shared.json"))
	x = mp.shared_avf(results, exposure)
	json.dump(x, open(base + "/avf-shared.json", "w"), indent=1)
	print(json.dumps(x, indent=1))


def cmd_rates(a, base):
	if a.floor_us is None:
		sys.exit("rates needs --floor-us, the host time of an empty kernel")
	results = [json.loads(line) for line in open(base + "/results-mode" + mp.MODE_DURING + ".jsonl")]
	events = json.load(open(base + "/mem-profile.json"))
	timing = json.load(open(base + "/kernel-timing.json"))
	x = mp.mode_b_rates(results, events, timing, a.floor_us)
	json.dump(x, open(base + "/rates-modeb.json", "w"), indent=1)
	print(json.dumps(x, indent=1))


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("command", choices=["profile", "list", "run", "one", "avf", "rates"])
	ap.add_argument("app")
	ap.add_argument("dir")
	ap.add_argument("target", nargs="?")
	ap.add_argument("--mode", choices=["a", "b", "s", "u"])
	ap.add_argument("-n", type=int, default=100)
	ap.add_argument("--seed", type=int, default=1)
	ap.add_argument("--limit", type=int, help="run: only the first N targets of the list")
	ap.add_argument("--mcu", choices=[mp.MCU_ADJ_BITS, mp.MCU_ADJ_WORDS])
	ap.add_argument("--k", type=int, help="multi-cell size")
	ap.add_argument("--step", type=int, help="adj_words: bytes between the words")
	ap.add_argument("--floor-us", type=float)
	a = ap.parse_args()
	base = os.path.abspath(a.dir)
	os.makedirs(base, exist_ok=True)
	{"profile": cmd_profile, "list": cmd_list, "run": cmd_run, "one": cmd_one, "avf": cmd_avf, "rates": cmd_rates}[a.command](a, base)


if __name__ == "__main__":
	main()
