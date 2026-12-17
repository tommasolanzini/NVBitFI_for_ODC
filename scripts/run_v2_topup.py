#!/usr/bin/env python3
# Top-up campaign of the v2 register cells (decision of 2026-11-30, after phase 1 of the full
# campaign; ml/blackwell/reports/split-comparison-2026-11-30.md: the bottleneck is the coverage of the
# high-liveness sites, not the split).
#
#   run_v2_topup.py plan [--design pps|fixed] [--target 20] [--cover 0.9] [--force]
#                                                                 lists + <root>/plan.json, no GPU
#   run_v2_topup.py status                                        progress, no GPU
#   run_v2_topup.py session [--hours 3] [--dry-run] [--smoke N]   one session (GPU)
#
# Design, per (workload, register stratum), strata as scripts/v2_lists.py:
#   site weight   W_p = live bit x time of the site: sum over its destinations of the class of
#                 the stratum (GPR, PR, UR, UP) of live x bits, liveness tool of the pilot
#                 (liveness_report.site_table, launches summed). addr has no liveness (an
#                 address is used, not kept): W_p = dynamic instances n_p.
#   top sites     the fewest sites, by decreasing W_p, that hold >= --cover of the weight of
#                 the stratum
#   draw          sites with probability q_p = W_p / W (probability proportional to size),
#                 n draws placed by systematic sampling on the cumulative q: site p gets
#                 floor(n q_p) or ceil(n q_p) runs, expected n q_p. Inside a site one dynamic
#                 instance uniformly (launch by count, index inside it), as v2_lists.py.
#   n             the smallest n such that every top site has >= --target runs counting the
#                 valid runs it already has in the pilot and the full campaign:
#                 existing_p + floor(n q_p) >= target
#   weights       every run records, in <list>.sites.jsonl (and so in its result record):
#                 sampling_weight = (n_p / N) / q_p   per-instance weight, mean 1, as v2_lists
#                                                     (x the liveness weight of the run =
#                                                     bit x time weight, as the analysis does)
#                 draw_prob q_p, site_weight W_p, stratum_weight W, list_runs n, existing_runs,
#                 top_site, design "pps_liveness"
#                 site_stratified_weight = (n_p / N) / (m_p / M), m_p = all runs of the site
#                                                     (pilot + full + top-up), M = their sum:
#                                                     the per-instance weight of the combined data
#                                                     with the site as stratum
#   --design fixed (alternative, much cheaper): no draw; every top site gets exactly
#                 max(0, target - existing_p) runs (site = stratum, take-all of the top sites);
#                 sampling_weight = site_stratified_weight, draw_prob null.
#   Combining with the site-stratified runs of the pilot / full campaign: the two designs have
#   different inclusion probabilities, so the per-run weights are not comparable as they are;
#   for bit x time rates use the site as stratum: weight of a run = W_p / (W x all runs of p).
#
# Execution: the session machinery of run_v2_full.py (preflight, hashes, DUMMY=2 gate per
# batch, deadline, resume from the JSONL files, backup), on <root> (default
# logs/topup-v2-2026-11-30), with the frozen tool builds of the full campaign (<full>/bin),
# copied, never rebuilt. Every session also checks that the hashed files (workloads, injector,
# scripts, builds) equal the baseline of the full campaign. Memory cells: none (memory has no
# liveness; its sites are single words).
# The plan must be written after phase 1 of the full campaign (existing runs); it is frozen
# by the first session (plan.json and the list hashes are in the baseline).
#
# Exit code as run_v2_full.py.

import argparse, glob, hashlib, json, math, os, random, shutil, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_v2_full as F
import run_v2_pilot as pv
import run_final_block as fb
import v2_lists
import liveness_report as lr

ROOT = F.ROOT
PILOT = F.PILOT
FULL = F.DEFAULT_ROOT
DEFAULT_ROOT = ROOT + "/logs/topup-v2-2026-11-30"
DEST_CLASS = {"pr": "PR", "ur": "UR", "up": "UP", "addr": None} # GPR strata: "GPR"
SEED = 20261130


class Cell(F.Cell):
	@property
	def name(self):
		return "v2topup-reg-%s-%s" % (self.app, self.stratum)

	def scaled(self, n):
		return Cell(self.tool, self.app, n, self.stratum, self.mode, self.sec)


# ---------------------------------------------------------------- plan

def site_weights(prof, table, stratum):
	"""{(kernel, pc): {"W", "n_p", "opcode", "launches"}} for the sites of a stratum."""
	cls = DEST_CLASS.get(stratum, "GPR")
	live = {}
	for (k, pc, c, _), s in table.items():
		if c == cls:
			live[(k, pc)] = live.get((k, pc), 0.0) + s["live"] * lr.BITS[c]
	out = {}
	for key, e in v2_lists.sites_of(prof, stratum).items():
		n_p = sum(c for _, c in e["launches"])
		out[key] = {"W": float(n_p) if cls is None else live.get(key, 0.0), "n_p": n_p, "opcode": e["opcode"], "launches": e["launches"]}
	return out


def existing_runs(app, stratum):
	"""Valid runs per site (kernel, pc) in the pilot and the full campaign."""
	recs = F.pilot_records(PILOT, "v2reg-%s-%s" % (app, stratum))
	recs += F.pilot_records(FULL, "v2full-reg-%s-%s" % (app, stratum))
	out = {}
	for r in recs:
		if not r.get("injected") or r.get("suspended_s", 0) > 0.5 or not r.get("site"):
			continue
		k = (r["site"]["kernel"], r["site"]["target_pc"])
		out[k] = out.get(k, 0) + 1
	return out, len(recs)


def top_sites(W, cover):
	keys = sorted(W, key=lambda k: (-W[k]["W"], k))
	tot = sum(W[k]["W"] for k in keys)
	out, c = [], 0.0
	for k in keys:
		if c >= cover * tot or W[k]["W"] <= 0:
			break
		out.append(k)
		c += W[k]["W"]
	return out, tot


def pps_n(W, top, tot, have, target):
	"""Smallest n with have_p + floor(n q_p) >= target on every top site."""
	n = 0
	for k in top:
		need = target - have.get(k, 0)
		if need > 0:
			n = max(n, math.ceil(need * tot / W[k]["W"]))
	while any(have.get(k, 0) + math.floor(n * W[k]["W"] / tot + 1e-9) < target for k in top):
		n += 1
	return n


def systematic(W, tot, n, rng):
	"""Runs per site: n points u + i on the cumulative n q (sorted keys); floor or ceil of n q_p."""
	keys = sorted(k for k in W if W[k]["W"] > 0)
	u = rng.random()
	out, cum, i = {}, 0.0, 0
	for k in keys:
		cum += n * W[k]["W"] / tot
		m = 0
		while i < n and u + i < cum:
			m += 1
			i += 1
		if m:
			out[k] = m
	return out


def write_list(path, app, stratum, W, tot, alloc, n, have, top, rng, design):
	"""v2_lists format (kname kcount instID opSeed bitSeed) and <list>.sites.jsonl."""
	N = sum(W[k]["n_p"] for k in W)
	m = {k: have.get(k, 0) + alloc.get(k, 0) for k in W}
	M = sum(m.values())
	runs = [k for k, m in sorted(alloc.items()) for _ in range(m)]
	rng.shuffle(runs) # a prefix of the list covers the sites evenly (a session may stop in a cell)
	with open(path, "w") as f, open(path + ".sites.jsonl", "w") as g:
		for k in runs:
			e = W[k]
			j = rng.randrange(e["n_p"])
			for launch, c in e["launches"]:
				if j < c:
					break
				j -= c
			q = e["W"] / tot
			ssw = (e["n_p"] / N) / (m[k] / M)
			f.write("%s %d %d %r %r\n" % (k[0], launch, j, rng.random(), rng.random()))
			g.write(json.dumps({"stratum": stratum, "group": v2_lists.GROUP[stratum], "kernel": k[0], "target_pc": k[1], "opcode": e["opcode"],
				"sites": len(W), "site_instances": e["n_p"], "stratum_instances": N,
				"sampling_weight": (e["n_p"] / N) / q if design == "pps" else ssw, "site_stratified_weight": ssw,
				"design": "pps_liveness" if design == "pps" else "fixed_top_sites", "draw_prob": q if design == "pps" else None, "site_weight": e["W"], "stratum_weight": tot, "list_runs": n,
				"existing_runs": have.get(k, 0), "top_site": k in top}) + "\n")


def sha(path):
	return hashlib.sha256(open(path, "rb").read()).hexdigest()


def make_plan(a):
	if os.path.isfile(a.root + "/config/baseline.json"):
		sys.exit("the top-up has started (config/baseline.json): the plan is frozen")
	if os.path.isfile(a.root + "/plan.json") and not a.force:
		sys.exit("plan.json exists: --force to rewrite it (before the first session only)")
	full_plan = json.load(open(FULL + "/plan.json"))
	F.ACTIVE[:] = F.PHASES
	factor = F.measured_factor(FULL, full_plan)
	os.makedirs(a.root + "/lists", exist_ok=True)
	plan = {"design": a.design, "target": a.target, "cover": a.cover, "seed": SEED, "full_speed_factor": round(factor, 3),
		"made": time.strftime("%Y-%m-%dT%H:%M:%S"), "cells": {}}
	for app in pv.V2:
		prof = v2_lists.read_pcprofile("%s/profiles/pc-%s.txt" % (PILOT, app))
		table = lr.site_table(lr.load("%s/liveness/%s/liveness.jsonl" % (PILOT, app)))
		for st in v2_lists.STRATA:
			W = site_weights(prof, table, st)
			if not W:
				continue
			pilot_name = "v2reg-%s-%s" % (app, st)
			if pilot_name not in full_plan["cells"]:
				continue
			have, n_existing = existing_runs(app, st)
			top, tot = top_sites(W, a.cover)
			if not tot:
				continue
			rng = random.Random("%d-%s-%s" % (SEED, app, st))
			if a.design == "pps":
				n = pps_n(W, top, tot, have, a.target)
				alloc = systematic(W, tot, n, rng) if n else {}
			else:
				alloc = {k: a.target - have.get(k, 0) for k in top if have.get(k, 0) < a.target}
				n = sum(alloc.values())
			assert sum(alloc.values()) == n
			assert all(have.get(k, 0) + alloc.get(k, 0) >= a.target for k in top), (app, st)
			c = Cell("reg", app, n, stratum=st, sec=full_plan["cells"][pilot_name]["seconds_per_run"])
			x = {"app": app, "stratum": st, "n": n, "sites": len(W), "sites_with_weight": sum(W[k]["W"] > 0 for k in W),
				"top_sites": len(top), "top_sites_below_target": sum(have.get(k, 0) < a.target for k in top),
				"existing_runs": n_existing, "existing_runs_on_top_sites": sum(have.get(k, 0) for k in top),
				"weight_share_top_sites_at_target_before": sum(W[k]["W"] for k in top if have.get(k, 0) >= a.target) / tot,
				"runs_on_top_sites": sum(alloc.get(k, 0) for k in top), "sites_drawn": len(alloc),
				"runs_fixed_allocation": sum(max(0, a.target - have.get(k, 0)) for k in top),
				"seconds_per_run": c.sec}
			if n:
				lst = "%s/lists/%s.txt" % (a.root, c.name)
				write_list(lst, app, st, W, tot, alloc, n, have, top, rng, a.design)
				x["list_sha256"] = sha(lst)
				x["sites_sha256"] = sha(lst + ".sites.jsonl")
			plan["cells"][c.name] = x
	cs = plan["cells"].values()
	plan["runs"] = sum(x["n"] for x in cs)
	plan["runs_fixed_allocation"] = sum(x["runs_fixed_allocation"] for x in cs)
	plan["gpu_hours"] = sum(x["n"] * x["seconds_per_run"] for x in cs) * factor / 3600
	plan["gpu_hours_fixed_allocation"] = sum(x["runs_fixed_allocation"] * x["seconds_per_run"] for x in cs) * factor / 3600
	plan["gate_hours_once"] = sum(F.GATE * x["seconds_per_run"] for x in cs if x["n"]) * factor / 3600
	json.dump(plan, open(a.root + "/plan.json", "w"), indent=1)
	print("%-34s %6s %5s %5s %7s %7s %6s" % ("cell", "sites", "top", "below", "pps_n", "fixed", "hours"))
	for name, x in plan["cells"].items():
		print("%-34s %6d %5d %5d %7d %7d %6.2f" % (name, x["sites"], x["top_sites"], x["top_sites_below_target"], x["n"],
			x["runs_fixed_allocation"], x["n"] * x["seconds_per_run"] * factor / 3600))
	print(json.dumps({k: v for k, v in plan.items() if k != "cells"}, indent=1))


# ---------------------------------------------------------------- session (run_v2_full.py machinery)

def tasks(plan):
	cells = sorted(plan["cells"].items())
	return [("topup", Cell("reg", x["app"], x["n"], stratum=x["stratum"], sec=x["seconds_per_run"]), x["n"]) for _, x in cells if x["n"]]


def measured_factor(root, plan):
	p = root + "/status.jsonl"
	sec = {name: x["seconds_per_run"] for name, x in plan["cells"].items()}
	real = want = 0.0
	if os.path.isfile(p):
		for l in open(p):
			e = json.loads(l)
			if e.get("stage") == "dummy0" and e.get("cell") in sec and e.get("new_runs"):
				real += e["seconds"]
				want += e["new_runs"] * sec[e["cell"]]
	return real / want if want > 60 else plan.get("full_speed_factor", 1.0)


def status(root, plan, quiet=False):
	f = measured_factor(root, plan)
	rows, left_s, left_runs, done_runs = [], 0.0, 0, 0
	for phase, c, limit in tasks(plan):
		d = F.done_of(root, c, limit)
		rows.append((phase, c.name, min(d, limit), limit))
		done_runs += min(d, limit)
		left_runs += max(0, limit - d)
		left_s += max(0, limit - d) * c.sec * f
	gate_s = F.gate_seconds(root)
	done = sum(r[2] >= r[3] for r in rows)
	s = {"phases": "topup", "runs_done": done_runs, "runs_planned": plan["runs"], "runs_left": left_runs,
		"hours_left": round(left_s / 3600, 2), "speed_factor": round(f, 3),
		"gate_minutes_per_session": round(gate_s / 60, 1) if gate_s is not None else None,
		"sdc_cells_planned_runs_done": "%d/%d top-up cells" % (done, len(rows)), "sdc_cells_with_target_rows": "n/a (top-up)",
		"sdc_targets_done": False, "sdc_phases_done": False,
		"next": next(("%s %s %d/%d" % r for r in rows if r[2] < r[3]), "nothing: top-up done")}
	if not quiet:
		print(json.dumps(s, indent=1))
	return s, rows


class Driver(F.Driver):
	def gate(self, cells):
		"""As run_v2_full.py, but a cell with fewer than GATE runs in its list is gated on all of them."""
		for c in cells:
			g = c.scaled(min(F.GATE, self.a.smoke or F.GATE, c.n))
			self.check_gate(g, self.run_cell(g, "dummy1"))

	def run_reg(self, c, stage, base):
		"""The list of the plan (its first c.n entries for a gate) instead of a v2_lists draw."""
		src = "%s/lists/%s.txt" % (self.root, c.name)
		orig = v2_lists.make_list

		def copy_list(profile, stratum, n, seed, out):
			lines = open(src).readlines()[:n]
			sites = open(src + ".sites.jsonl").readlines()[:n]
			if len(lines) != n or len(sites) != n:
				raise fb.Stop("%s has fewer than %d entries" % (src, n))
			open(out, "w").writelines(lines)
			open(out + ".sites.jsonl", "w").writelines(sites)
			return None, None
		v2_lists.make_list = copy_list
		try:
			return super().run_reg(c, stage, base)
		finally:
			v2_lists.make_list = orig


def check_against_full(root, plan):
	"""Same hashed files and frozen builds as the full campaign; lists as in the plan."""
	base = json.load(open(FULL + "/config/baseline.json"))
	now = F.snapshot(root)
	bad = []
	strip = lambda h: {k: v for k, v in h.items() if not k.endswith("/plan.json") and "/bin/" not in k}
	b, n = strip(base["files"]), strip(now["files"])
	bad += ["%s differs from the full campaign" % k for k in sorted(set(b) | set(n)) if b.get(k) != n.get(k)]
	bins = lambda h: {os.path.basename(k): v for k, v in h.items() if "/bin/" in k}
	if bins(base["files"]) != bins(now["files"]):
		bad.append("frozen builds differ from the full campaign")
	for name, x in plan["cells"].items():
		if x["n"]:
			lst = "%s/lists/%s.txt" % (root, name)
			if not os.path.isfile(lst) or sha(lst) != x["list_sha256"] or sha(lst + ".sites.jsonl") != x["sites_sha256"]:
				bad.append("list of %s differs from the plan" % name)
	return bad


def session(a):
	plan = json.load(open(a.root + "/plan.json"))
	if not os.path.isdir(a.root + "/bin"):
		shutil.copytree(FULL + "/bin", a.root + "/bin")
	if not a.dry_run:
		bad = check_against_full(a.root, plan)
		if bad:
			print("STOP: %d differences: %s" % (len(bad), "; ".join(bad[:8])))
			with open(a.root + "/STOPPED.txt", "w") as f:
				f.write("; ".join(bad) + "\n")
			return 2
	# the session of run_v2_full.py with the top-up cells, status and driver
	F.tasks, F.status, F.measured_factor, F.Driver, F.Cell = tasks, status, measured_factor, Driver, Cell
	return F.session(a)


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("command", choices=["plan", "session", "status"])
	ap.add_argument("--root", default=DEFAULT_ROOT)
	ap.add_argument("--design", choices=["pps", "fixed"], default="pps")
	ap.add_argument("--target", type=int, default=20)
	ap.add_argument("--cover", type=float, default=0.9)
	ap.add_argument("--force", action="store_true")
	ap.add_argument("--hours", type=float, default=3.0)
	ap.add_argument("--dry-run", action="store_true")
	ap.add_argument("--smoke", type=int)
	ap.add_argument("--gate-dummy", type=int, choices=[0, 1, 2])
	a = ap.parse_args()
	a.root = os.path.abspath(a.root)
	a.stop_at, a.no_interim = None, True
	if a.command == "plan":
		return make_plan(a)
	if not os.path.isfile(a.root + "/plan.json"):
		sys.exit("no plan: run_v2_topup.py plan")
	if a.command == "status":
		s, rows = status(a.root, json.load(open(a.root + "/plan.json")), quiet=True)
		for r in rows:
			print("  %-8s %-40s %5d/%d" % r)
		print(json.dumps(s, indent=1))
		return 0
	return session(a)


if __name__ == "__main__":
	sys.exit(main())
