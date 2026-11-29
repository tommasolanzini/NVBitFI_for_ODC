#!/usr/bin/env python3
# Site-stratified injection lists for the v2 workloads (T4 + T5, docs/workloads-v2-design.md).
#
#   v2_lists.py <nvbitfi-pcprofile.txt> <stratum> <n> <seed> <list.txt>
#   v2_lists.py census <nvbitfi-pcprofile.txt> [...]
#
# A stratum is a stage-1 register class and the group that reaches it:
#   GPR classes (fp32 fp64 fp16 tc sfu int move ld_data ld_const) -> group gp (12), sites =
#       the PCs whose opcode maps to the class (ml/label_map.yaml) and that write a GPR
#   pr -> group pr (3);  ur, up -> group uniform (9), split by the destination class;
#   addr -> group addr (13)
# Kernels named fi_* (harness: ABFT) are not sites.
#
# Draw of one run: a site uniformly among the sites of the stratum, then one dynamic
# instance of that site uniformly (a launch with probability count/total, an index
# inside it). Inclusion probability of an instance i of site p:
#     pi_i = 1 / (S * n_p)          S sites, n_p instances of p
# Per-instance sampling inside the stratum would give 1 / N (N = sum of n_p), so the
# sampling weight of the run, to recover per-instance rates, is
#     w = S * n_p / N               (mean 1 over the draws)
# It is written for every run, with S, n_p and N, in <list.txt>.sites.jsonl (line k =
# run k of the list). The list itself keeps the v1 format: kname kcount instID opSeed bitSeed.

import collections, json, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ml"))
import labels  # noqa: E402

G_PR, G_UNIFORM, G_GP, G_ADDR = 3, 9, 12, 13
FLAG_ELIG_OWN, FLAG_ELIG_GP, FLAG_ELIG_ADDR = 0x1, 0x4, 0x10
GPR_CLASSES = ["fp32", "fp64", "fp16", "tc", "sfu", "int", "move", "ld_data", "ld_const"]
STRATA = GPR_CLASSES + ["pr", "ur", "up", "addr"]
GROUP = dict({c: G_GP for c in GPR_CLASSES}, pr=G_PR, ur=G_UNIFORM, up=G_UNIFORM, addr=G_ADDR)
HARNESS = re.compile(r"^(_Z\d+)?fi_")
SITE = re.compile(r"([0-9a-f]+):([A-Z0-9_]+):([0-9a-f]+):([a-z_0-9]+):G(\d+)P(\d+)U(\d+)Q(\d+):(\d+)")


def read_pcprofile(path):
	"""[(launch index, kernel, [site dicts])]"""
	out = []
	for line in open(path):
		if not line.startswith("NVBit-pcprofile"):
			continue
		f = line.split(";")
		idx = int(f[1].split(":")[1])
		kname = f[2].split("kernel_name:")[1].strip()
		sites = []
		for m in SITE.finditer(f[3]):
			sites.append({"pc": int(m.group(1), 16), "opcode": m.group(2), "flags": int(m.group(3), 16), "group": m.group(4),
				"gpr": int(m.group(5)), "pr": int(m.group(6)), "ur": int(m.group(7)), "up": int(m.group(8)), "count": int(m.group(9))})
		out.append((idx, kname, sites))
	return out


def stratum_of(s):
	"""Strata a static site belongs to (a site can be in addr and in a value stratum)."""
	out = []
	if s["flags"] & FLAG_ELIG_ADDR:
		out.append("addr")
	if s["flags"] & FLAG_ELIG_GP and s["gpr"]:
		c = labels.OPCODE.get(s["opcode"])
		if c in GPR_CLASSES:
			out.append(c)
	if s["group"] == "pr" and s["flags"] & FLAG_ELIG_OWN:
		out.append("pr")
	if s["group"] == "uniform" and s["flags"] & FLAG_ELIG_OWN:
		out.append("up" if s["up"] and not s["ur"] else "ur")
	return out


def sites_of(profile, stratum):
	"""{(kernel, pc): {"opcode", "launches": [(launch, kernel count index, count)]}}"""
	sites = {}
	for idx, kname, ss in profile:
		if HARNESS.match(kname):
			continue
		for s in ss:
			if stratum in stratum_of(s):
				e = sites.setdefault((kname, s["pc"]), {"opcode": s["opcode"], "launches": []})
				e["launches"].append((idx, s["count"]))
	return sites


def make_list(profile, stratum, n, seed, out):
	rng = random.Random(seed)
	sites = sites_of(profile, stratum)
	keys = sorted(sites)
	if not keys:
		sys.exit("no site of stratum %s" % stratum)
	total = sum(c for k in keys for _, c in sites[k]["launches"])
	S = len(keys)
	with open(out, "w") as f, open(out + ".sites.jsonl", "w") as g:
		for _ in range(n):
			kname, pc = keys[rng.randrange(S)]
			e = sites[(kname, pc)]
			n_p = sum(c for _, c in e["launches"])
			j = rng.randrange(n_p)
			for launch, c in e["launches"]:
				if j < c:
					break
				j -= c
			f.write("%s %d %d %r %r\n" % (kname, launch, j, rng.random(), rng.random()))
			g.write(json.dumps({"stratum": stratum, "group": GROUP[stratum], "kernel": kname, "target_pc": pc, "opcode": e["opcode"],
				"sites": S, "site_instances": n_p, "stratum_instances": total, "sampling_weight": S * n_p / total}) + "\n")
	return S, total


def census(path):
	prof = read_pcprofile(path)
	return {st: len(sites_of(prof, st)) for st in STRATA}


if __name__ == "__main__":
	if sys.argv[1] == "census":
		for p in sys.argv[2:]:
			print(p, json.dumps(census(p)))
	else:
		prof, stratum, n, seed, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
		S, N = make_list(read_pcprofile(prof), stratum, n, seed, out)
		print("%s: %d sites, %d instances -> %s" % (stratum, S, N, out))
