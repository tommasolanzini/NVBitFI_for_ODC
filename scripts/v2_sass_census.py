#!/usr/bin/env python3
# Static census of the v2 workloads from cuobjdump SASS, no GPU: static sites per class,
# kernels named fi_* (harness) excluded. A first check before the profiler census (P1),
# which is the reference (it uses the same destination analysis as the injector).
#
#   python3 scripts/v2_sass_census.py [workload ...]
import collections, os, re, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ml"))
import labels

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
V2 = ["gemm_smem", "gemm_tc", "cnn_v2", "attention", "spmv", "stencil2d", "reduce"]
MEM = re.compile(r"^(LDG|STG|LDS|STS|LD|ST|ATOM|ATOMG|ATOMS|RED|LDGSTS|LDSM)$")
NODEST = re.compile(r"^(ST|STG|STS|STL|RED|BRA|BAR|EXIT|RET|CALL|BSYNC|BSSY|NOP|WARPSYNC|DEPBAR|LDGDEPBAR|MEMBAR|ERRBAR|YIELD|ENDCOLLECTIVE|LDGSTS|BPT|JMP|BREAK|CCTL|FENCE|NANOSLEEP)$")
LINE = re.compile(r"/\*([0-9a-f]{4,})\*/\s+(@!?U?P[T0-9]+\s+)?([A-Z0-9_.]+)\s*([^;]*);")


def census(app):
	path = "%s/test-apps/%s/%s" % (ROOT, app, app)
	sass = subprocess.run(["cuobjdump", "-sass", path], stdout=subprocess.PIPE, universal_newlines=True).stdout
	sites = collections.defaultdict(set)
	unmapped = collections.Counter()
	kernel = None
	for line in sass.splitlines():
		m = re.match(r"\s+Function : (\S+)", line)
		if m:
			kernel = m.group(1)
			continue
		m = LINE.search(line)
		if not m or kernel is None or kernel.startswith("_Z") and "fi_" in kernel[:12]:
			continue
		pc, op, args = int(m.group(1), 16), m.group(3), m.group(4)
		base = op.split(".")[0]
		key = (kernel, pc)
		if MEM.match(base) and "[" in args:
			sites["addr"].add(key)
		if NODEST.match(base):
			continue
		dest = args.split(",")[0].strip()
		if dest.startswith("UP") and dest != "UPT":
			sites["up"].add(key)
		elif dest.startswith("UR") and dest != "URZ":
			sites["ur"].add(key)
		elif re.match(r"^!?P[0-6]$", dest):
			sites["pr"].add(key)
		elif re.match(r"^R\d+", dest):
			c = labels.OPCODE.get(base)
			if c:
				sites[c].add(key)
			else:
				unmapped[base] += 1
	return {c: len(v) for c, v in sites.items()}, unmapped


if __name__ == "__main__":
	apps = sys.argv[1:] or V2
	classes = ["fp32", "fp64", "fp16", "tc", "sfu", "int", "move", "ld_data", "ld_const", "pr", "ur", "up", "addr"]
	print("%-10s" % "class" + "".join("%11s" % a[:10] for a in apps))
	res = {a: census(a) for a in apps}
	for c in classes:
		print("%-10s" % c + "".join("%11d" % res[a][0].get(c, 0) for a in apps))
	for a in apps:
		if res[a][1]:
			print("unmapped", a, dict(res[a][1]))
