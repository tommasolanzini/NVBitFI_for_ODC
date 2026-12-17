#!/usr/bin/env python3
# Lightweight GPU coredump of a crashing run (docs/workloads-v2-design.md, S11).
#
# NOT USABLE IN FI (2026-11-29): with NVBit loaded the driver disables the coredump ("CUDA
# coredump is not supported with other developer tools"), and that message on stderr would
# change the outcome classification. Kept for runs without NVBit (beam, probes); the FI
# campaigns never set NVBITFI_COREDUMP (run_v2_full.py removes the variables).
#
# The CUDA driver writes a core when a kernel raises an exception. The lightweight core has
# no memory dumps (global, shared, local); it keeps the exception, the PCs and the registers
# of the faulting warp. Everything read here is also available under the beam, so it can feed
# features (built in ml/blackwell/build_dataset_v2.py; here only the raw quantities).
#
#   env(run_dir)            environment variables that enable the core for one run
#   collect(run_dir)        reads the core with cuda-gdb, returns a dict, deletes the core
#   coredump.py <core>      prints the dict (debugging)
#
# Quantities:
#   exception, exception_cat   cuda-gdb exception text; category, where "Warp Illegal
#                              Address" and "Warp Invalid Address Space" are one category
#                              (NVBit turns the second into the first, tests/coredump_probe)
#   errorpc, pc                PC of the faulting instruction and current PC (the memory
#                              exceptions are reported a few instructions late)
#   function, offset           symbol of errorpc and offset in it; None if errorpc is not in
#                              any function of the loaded modules (e.g. NVBit trampolines)
#   instr, opcode, access, space   faulting instruction, its opcode, load/store/atomic/other,
#                              global/shared/local/generic/constant
#   address, address_ok        address of the access rebuilt from the operand registers of
#                              the faulting lane; address_ok = 0 when an instruction between
#                              errorpc and pc writes one of those registers, or the operand
#                              form is not understood
#   lane                       lane of the faulting thread in its warp (not used as feature)

import glob, json, os, re, subprocess, sys

CUDA_GDB = os.environ.get("CUDA_GDB", "cuda-gdb")
TIMEOUT = 120

CATEGORY = [
	(r"Illegal Address|Invalid Address Space", "invalid_address"),
	(r"Misaligned", "misaligned"),
	(r"Out-of-range", "out_of_range"),
	(r"Illegal Instruction|Invalid PC|Illegal Instruction Parameter", "illegal_instruction"),
	(r"Stack Overflow", "stack_overflow"),
	(r"Assert", "assert"),
]


def env(run_dir):
	"""Variables for one run: lightweight core in run_dir, and skip_abort so that the process
	gets the CUDA error as without the core (same classification, same stderr)."""
	return {"CUDA_ENABLE_COREDUMP_ON_EXCEPTION": "1", "CUDA_ENABLE_LIGHTWEIGHT_COREDUMP": "1",
		"CUDA_COREDUMP_FILE": os.path.join(run_dir, "core.%p"),
		"CUDA_COREDUMP_GENERATION_FLAGS": "skip_abort,skip_nonrelocated_elf_images,skip_global_memory,skip_shared_memory,skip_local_memory"}


def category(exc):
	for pat, cat in CATEGORY:
		if exc and re.search(pat, exc):
			return cat
	return "other" if exc else None


def access_of(opcode):
	"""(access, space) of a SASS opcode."""
	op = opcode.split(".")[0]
	if op in ("ATOM", "ATOMG", "ATOMS", "RED", "REDG"):
		acc = "atomic"
	elif op.startswith("ST"):
		acc = "store"
	elif op.startswith("LD") or op in ("LDGSTS", "LDGDEPBAR"):
		acc = "load"
	else:
		return "other", None
	sp = {"LDG": "global", "STG": "global", "ATOMG": "global", "REDG": "global", "LDGSTS": "global",
		"LDS": "shared", "STS": "shared", "ATOMS": "shared", "LDSM": "shared",
		"LDL": "local", "STL": "local", "LDC": "constant", "ULDC": "constant"}.get(op, "generic")
	return acc, sp


RE_INSTR = re.compile(r"0x([0-9a-f]+)(?: <(.+?)\+(\d+)>)?:\s+(.*)$")
RE_MEMOP = re.compile(r"(?:desc\[\w+\])?\[([^\]]+)\]")


def parse_instr(line):
	m = RE_INSTR.search(line)
	if not m:
		return None
	text = m.group(4).strip()
	body = re.sub(r"^@!?U?P[T\d]+\s+", "", text)
	op = body.split()[0] if body else ""
	return {"pc": int(m.group(1), 16), "function": m.group(2), "offset": int(m.group(3)) if m.group(3) else None,
		"text": text, "opcode": op, "operands": body[len(op):].strip()}


def dest_regs(ins):
	"""Registers written by an instruction (first operand, with the .64 pair); conservative."""
	ops = ins["operands"].split(",")
	if not ops or not ins["opcode"] or ins["opcode"].split(".")[0].startswith(("ST", "RED", "BRA", "EXIT", "BAR", "BSYNC", "BSSY", "WARPSYNC", "NOP")):
		return set()
	m = re.match(r"\s*(U?R)(\d+)(\.64)?", ops[0])
	if not m:
		return set()
	n = int(m.group(2))
	w = 4 if ins["opcode"].endswith(".128") else 2 if (m.group(3) or ".64" in ins["opcode"]) else 1
	return {"%s%d" % (m.group(1), n + i) for i in range(w)}


def address(ins, regs):
	"""Address of the memory operand from the register values; (address, regs used) or None."""
	m = RE_MEMOP.search(ins["operands"])
	if not m:
		return None
	total, used = 0, set()
	for term in re.findall(r"[+-]?[^+-]+", m.group(1).replace(" ", "")):
		sign = -1 if term.startswith("-") else 1
		t = term.lstrip("+-")
		r = re.match(r"(U?R)(\d+|Z)(\.64|\.U32|\.X4|\.X8|\.X16)?$", t)
		if r:
			if r.group(2) == "Z":
				continue
			name = "%s%s" % (r.group(1), r.group(2))
			wide = r.group(3) == ".64" or (r.group(1) == "UR" and ins["opcode"].split(".")[0] in ("LDG", "STG", "ATOMG", "REDG", "LD", "ST", "ATOM", "RED"))
			if name not in regs:
				return None
			v = regs[name]
			used.add(name)
			if wide:
				hi = "%s%d" % (r.group(1), int(r.group(2)) + 1)
				if hi not in regs:
					return None
				v |= regs[hi] << 32
				used.add(hi)
			total += sign * v
		elif re.match(r"0x[0-9a-f]+$|\d+$", t):
			total += sign * int(t, 0)
		else:
			return None
	return total & ((1 << 64) - 1), used


def read_core(core):
	cmds = ["echo @@P\\n", "p/x $pc", "p/x $errorpc", "echo @@E\\n", "x/i $errorpc", "echo @@R\\n", "info registers"]
	args = [CUDA_GDB, "-nx", "-batch", "-ex", "target cudacore " + core]
	for c in cmds:
		args += ["-ex", c]
	r = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, timeout=TIMEOUT)
	return r.stdout


def parse(out, core=None):
	d = {"exception": None}
	m = re.search(r"CUDA Exception: (.+)", out)
	if m:
		d["exception"] = m.group(1).strip()
	d["exception_cat"] = category(d["exception"])
	m = re.search(r"lane (\d+)\]", out)
	d["lane"] = int(m.group(1)) if m else None
	pcs = re.findall(r"\$\d+ = (0x[0-9a-f]+)", out.split("@@P", 1)[-1].split("@@E", 1)[0])
	if len(pcs) < 2:
		return d
	d["pc"], d["errorpc"] = int(pcs[0], 16), int(pcs[1], 16)
	ins = None
	for line in out.split("@@E", 1)[-1].split("@@R", 1)[0].splitlines():
		ins = ins or parse_instr(line)
	regs = {}
	for name, val in re.findall(r"^(U?R\d+|U?P\d+)\s+(0x[0-9a-f]+)", out.split("@@R", 1)[-1], re.M):
		regs[name] = int(val, 16)
	if not ins:
		return d
	acc, sp = access_of(ins["opcode"])
	d.update({"function": ins["function"], "offset": ins["offset"], "instr": ins["text"], "opcode": ins["opcode"],
		"access": acc, "space": sp, "address": None, "address_ok": 0})
	a = address(ins, regs) if acc != "other" else None
	if a:
		d["address"] = a[0]
		d["address_ok"] = 1
		n = (d["pc"] - d["errorpc"]) // 16
		if 0 < n <= 64 and core:
			# instructions issued after the faulting one: do they overwrite the address registers?
			r = subprocess.run([CUDA_GDB, "-nx", "-batch", "-ex", "target cudacore " + core, "-ex", "x/%di $errorpc+16" % n],
				stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, timeout=TIMEOUT)
			later = [x for x in map(parse_instr, r.stdout.splitlines()) if x and x["pc"] < d["pc"]]
			if any(dest_regs(x) & a[1] for x in later):
				d["address_ok"] = 0
		elif n > 64:
			d["address_ok"] = 0
	return d


def collect(run_dir, keep=False):
	"""The core of the run (None if no core), parsed; the core file is deleted unless keep."""
	cores = sorted(glob.glob(os.path.join(run_dir, "core.*")))
	if not cores:
		return None
	core = cores[0]
	try:
		d = parse(read_core(core), core)
	except subprocess.TimeoutExpired:
		d = {"exception": None, "error": "cuda-gdb timeout"}
	d["core_bytes"] = os.path.getsize(core)
	d["cores"] = len(cores)
	if not keep:
		for c in cores:
			os.remove(c)
	return d


if __name__ == "__main__":
	print(json.dumps(parse(read_core(sys.argv[1]), sys.argv[1]), indent=1))
