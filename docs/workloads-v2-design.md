# Workloads v2 and observable signatures: design for the Orin campaign

Status: design only, 2026-11-25. No code yet. Written for review.

Sources of the requirements: `ml/blackwell/reports/baseline-2026-11-24.md` (Orin requirements 1-14),
`ml/blackwell/reports/xid-features-2026-11-25.md`, `ml/blackwell/reports/quantify-2026-11-25.md`,
`ml/blackwell/reports/quantify-v2-2026-11-25.md` (requirements 15-19).

Notation: "class" = stage-1 label of `ml/label_map.yaml` (fp32, fp64, fp16, tc, sfu, int, move,
ld_data, ld_const, pr, ur, up, addr, mem_global, mem_shared). "Cell" = (workload, class) or
(workload, class, outcome). "Site" = static location: binary|kernel|pc for registers,
binary|structure|buffer|line for memory. Statements marked **(verify)** are not checked on the
target hardware yet and are items of the bring-up plan (section 9).

## 1. Goals

| Goal | Source | Status today (Blackwell, v1 workloads) |
|---|---|---|
| Every class in >= 2 workloads | baseline, LOWO | fp64 0 workloads, fp16 1 (HFMA2 in sfu_math only), sfu 1, tc 1, up 2 with 1-3 sites, mem_shared 1 |
| 5-10 static sites per class and outcome | quantify-v2 req. 18 | pr of shm_stencil 1 site (1000 runs), ur of ptr_chase SDC 1, pr of gemm crash 1, up of cnn 1 |
| ~150 visible runs per class and outcome | quantify-v2 req. 15 | many crash cells below 20 rows (ld_const, move, up) |
| Liveness weight for every run | quantify-v2 req. 19 | missing for memory runs and 85% of addr runs |
| Observable signatures identical in FI and beam | all reports | output, exit code, CUDA error, dmesg only |
| Realistic for an orbital data center (ODC) | thesis | v1 workloads are micro-kernels (sfu_math, ptr_chase, shm_stencil) |

The main confusions to attack (from the reports):
- **C1 int <-> addr on crashes**: int -> addr 0.95 in shm_stencil, 0.71 in ptr_chase, 0.30/0.52 in gemm.
- **C2 everything -> mem_shared** in shm_stencil SDC: 0.60-0.96 from every class.
- **C3 pr <-> tc / addr** in gemm and ptr_chase SDC: pr -> tc 0.71, pr -> addr 0.88.
- **C4 memory vs logic**: mem_global vs ld_data / fp32 / int: cnn SDC 0.31-0.38, ptr_chase.
- **C5 datapath classes among themselves**: fp32 -> tc, fp32 -> sfu, int <-> move <-> ld_const. This
  one is less urgent: it stays inside the a-priori "datapath" group.

## 2. Workload set

### 2.1 Evaluation of the proposal

| Proposed | Keep? | Why |
|---|---|---|
| GEMM tiled in shared memory (fp32, LDS/STS) | **yes** | Core of every dense workload. It gives mem_shared and up (uniform tile loop) a second workload, and pr from bounds checks with several sites. |
| GEMM on Tensor Cores | **yes, as fp16 GEMM with an fp16 epilogue** | tc and fp16 in a second workload (alpha·AB + beta·C in half: HFMA2/HADD2). Staging through shared memory with cp.async (LDGSTS, the Ampere asynchronous copy from global to shared) adds mem_shared without register traffic. |
| CNN: conv as implicit GEMM on Tensor Cores + softmax / rsqrt | **yes** | Realistic (on-board inference). tc, fp16 activations, sfu (exp in softmax, rsqrt in a normalization layer), ld_const (bias and normalization parameters in `__constant__`, i.e. data read through LDC). |
| Attention block (QK^T on TC, softmax, shared) | **yes** | Transformer inference is the ODC workload par excellence. It gives tc, fp16, sfu, move (SHFL warp shuffles of the row max and sum), pr (causal mask, several sites) and up. |
| SpMV or ptr_chase | **SpMV (CSR, fp64 values) on Orin; ptr_chase only for continuity on Blackwell** | SpMV is realistic (graph and physics codes) and has indirect addressing through the column indices (int/addr/ld_data crash paths). It also gives fp64 a first workload. ptr_chase stays as a v1 continuity cell, not in the Orin set: its 4 MiB node array decides alone the physical weights (98% mem_global). |
| Stencil | **yes, 2D with halo in shared memory, coefficients in `__constant__`** | Replaces shm_stencil. Several CTAs per row and a 2D tile spread pr over 6-10 sites (bounds, halo, ping-pong loop) instead of one. |
| Reduction (shuffle, predicates, uniform) | **yes, fp64 + fp32, deterministic** | fp64 in a second workload, move (SHFL, VOTE), up (uniform loop over the grid stride), pr. No floating-point atomics (they are not bit-exact): a tree in two kernels. |

**Added.** None mandatory. Optional **W8, on-board image preprocessing**: debayer, then int16 -> fp16
conversion, then a 2D DCT. It is the typical first stage of a satellite payload. It would give
conversions (F2F, I2F: move) and fp16 a third workload. Add it only if the pilot shows move or fp16
short of sites.

**Dropped from the Orin set:**
- sfu_math: synthetic; sfu now comes from W3 and W4.
- shm_stencil: replaced by W6.
- ptr_chase: Blackwell only.
- gemm/cnn v1: replaced by W1-W3.

The v1 data stay as the Blackwell training set.

### 2.2 The seven workloads

Sizes are chosen so that one pass takes about 1-10 ms of GPU time without the tool on Orin, and the
whole process stays under ~2 s without the tool. Everything is bit-exact (section 5.3).

| ID | Workload | Kernels (static) | Main classes (expected sites) |
|---|---|---|---|
| W1 | `gemm_smem`: C = A·B fp32, 64x64 tiles in shared memory, 4x4 register blocking, N = 512 (and N = 500 to exercise the remainder paths) | 2 (main tile kernel, remainder kernel) | fp32 (16 FFMA sites), ld_data (LDS x8, LDG x4), mem_shared, int (index math), pr (bounds x4, loop), ur/up (tile loop with a runtime K), addr, mem_global, ld_const (parameters) |
| W2 | `gemm_tc`: D = alpha·A·B + beta·C, fp16 in, fp32 accumulate, fp16 out; mma.sync m16n8k16 (Tensor Core matrix multiply-accumulate), cp.async staging, double buffering, N = 512 | 1 + epilogue kernel | tc (HMMA sites per k-step), fp16 (HFMA2/HADD2 epilogue, F2FP packing: move), mem_shared (LDSM), ur/up (k loop), pr (cp.async predicates), addr, mem_global |
| W3 | `cnn_v2`: 3 conv layers as implicit GEMM on TC (fp16), BatchNorm folded into `__constant__` scale/bias, ReLU, maxpool, layer norm (rsqrt), FC, softmax (exp), batch 32, 32x32x3 | 9 | tc, fp16, fp32, sfu (rsqrt, exp, rcp), ld_const (scale/bias in LDC), mem_shared (conv tiles), int (im2col indexing), pr, ur, up, addr, mem_global |
| W4 | `attention`: one multi-head attention block, seq 256, d = 64, 4 heads, fp16; QK^T on TC, causal mask, softmax with row max/sum by SHFL, P·V on TC (flash-attention style tiling, a running max) | 3 (QKV projection on TC, attention, output projection) | tc, fp16, fp32, sfu (exp), move (SHFL, VOTE), pr (mask, several sites), mem_shared, up, ur, addr, mem_global |
| W5 | `spmv`: y = A·x, CSR, fp64 values, 64k rows, power-law row lengths (graph-like); a scalar kernel (one thread per row) and a vector kernel (one warp per row, SHFL reduction); 4 iterations of y -> x (power method, normalised) | 3 | fp64 (DFMA), int (row_ptr, col_idx arithmetic), ld_data (indirect LDG), addr (indirect: crash path like ptr_chase, but realistic), move (SHFL), pr, ur, mem_global (col_idx and values: 1-2 MB) |
| W6 | `stencil2d`: 5-point / 9-point Jacobi, 512x512 fp32, 32x8 tiles with halo in shared memory, coefficients in `__constant__`, 8 ping-pong iterations | 2 (interior, boundary) | fp32, ld_data (LDS), ld_const (coefficients), mem_shared, pr (halo/boundary, 6-10 sites), int, ur/up (iteration loop), addr, mem_global |
| W7 | `reduce`: sum, sum of squares and max over 4 M elements, fp64 accumulation of fp32 data, grid-stride loop, warp SHFL, a second pass over the block partials (deterministic order) | 2 | fp64 (DADD), fp32, move (SHFL, VOTE), pr, up (grid-stride uniform loop), ur, int, ld_data, addr, mem_global, mem_shared (block partials) |

**Coverage of the classes** (workloads with at least 5 expected static sites; **(verify)** on sm_87
SASS before the pilot):

| Class | Workloads | n |
|---|---|---|
| fp32 | W1, W3, W4, W6, W7 | 5 |
| fp64 | W5, W7 | 2 |
| fp16 | W2, W3, W4 | 3 |
| tc | W2, W3, W4 | 3 |
| sfu | W3, W4 | 2 |
| int | all | 7 |
| move | W2 (F2FP), W4, W5, W7 (SHFL) | 4 |
| ld_data | all | 7 |
| ld_const | W3, W6 (`__constant__` data), all (parameters) | 7 |
| pr | all | 7 |
| ur | all | 7 |
| up | W1, W2, W3, W4, W6, W7 (uniform loops; the compiler decides) | 6 **(verify)** |
| addr | all | 7 |
| mem_global | all | 7 |
| mem_shared | W1, W2, W3, W4, W6, W7 | 6 |

**Risk: up.** Uniform predicates are written only when the compiler puts the loop control on the
uniform datapath (UISETP with a UP destination). That happened on 1-3 sites in v1. Mitigation:
- loops with runtime bounds that are the same for the whole CTA (kernel parameters);
- a static count of UP-writing instructions per kernel in the first build (`cuobjdump -sass`), before
  writing the rest;
- if a workload has fewer than 5 sites, restructure that loop.

**Risk: sites of fp64 on Orin.** fp64 throughput is low on Ampere integrated GPUs, but W5 and W7 are
memory-bound, so the time cost is small.

## 3. Observable signatures

Every signature must be produced by the **workload or the run driver**, never by the injector. That
way the beam run produces exactly the same data. The injector only adds the injection record, which
stays a label source and is never a feature.

### 3.1 Summary

| # | Signature | Layer | Features | Confusions attacked | Duration overhead (est.) | Exposure overhead (est.) | Golden / DUMMY |
|---|---|---|---|---|---|---|---|
| S1 | Output pre-filled with a sentinel | host | unwritten elements: count, pattern (rows, tiles, warps) | C1 (lost or moved stores), C3 (skipped threads via pr), crash partial output | 1 memset per output, < 1% | none | golden unchanged (all elements written) |
| S2 | Checksum of inputs and weights at the end of the run | host | which input buffers changed, how many words, bits per word | C4 (memory vs logic), C1 (stores landing in inputs) | CRC on the CPU after the run, outside the GPU window | none on the GPU | deterministic; DUMMY: all equal |
| S3 | Canaries before and after every buffer | host + allocation layer | which canaries changed, offset from the buffer, before vs after | C1 (small address offsets), C4 (canary hit = pure memory upset) | memset + check, < 1% | + 2 x 256 B per buffer (counted as mem_global bits) | golden: canary intact |
| S4 | cudaEvent per kernel | host | last kernel completed, duration ratio per kernel vs golden (**use only as categorical, see 3.2**) | C3 (loop count), crash kernel | ~1 us per event | none | timing not bit-exact: excluded from the golden compare |
| S5 | Output of every kernel kept and compared | host | first wrong kernel, spatial pattern per stage, propagation depth | C4, C5, C1 | no sync: buffers kept alive until the end | + intermediate buffers alive for the whole pass | golden per stage |
| S6 | Base and size of every allocation logged | host | maps the fault address of an MMU fault to a buffer; replaces the golden profile of `xid_features.py` | C1, C4 on crashes | negligible | none | none |
| S7 | Re-execution after an SDC: same inputs, then inputs reloaded | driver / workload | persistent in device memory, persistent after reload, transient | C4 (strongest), C1 (wrong stores into persistent buffers), SEFI in the beam | only after an SDC: +1-2 passes | the extra passes are exposed too (beam) | DUMMY: never triggered |
| S8 | Full dmesg text | driver | all nvgpu / Xid fields | crash classes | none | none | DUMMY: empty |
| S9 | Iteration counter per thread in a separate buffer | kernel | threads with a wrong count, by how much, pattern (thread, warp, CTA) | C3 (pr), C1 (int in loop control vs addr), up/ur (whole warp) | +1 IADD per iteration, +1 STG per thread, +1 register: about 1-3% | + 4 B per thread | deterministic, bit-exact |
| S10 | ABFT checksums for GEMM and conv | kernel + host | row/column syndromes, consistency of output vs **actual** inputs | C4 (input corrupted in memory: ABFT consistent but output wrong), C5 (tc vs ld_data: element vs row/column) | about 2/N more MACs + 2 vectors, < 1% at N = 512 | + 2 N words | deterministic if the summation order is fixed; the decision uses a tolerance |
| S11 | Lightweight CUDA coredump (optional) | driver | exception type, faulting PC, SM/warp/lane | C1, crashes | only on crashes | none | **not available under NVBit (3.3): dropped** |

### 3.2 Details

**S1, sentinel.** Fill each output with a value that a correct run never produces, e.g. the NaN
payload `0x7FBADBAD` (fp32) or `0x7E5A` (fp16 NaN with payload). The value must not be a result of
fp arithmetic: NaN produced by hardware is the canonical quiet NaN `0x7FFFFFFF`/`0x7FC00000`.
- *Features*:
  - share of unwritten elements;
  - their spatial pattern, reusing `f_bbox_*` on the unwritten mask;
  - "written but wrong" vs "not written".
- *C1*: a store with a corrupted address leaves the sentinel at the intended element and corrupts
  another. Together with S3 this is the signature of addr. A corrupted int value usually writes the
  right element with a wrong value.
- *C3*: a predicate that disables a store leaves the sentinel; a tc fault writes a wrong value.

**S2, input/weight checksums.** The host keeps a copy of every input and weight buffer. At the end
(and after each pass, S7), it reads the device buffers and compares them: CRC32 per 4 KiB block, plus
the exact diff of the changed blocks.
- *Features*:
  - changed buffers (one-hot by role: input, weights, constants);
  - number of words changed;
  - Hamming weight per word (1 = single-bit upset in memory, many = store of a wrong value).
- *C4*: a memory upset in an input is the only way an input changes without a store. A register
  fault can change an input only through a misdirected store (addr), with a full-word pattern instead
  of a single bit.
- On Orin the CPU reads the same DRAM: no copy is needed, only a synchronization.

**S3, canaries.** Every allocation goes through a harness allocator: [256 B canary][buffer][256 B
canary], with a pattern that depends on the buffer id. The allocator logs base and size (S6).
- *Features*:
  - canary changed: before or after the buffer, distance from the buffer edge;
  - bits changed (1 bit = memory upset in the canary itself; whole words = an out-of-bounds store).
- *C1*: a flip of a low address bit (k < 8) in a store lands in the canary of the same buffer.
  int faults rarely produce out-of-bounds stores.
- Physical note: canaries are DRAM bits exposed to the beam. They are a small built-in "memory upset
  sensor", and they must be counted in the physical weights of mem_global.
- Effect on `xid_features.py`: the layout changes, so the offsets in the golden profile become
  wrong. S6 replaces them anyway.

**S4, events per kernel.** One `cudaEventRecord` before and after each launch. They are read at the
end of the pass, with no synchronization in between.
- *Use only as categorical features in v2*:
  - index of the last kernel completed before a crash or hang;
  - duration out of the golden band (more than ±50%), yes or no.
- *Caveat*: under NVBit the kernel durations are dominated by the instrumentation, and differ from
  the beam (no tool) by a factor of 10-1000. The runtime ratio was removed from the stage-1 features
  for this reason. A ratio "duration of kernel k / duration of the golden run under the same
  conditions" is comparable only if the instrumentation overhead does not depend on the fault.
  Check this in the pilot (section 7, cell P6) before using it as a number.

**S5, per-kernel outputs.** Intermediate buffers are no longer freed between kernels. They are
allocated once and read at the end. Golden values per stage come from the golden run.
- *Features*:
  - first wrong stage;
  - number of wrong stages;
  - wrong elements per stage;
  - growth factor of the wrong elements (propagation).
- *C4*: a memory upset in the input of stage k appears first at stage k, in the elements that read
  that word. A register fault appears in the stage where it happened.
- *C5*: the pattern in the first wrong stage is cleaner than at the final output (fewer layers of
  mixing).
- *Exposure*: in cnn v1 the intermediates were freed. Keeping them alive adds their bits for the
  whole pass. This is part of the workload definition, the same in FI and beam, and is counted in
  the physical weights.
- **No host sync between kernels.** Otherwise the GPU idles between kernels and the exposure of the
  data between kernels grows a lot (mode a holds 83-99.8% of the bits x time of global memory on v1).

**S6, allocation log.** Base and size of every allocation, from the harness allocator, written to the
run directory before the first kernel.
- It answers Orin requirements 11-12 (the base logged at every run).
- It makes the `low23_in_buf` / `bit_to_buf` / `end_of_block` features exact, with no golden profile
  and no 8 MiB assumption.

**S7, re-execution after an SDC.** The workload itself runs a pass, compares the outputs with the
golden (loaded at start), and if they differ:
- pass 2 runs on the same device buffers (no upload);
- if pass 2 also differs, pass 3 reloads inputs, weights and `__constant__` data from the host copy.

Each pass has its own S1-S5 and S9-S10 data. Outcomes:

| Pass 1 | Pass 2 | Pass 3 | Meaning |
|---|---|---|---|
| SDC | correct | - | transient: register file, datapath, pipeline, or a memory word overwritten in pass 1 |
| SDC | same SDC | correct | persistent in device memory: input, weights, `__constant__`, or a store landed in a persistent buffer |
| SDC | SDC | SDC | persistent beyond the data: code, driver state, permanent or semi-permanent fault (SEFI). Only in the beam; in FI it would point to a harness bug |

- *C4*: the strongest discriminator available. mem_global in inputs or weights is persistent;
  ld_data / fp32 / int are transient. The exception is an addr store into a persistent buffer, which
  becomes persistent too, but then S2 shows a whole-word change, not one bit.
- After a crash the CUDA context is dead, so in-process re-execution is impossible. The driver
  starts a new process with the same inputs ("recovery run"). It runs without the tool in FI too, to
  save time. In the beam it is the indicator of a GPU that did not recover.
- *Beam*: the extra passes are exposed too. At the planned flux the probability of a second upset in
  the 1-2 extra passes must be kept below ~1% (a constraint on the flux, see 9.4).

**S8, dmesg.** Keep the whole text of the delta, as now. On Orin the messages come from nvgpu, not
from the "NVRM: Xid" logger of the dGPU driver, so the parser changes (section 8).

**S9, iteration counters.** Every thread counts the iterations of its main loop(s) and stores the
count in a separate buffer at the end (one 32-bit word per thread per loop nest). Golden counts are
deterministic.
- *Features*:
  - share of threads with a wrong count;
  - sign and size of the difference;
  - pattern: 1 thread, a whole warp (ur/up), a whole CTA;
  - count missing (thread never reached the end: crash or hang).
- *C3*: pr flips that change the loop control change the count; tc and fp32 never do.
- *C1*: an int flip in a loop variable changes the count of one thread. An addr flip usually leaves
  the count right and crashes or moves a store.
- *Cost*: +1 register, +1 IADD per iteration, +1 STG per thread. The counter instructions are
  injectable too (they exist in the beam). Their PCs are tagged in the build (a `harness` list per
  binary), so the labels can say "int, harness" and the analysis can drop them if needed.

**S10, ABFT** (algorithm-based fault tolerance: row and column checksums carried through the matrix
product). For W1, W2 and the conv layers of W3:
- the host appends a column checksum to A and a row checksum to B;
- the kernel computes the extra row and column of C (W2: in fp32 accumulators);
- the host checks C against the checksums computed by the GPU, and the checksums of the actual
  device inputs against the golden inputs.

| Output vs golden | ABFT consistency | Meaning |
|---|---|---|
| wrong | consistent | the inputs read were wrong, i.e. memory (C4) |
| wrong | inconsistent in one row and one column | single element (tc, fp32 accumulate) |
| wrong | inconsistent in a whole row or column | a corrupted load of A or B (ld_data, mem_shared tile) |

- The fp tolerance is set from the golden residual. It is deterministic, because the summation order
  is fixed.

### 3.3 Optional S11: lightweight coredump

- CUDA can write a GPU core dump on an exception (`CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1`). Newer CUDA
  versions also have a lightweight mode, which keeps only the exception, PC and thread coordinates.
- **Unknowns, to check in this order:**
  1. Is the lightweight mode available in CUDA 11.4?
  2. Is coredump on exception supported on the Orin (Tegra) driver?
  3. Does it work together with NVBit? NVBit replaces the code of instrumented kernels, so the
     faulting PC in FI points into instrumented code. It would have to be mapped back to the
     original PC (NVBit keeps the original instructions, so a table is possible). In the beam the PC
     is the original one.
  4. Writing the dump takes time and disk. Only on crashes.
- If 1-3 hold, the faulting PC of a crash is an observable signature (the same instruction in FI and
  beam), so it is allowed as a feature.
- Decision: test on Blackwell (CUDA 12.9) in the pilot (P7). Keep it out of the Orin plan unless the
  board passes 1-3.
- **Result (2026-11-29): 3 fails.** With NVBit loaded (`LD_PRELOAD` of any NVBit tool) the driver
  disables the coredump ("CUDA coredump is not supported with other developer tools"). S11 is
  dropped: no coredump feature, and the coredump stays off in FI campaigns (the driver message on
  stderr would change the outcome classification). See ml/blackwell/reports/pilot-v2-2026-11-27.md, P7.

## 4. Changes to the injector and tools

| # | Change | Where | Notes |
|---|---|---|---|
| T1 | **Injection only in pass 1** | injector, mem_injector, profiler | The workload launches an empty marker kernel `fi_pass_end` after pass 1. The tools recognise it by name in `nvbit_at_cuda_event`. From then on they disable instrumentation (`nvbit_enable_instrumented(ctx, f, false)` on every function), so passes 2-3 also run at native speed. The profiler counts only pass 1. DUMMY gate: counts == pass-1 profile. |
| T2 | **mem mode b only in pass 1** | `mem_plan.py`, mem_injector | Timeline and targets limited to the kernels before the marker. Mode a: targets between the kernels of pass 1 only (an upset during pass 2/3 is not a pass-1 fault). |
| T3 | **mem_plan with canaries and bases** | `mem_plan.py`, workload allocator | The plan reads the allocation log (S6) instead of the h2d/d2h profile. Canaries are targets with their real size (they are physical bits), with flag `canary`. Harness buffers (counters, checksum vectors, kept intermediates) are targets too, with their role. |
| T4 | **Selection by label class** | `common/arch.h`, injector, `generate_injection_list.py` | Today int, move and ld_const can be reached only through `gp`, where they are a by-product. New groups from the `opcode_classes` lists of `label_map.yaml` (int, move, ldc, ld_data), so that each class gets its ~150 runs per outcome without oversampling the others. |
| T5 | **Site-stratified selection** | injector list generation | Choose a static site first (uniform over the sites of the class), then a dynamic instance of that site. This gives 5-10 sites per class even when one site dominates the dynamic count (pr of shm_stencil). Each run keeps its inclusion probability, so rates are re-weighted to per-instance or to liveness. |
| T6 | **Liveness for every run** | `liveness/`, `mem_plan.py` | Registers: as now, plus the address registers of groups 13/14 (live time of the source register from its producer to the use). Memory: live window of the target word (from the last write before the flip to the next read), which `mem_plan.py` already computes for the Masked subclasses. Written into `runs.csv` for every run. |
| T7 | **rf_allocation, kernel durations, liveness redone** | `scripts/run_ncu.py`, `run_liveness.py`, `rf_allocation.md` | New kernels, and the counters change the register count. On Orin, ncu for L4T **(verify version for CUDA 11.4)**. |
| T8 | **Driver: passes, recovery run, outcome** | `run_one_injection.py` | New fields per pass: wrong/correct, S1-S5, S9-S10. Persistence class (S7). Recovery run after a crash, without the tool. Timeout = (1 + passes) x golden x margin. |
| T9 | **Harness PC tags** | workload build | List of the PCs of harness instructions (counters, ABFT extra row/column) per binary, from `cuobjdump`, for the labels. |
| T10 | **Signature features** | `ml/blackwell/build_dataset.py` | New f_ groups: sentinel, input checksum, canary, per-stage, counters, ABFT, persistence, last kernel. Plus nvgpu parsing (section 8). |

T1 is the only change that touches the selection logic. All gates of v1 must pass again after it
(`make -C tests check`, DUMMY=1 and DUMMY=2 gates).

## 5. Effect on golden, determinism and the DUMMY gate

### 5.1 Golden

- The golden of each workload becomes a directory: final outputs, per-stage outputs, iteration
  counts, input CRCs, ABFT checksums, canary patterns, allocation sizes (bases change per process,
  not part of the golden).
- Timing (S4) is stored with the golden as a band (min-max of 10 runs), not as an exact value.

### 5.2 DUMMY gate (DUMMY=1 no write, DUMMY=2 write back the same value)

A run passes the gate if:
- the final and per-stage outputs, counters, input CRCs, canaries and ABFT checks are equal to the
  golden;
- pass 2 is not triggered;
- dmesg is empty;
- the pass-1 counts are equal to the profile;
- passes 2-3, when forced, show zero instrumented instructions.

This extends the current gate. It also proves that T1 does not inject or count after the marker.

### 5.3 Bit-exactness rules for the v2 code

- No floating-point atomics. Use reductions in a fixed order: warp SHFL tree, then a second kernel
  over the block partials.
- Fixed launch configuration; no dependence on the number of SMs (the grid-stride loop uses a fixed
  grid, not `multiProcessorCount`). This keeps the same output on Blackwell (20 SMs) and Orin.
- Tensor Core results are deterministic for a fixed tile order. Check with 10 runs, without the tool
  and with DUMMY.
- Fast intrinsics (`__expf`, `rsqrtf`) are deterministic. The golden is computed by the same binary on
  the same GPU: the Blackwell and Orin goldens differ, and each campaign uses its own.

## 6. Overhead summary (estimates, to be measured in pilot cell P6)

| Item | GPU time per pass | Wall time per run under FI | Exposure (bits x time) |
|---|---|---|---|
| S1, S3 memsets | < 1% | negligible | + canaries (2 x 256 B per buffer) |
| S2 CRCs | 0 (CPU, after the pass) | + 10-50 ms (MB of inputs on the CPU) | 0 |
| S4 events | ~1 us per kernel | negligible | 0 |
| S5 intermediates kept | 0 | + copies at the end, 1-10 ms | + intermediate buffers alive for the whole pass (W3: about +40% of the global memory bits) |
| S9 counters | +1-3% | negligible | + 4 B per thread per loop nest |
| S10 ABFT | < 1% | negligible | + 2N words per GEMM |
| S7 passes 2-3 | x2-3, only on SDC runs | + 0.1-0.5 s on SDC runs (native speed after the marker) | extra passes are exposed (beam) |
| T1 marker | 0 | saves the instrumented time of passes 2-3 | 0 |

The NVBit start-up cost dominates the run time under FI, as on Blackwell: a floor of 0.53 s per run
on v1, against kernel times of a few us.

## 7. Pilot on Blackwell (sm_120, CUDA 12.9)

Goal: validate the workloads, the signatures and T1-T6 before porting to Orin, and check that the
signatures separate C1-C4. Code first: the workloads build for sm_120 and sm_87 from the same source.

| Cell | Content | Runs | Est. time per run | GPU time |
|---|---|---|---|---|
| P0 | Golden determinism: 10 runs per workload without the tool, 10 with DUMMY=1 | 140 | 0.5-1 s | 0.1 h |
| P1 | Static census: sites per class per workload (SASS + profiler); stop if a class is under 5 sites | 7 profiles | - | 0.1 h |
| P2 | Gates DUMMY=1 and DUMMY=2, 50 per group (8 groups) x 7 workloads, passes forced | 5600 | 0.7 s | 1.1 h |
| P3 | Single bit, 100 runs per (workload, register class), class groups (T4), site-stratified (T5) | ~6600 (66 cells) | 0.8 s | 1.5 h |
| P4 | Memory: global a/b 200 each x 7, shared u/s 200 each x 6 | 5200 | 1.5 s | 2.2 h |
| P5 | Targeted signature checks: 50 flips in inputs (S2, S7 persistent), 50 in canaries (S3), 50 low-bit address flips on stores (S1, S3), 50 pr on loop control (S9), 50 tc in GEMM (S10) per relevant workload | ~1500 | 1 s | 0.4 h |
| P6 | Overheads: no tool, with and without signatures (10 runs each); ncu durations; S4 ratio under DUMMY vs no tool | ~300 + ncu | - | 0.5 h |
| P7 | S11 feasibility: coredump with and without NVBit on 20 forced crashes | 40 | 2-5 s | 0.1 h |
| P8 | Liveness (T6) and rf_allocation (T7) for the 7 workloads | 7 + ncu | - | 0.5 h |
| **Total** | | **~19 500** | | **~6.5 h GPU** (one night) |

**Success criteria:**
- P0, P2: 100% bit-exact and Masked.
- P1: every class in >= 2 workloads with >= 5 sites.
- P5: each signature fires in > 90% of its targeted runs.
- Stage-1 retrained on the P3 + P4 data:
  - crash macro-F1 above the v1 value of A+xid (0.27);
  - smaller C1 and C4 confusions.
- Quantification rerun (quantify-v2 protocol): mean EM TV below the v1 0.158 (run split) and 0.274
  (site split).

Development before the pilot (no GPU): workloads, allocator and harness, T1-T10. Estimate 2-3
weeks.

## 8. Orin compatibility

| Item | Orin (target) | Impact | Action |
|---|---|---|---|
| GPU architecture | Ampere, sm_87, integrated; 14 or 16 SMs depending on the module **(verify on the board)** | New SASS: opcode table in `common/arch.h`, `dests.h` | `cuobjdump -sass` of the 7 workloads; extend arch.h; offline tests `make -C tests check` with sm_87 samples |
| CUDA | 11.4 (JetPack 5.x) | No `cuLaunchKernelEx` (CUDA 12), no CUDA 12 APIs in the tools; nvcc 11.4 generates different SASS | Guards in `common/globals.h`; build on the board |
| NVBit | aarch64 builds exist; the NVBit version supporting both the CUDA 11.4 driver and Tegra **(verify)** | The fork is on NVBit 1.8 (CUDA 12). An older NVBit may lack the uniform-predicate argument API used by `write_upred_keep_gprs` and the R5 workaround | Bring-up step 1; list the NVBit APIs the fork uses and check them on the chosen version |
| Memory | LPDDR5 shared by CPU and GPU (no VRAM, no PCIe copy) | cudaMemcpy is a copy inside the same DRAM. "mem_global" = LPDDR5, also exposed through the CPU side. S2/S5 can read buffers with no copy | Allocation through the harness; pinned or managed memory for the checks, decided in the bring-up |
| L2 / shared per SM | Different sizes from GB207 **(verify with deviceQuery)** | Physical weights, mode u sampling (`sharedMemPerMultiprocessor`, reserved per block) | Recompute; repeat `tests/shm_probe` |
| Instructions | Ampere: LDGSTS (cp.async), LDSM; the memory descriptor `desc[URn]` and LDCU may be absent or different **(verify)** | `tests/desc_probe` results do not transfer; ur labels (descriptor in ur) | Repeat desc_probe if the descriptor exists |
| Error messages | nvgpu driver, not the "NVRM: Xid" messages of the dGPU driver: different text for MMU faults and SM exceptions **(verify)** | `ml/blackwell/xid_features.py`, `run_one_injection.py` dmesg parser | Bring-up step 2: a probe workload that triggers each known fault (out of range, misaligned, illegal instruction, invalid address space, MMU fault read/write, hang); collect the text; map to the neutral categories mmu_fault / sm_exception / channel_stopped; check the fault-address granularity (Orin requirement 13) |
| Telemetry | No NVML / nvidia-smi RAS on Jetson; tegrastats **(verify what the module exposes, e.g. DRAM ECC)** | The RAS stage (stage 0/3) has fewer sources on Orin | Out of scope here; listed for the beam plan |
| Host | ARM CPU in the same SoC | Slower NVBit start-up **(measure)**. **In the beam the CPU is irradiated too**: the harness (golden compare, CRCs) can be corrupted | Write raw data (outputs, counters, CRCs) and redo the classification offline on another machine; watchdog and remote power cycle |

## 9. Orin campaign estimate

### 9.1 Bring-up (before any campaign)

1. NVBit on the board: samples `instr_count`, `mov_replace`.
2. nvgpu message probe (section 8).
3. Port of the fork: arch.h for sm_87, offline tests, gates on simple_add.
4. Build of the 7 workloads, golden determinism (P0), static census (P1).
5. Liveness, rf_allocation, ncu durations (T6, T7).

Estimate: 1-2 weeks, a few GPU hours.

### 9.2 Runs

Rule per (workload, class) cell:
- n = 300 for classes that almost never crash (fp32, fp64, fp16, tc, sfu): 150 SDC with SDC > 50%;
- n = 900 for classes with crashes (int, move, ld_data, ld_const, pr, ur, up, addr): 150 crashes at a
  crash rate of ~17%; capped at 1500 per cell.

| Part | Cells | Runs per cell | Runs |
|---|---|---|---|
| Registers, SDC-only classes (fp32 x5, fp64 x2, fp16 x3, tc x3, sfu x2) | 15 | 300 | 4 500 |
| Registers, crash classes (incl. addr 13/14) | 51 | 900 | 45 900 |
| Global memory, modes a and b | 7 x 2 | 1000 | 14 000 |
| Shared memory, modes u and s | 6 x 2 | 1000 | 12 000 |
| MCU test sets (adj_bits, adj_regs, adj_lanes, adj_words) | ~30 | 200 | 6 000 |
| Gates DUMMY=1/2 | ~80 | 50 | 4 000 |
| **Total** | | | **~86 000** |

### 9.3 Time

- Blackwell v1: about 1 s per run in campaign (64 100 runs, 21 h of run time; 0.53 s floor).
- Orin: assume 1.5-4 s per run (slower ARM CPU for NVBit JIT and start-up, slower GPU), plus passes
  2-3 on the ~40% SDC runs at native speed (+0.2 s).
- **86 000 runs x 1.5-4 s = 36-96 h of GPU time, i.e. 1.5-4 days of continuous running**, plus
  gates and analysis.
- To be replaced by the measured time per run after bring-up step 4. If over 4 days, first cut the
  MCU sets (they are a robustness test, not training data), then the crash cells to 600 runs.

### 9.4 Beam (for the flux, not planned here)

- The S7 passes must stay single-upset: P(second upset in 1-2 extra passes) < 1%.
- With a pass of ~10 ms and an Orin GPU cross-section to be taken from the literature, this bounds
  the flux. The beam plan must fix it together with the run length.

## 10. Open decisions for review

1. Workload set: W1-W7 as above; W8 (image preprocessing) only if move/fp16 are short of sites.
   ptr_chase only on Blackwell.
2. S4 (timing) as categorical features only, until the pilot checks the ratio.
3. S11 (coredump): pilot only; not in the Orin plan unless it passes 1-3 of 3.3.
4. The crash-specific "address computation" group (int + addr) proposed in quantify-v2: the S1/S3/S9
   signatures should split int and addr. Decide after the pilot.
5. T4/T5 (class groups, site-stratified selection) change the sampling of the dataset. Rates must
   then always be re-weighted (inclusion probability, liveness). OK?
6. Run budget: ~86 000 runs, 1.5-4 days on Orin. Accept, or cut MCU first?
