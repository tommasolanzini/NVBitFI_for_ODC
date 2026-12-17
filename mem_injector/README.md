# Memory-data injector

Corrupts one bit (or a multi-cell pattern) of data where it is stored, in global or shared memory, instead of the copy in one thread's register.

## Run

```bash
export NVBITFI_HOME=~/thesis/nvbit_release_x86_64/tools/nvbitfi
make -C $NVBITFI_HOME/mem_injector ARCH=sm_120 DUMMY=0
cd $NVBITFI_HOME/scripts
D=$NVBITFI_HOME/logs/mem-<date>-gemm
python3 run_mem_campaign.py profile gemm $D
python3 run_mem_campaign.py list gemm $D --mode b -n 100 --seed 1    # --mcu adj_bits --k 3 | adj_words --k 2 --step 4
python3 run_mem_campaign.py run gemm $D --mode b
# results: $D/results-modeb.jsonl, per-run dirs in $D/runs-modeb/
```

Other commands: `one` (a hand-built target), `avf` (shared memory AVF from mode u), `rates --floor-us F` (mode b under both time bounds). `MEMINJ_PHASE` = `timing`, `count` or `inject` (default). Do not prefix the workload with `timeout` in `LD_PRELOAD` runs: the tool loads into it too.

## Modes

| Mode | Memory | Flip |
|---|---|---|
| `a` | global | between kernels: on entry of a chosen CUDA event the host XORs the word |
| `b` | global | during a kernel: at the N-th dynamic instruction, `atomicXor` on the word |
| `s` | shared | right after the N-th store to shared memory (dataset only, always hits live data) |
| `u` | shared | uniform over SM x offset x time, CTA drawn among the residents (for AVF and coverage) |

Allocations are tracked through the CUDA callbacks; buffer ids follow the allocation order. Targets are weighted by bits x lifetime (`scripts/mem_plan.py`). Every load, store and host copy is checked against the flipped byte.

## Masked subclasses

`atomicXor` executed in L2 does not update the L1 copies of the other SMs (`tests/l1_probe/README.md`), so a Masked run does not always show tolerance:

| `masked_subclass` | Meaning | Tolerance shown? |
|---|---|---|
| `no_read` | nothing accessed the byte after the flip | no |
| `overwritten` | written before any read | no |
| `stale_only` | device loads returned only the old bit | no |
| `ambiguous` | a store raced with the flip (shared memory) | no |
| `read_masked` | flipped bit read, output unchanged | yes |

Mode a is the control: no stale copy survives a kernel boundary. The trace load is separate from the application's, so it can disagree with it (one ptr_chase run).

## Conventions

* No device printf, no fences or volatile loads in reader threads (they would destroy the stale copies being measured); flags changed during a kernel are read with atomics.
* `DUMMY=1` applies a zero mask through the same path: all runs must be Masked with `old_word == new_word`.
* Reads after a store to the byte do not count as reads of the flip.

## Limits

* Addresses, not cells: L2 and VRAM cannot be told apart, L1 data cells are not reached.
* Shared memory: only the application part of the CTA windows is injected; the 1 KiB reserved per CTA and the L1 data part of the SRAM are reported apart, not injected. Accesses through generic pointers, `GLOBAL_TO_SHARED` and `DISTRIBUTED_SHARED` are not traced (`unseen_shared_instrs`).
* Only cuMemAlloc-style allocations are tracked.
* The trace can miss a load that passes the check just before the flip (1 run in a pilot).

## The first launch of a kernel

The first launch of a kernel takes far longer than the kernel (e.g. `k_prepare`: 496 us against 6.5 us later), also with `CUDA_MODULE_LOADING=EAGER`, which inflated the time weights. So `run_mem_campaign.py profile` takes the durations from `tests/kernel_timing/repeat_<app>` (10 runs without the tool, mean of launches 2-5) into `kernel-timing.json` and `mem-profile.json`. These are host times with a floor (empty kernel 5.73 us), so the weights are an upper bound; `scripts/mem_time_bounds.py` gives the lower bound without the floor.

## Validation

Offline: `python3 tests/test_mem_plan.py`. Hand-built flips on gemm, ptr_chase and shm_stencil gave the predicted outcomes. Pilots of 100 runs per mode (not final): DUMMY=1 always Masked; all SDCs at the expected elements (181/181 for the multi-cell pilot, `scripts/check_fault_locations.py`). Shared memory AVF of shm_stencil from mode u: 41% on the injected part (Wilson 95%: 31.9-50.8).
