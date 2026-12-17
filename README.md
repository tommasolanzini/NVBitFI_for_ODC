# NVBitFI_for_ODC

Fork of [NVBitFI](https://github.com/NVlabs/nvbitfi) for an MSc thesis on radiation effects in GPUs for orbital data centers: fault injection campaigns whose results are combined with proton-beam data to tell which GPU subsystems need protection. Targets: RTX PRO 1000 Blackwell (sm_120) and Jetson AGX Orin (sm_87).

Changes with respect to NVBitFI (NVBit 1.5.5, Volta/Turing):

* **NVBit 1.8, CUDA 12, sm_120.** Shared build settings in `common/build.mk` (`NVBIT_PATH`, `ARCH`, `DUMMY`); all launch APIs intercepted, `cuLaunchKernelEx` included.
* **Opcode table** (`common/arch.h`, one X-macro table) covering the Blackwell ISA and all of cuBLAS/cuBLASLt 12.9 SASS. Opcodes still missing go to `G_UNKNOWN`: reported, never injected.
* **Destinations from NVBit's decoded operands** (`common/dests.h`): GPR, predicate (PR), uniform (UR) and uniform predicate (UP) registers, discard targets ignored, correct widths. Offline test: `tests/dests_test.cpp`.
* **Injection into every register class**, new groups (`tc`, `sfu`, `fp16`, `uniform`, `addr`, ...), multi-cell models, two-phase injection (target chosen before the instruction, corrupted after).
* **One JSON record per injection** (`results-*.jsonl`) with hardware location (SM, warp slot, lane, CTA, register class and number).
* **Extra tools:** memory-data injector (`mem_injector/`), register liveness (`liveness/`), ML pipeline (`ml/`).
* Bug fixes of the original (opcode groups, sampling off-by-one, `__ballot` on sm_70+, pf_injector deadlock, Python 3).

## Requirements

| | |
|---|---|
| OS | Linux x86_64 or aarch64 (NVBit does not run on Windows or WSL) |
| NVBit | 1.8 |
| CUDA toolkit | 12.0 or newer; 12.8 or newer for sm_120 |
| NVIDIA driver | **580.xx or older** (NVBit 1.8 requirement) |
| GCC | 8.5 or newer |

## Build

```console
wget https://github.com/NVlabs/NVBit/releases/download/v1.8/nvbit-Linux-x86_64-1.8.tar.bz2
tar xvfj nvbit-Linux-x86_64-1.8.tar.bz2
cd nvbit_release_x86_64/tools/
git clone https://github.com/tommasolanzini/NVBitFI_for_ODC nvbitfi
cd nvbitfi
make -C injector ARCH=sm_120     # ARCH=all (default) builds for every supported GPU
make -C profiler ARCH=sm_120
make -C pf_injector ARCH=sm_120
```

Elsewhere: pass `NVBIT_PATH=/path/to/nvbit_release_x86_64/core`. `DUMMY=1` builds an injector that goes through the whole path without flipping; `DUMMY=2` also writes the unchanged value back (gate of the campaigns).

## Run

```console
./test.sh                                       # original NVBitFI example on simple_add
python3 scripts/run_final_block.py <1-6> --dry-run        # final v1 campaign, one block (Blackwell)
python3 scripts/run_v2_full.py plan | session | status    # v2 workloads campaign (Blackwell)
python3 scripts/run_mem_campaign.py profile|list|run <app> <dir>   # memory injector, see mem_injector/README.md
python3 scripts/run_liveness.py <app> <dir>               # register liveness
```

Each driver documents its options in its header. Results and datasets go to `logs/` (git-ignored); the ML part is described in `ml/README.md`.

## Structure

| Folder | Content |
|---|---|
| `injector/`, `profiler/`, `pf_injector/` | NVBit tools: register injector, profiler, original permanent-fault injector (not wired into the scripts) |
| `mem_injector/` | flips data in global and shared memory |
| `liveness/` | register liveness tool |
| `common/` | opcode table, destination analysis, build settings |
| `scripts/` | campaign drivers, injection lists, result parsing, dataset export |
| `test-apps/` | workloads: v1 (gemm, cnn, ptr_chase, shm_stencil, sfu_math, ...), v2 (attention, cnn_v2, gemm_smem, gemm_tc, reduce, spmv, stencil2d, shared harness in `v2common/`) |
| `tests/` | offline tests (`make -C tests check`) and hardware probes (`desc_probe`, `l1_probe`, `shm_probe`, `kernel_timing`, `coredump_probe`) |
| `fi_coverage/` | coverage computation and figures |
| `ml/` | stage-1 classifier and quantification |
| `docs/` | design of the v2 workloads |

## Instruction groups

Each opcode belongs to one group, given by the unit that produces its result; `gppr` and `gp` are aggregates.

| id | group | what | injectable destinations |
|---|---|---|---|
| 0 | fp64 | DADD, DFMA, DMUL, ... | all (GPR + PR) |
| 1 | fp32 | FADD, FFMA, FMUL, FMNMX, ... | all |
| 2 | ld | LDG, LDS, LDSM, LDC, LDL, ... | all |
| 3 | pr | ISETP, FSETP, DSETP, PLOP3, R2P, ... | PR |
| 4 | nodest | stores, branches, barriers, LDGSTS, REDG, ... | none |
| 5 | others | integer, conversion, move, shuffle, atomics, ... | all |
| 6 | tc | HMMA, IMMA, DMMA, QMMA, OMMA | all |
| 7 | sfu | MUFU | all |
| 8 | fp16 | HADD2, HFMA2, HMUL2, QFMA4, ... | all |
| 9 | uniform | UIADD3, ULEA, LDCU, S2UR, R2UR, VOTEU, ... | UR + UP |
| 10 | unknown | opcodes missing from `arch.h` | none |
| 11 | gppr | any non-uniform instruction writing a GPR or PR | GPR + PR |
| 12 | gp | any non-uniform instruction writing a GPR | GPR (original default) |
| 13 | addr | loads, stores and atomics with a register in the address | address at the moment of use |
| 14 | addr_store | group 13 restricted to stores, without the descriptor | address at the moment of use |

Profile counts are the injectable dynamic instances (a destination of the right class and the guard predicate true); uniform instructions count once per warp. On 1-bit destinations the bit-flip models invert the predicate.

## Fault models

* **Single and multi-cell upsets in registers.** `MCU_ADJ_BITS` (k adjacent bits), `MCU_ADJ_REGS` (same bit of Rn..Rn+k-1), `MCU_ADJ_LANES` (same register in k adjacent lanes), k = 2..8, encoded as `mcu_bfm(model, k)`. `requested_cells` against `cells` shows what could not be reached (inactive lanes, registers above the highest one the function names). Size distribution for reweighting: `scripts/mcu_sizes.py`.
* **Address at the moment of use** (groups 13 and 14): one bit of an address register (`ra`, `ur`, or the descriptor `desc`, see `tests/desc_probe/README.md`) is flipped before the instruction and restored after it. The record classifies the result (`addr_class`, `store_wrong_location`, ...). Compare rates per `addr_part`: `desc` takes most flips where it exists.

## Known pitfalls (NVBit 1.8, sm_120)

* **Uniform predicates:** `nvbit_write_upred_reg()` zeroes R5 of the calling thread. The injector reads the value from the call argument and saves and restores the GPRs around the write. Uniform-predicate runs before this fix (19 `gemm_tc` runs in `final-v1` and the 2026-11-03 pilot) must not be used.
* **The stack pointer (R1):** NVBit's instrumentation uses it, so a flip in R1 can act through the tool. The injector does not write R1 when the kernel never reads it (`sp_not_written`, kept in the denominator); if it does, the run is marked `sp_read_by_app` and must be looked at apart. `pf_injector` has no such guard.
* NVBit 1.8 ignores `TMPDIR` and leaves `/tmp/nvbit_*` behind: the scripts remove them after each run (`scripts/run_tmp.py`).

## Register liveness

```bash
make -C liveness ARCH=sm_120
python3 scripts/run_liveness.py gemm <dir>
python3 scripts/liveness_report.py occupancy <dir>/liveness.jsonl                  # live share per kernel
python3 scripts/liveness_report.py reweight <dir>/liveness.jsonl results-*.jsonl   # rates per bit x time
```

Measures, per written value, the time to its last read. Limits: times are in instructions (cycles are dominated by the tool); liveness is per register, not per bit; an instance gets the mean of its site; the flip comes right after the write, so reweighted rates are an upper bound; only operands named in the SASS are sources. `reweight` marks a group `dominated` when one site has over 50% of the weight (e.g. gemm `pr`).

## First run on a new GPU

1. `make -C tests` and `./tests/dests_test --check` (offline, no GPU).
2. Profile with `TOOL_VERBOSE=1`: no `opcode ... is not in common/arch.h` warnings.
3. Injector with `DUMMY=1`, short campaign: every outcome Masked and `groupInstrs` equal to the profile.
4. A few injections per group with `TOOL_VERBOSE=1`: `regType`/`regNo` in the log, no `Expected reg value doesn't match`.
5. A few `G_UNIFORM` and `G_PR` injections: the corrupted value is visible to the whole warp (UR/UP) or to the thread (PR).

---

# Original NVBitFI README

# NVBitFI: An Architecture-level Fault Injection Tool for GPU Application Resilience Evaluations

NVBitFI provides an automated framework to perform error injection campaigns for GPU application resilience evaluation.  NVBitFI builds on top of [**NV**IDIA **Bi**nary **I**nstrumentation **T**ool (NVBit)](https://github.com/NVlabs/NVbit), which is a research prototype of a dynamic binary instrumentation library for NVIDIA GPUs. NVBitFI offers functionality that is similar to a prior tool called [SASSIFI](https://github.com/NVlabs/sassifi).  

Please refer to our [NVBitFI paper](https://ieeexplore.ieee.org/abstract/document/9505068) for additional details about the tool and some experimental results.

# Summary of NVBitFI's capabilities 

NVBitFI injects errors into the destination register values of a dynamic thread-instruction by instrumenting instructions after they are executed.  A dynamic instruction is selected at random from all dynamic kernels of a program for error injection.  Only one error is injected per run.  This mode was referred to as IOV in SASSIFI.  As of now (4/1/2020), NVBitFI allows us to select the following instruction groups to study how errors in them can propagate to the application output.

 * Instructions that write to general purpose registers
 * Single precision floating point instructions
 * Double precision floating point instructions 
 * Load instructions 

NVBitFI can be extended to include custom instruction groups. See below for more details. 

For a selected destination register, following errors can be injected. 

 * Single bit-flip: one bit-flip in one register in one thread
 * Double bit-flip: bit-flips in two adjacent bits in one register in one thread
 * Random value: random value in one register in one thread
 * Zero value: zero out the value of one register in one thread

New bit-flip models can be added by modifying common/arch.h and injector/inject\_func.cu and scripts/params.py. 


# Prerequisites
 * [NVBit v1.5.5](https://github.com/NVlabs/NVBit/releases/tag/1.5.5) or newer
 * [System requirements](https://github.com/NVlabs/NVbit#requirements)

# Getting started on a Linux x86\_64 PC
The following commands are tested on an x86 system with Ubuntu 18.04 using CUDA-11.2 and NVBit version 1.5.5.
```console
# NVBit-v1.5.5
wget https://github.com/NVlabs/NVBit/releases/download/1.5.5/nvbit-Linux-x86_64-1.5.5.tar.bz2
tar xvfj nvbit-Linux-x86_64-1.5.5.tar.bz2
cd nvbit_release/tools/

# NVBitFI 
git clone https://github.com/NVlabs/nvbitfi
cd nvbitfi
find . -name "*.sh" | xargs chmod +x
./test.sh
```
On an ARM-based device (e.g., Jetson Nano)
```console
# NVBit-1.5.5
wget https://github.com/NVlabs/NVBit/releases/download/1.5.5/nvbit-Linux-aarch64-1.5.5.tar.bz2
tar xvfj nvbit-Linux-aarch64-1.5.5.tar.bz2
cd nvbit_release/tools/

# NVBitFI 
git clone https://github.com/NVlabs/nvbitfi
cd nvbitfi
find . -name "*.sh" | xargs chmod +x
./test.sh
```

If these commands complete without errors, you just completed your first error injection campaign using NVBitFI. The printed output should say where the results are stored. Summary of the campaign is stored in a tab-separated file, `results_*NVbitFI_details.tsv`. It can be opened using a spreadsheet program (e.g., Excel) for visualization and analysis. 

# Detailed steps 

There are three main steps to run NVBitFI. We provide a sample script (test.sh) that automates nearly all these steps.

## Step 0: Setup

 * One-time only: Copy NVBitFI package to tool directory in NVBit installation (see the above commands) 
 * Every time we run an injection campaign: Setup environment (see Step 0 (2) in test.sh)
 * One-time only: Build the injector and profiler tools (see Step 0 (3) in test.sh)
 * One-time only: Run and collect golden stdout and stderr files for each of the applications (see Step 0 (4) in test.sh). 
    * Record fault-free outputs: Record golden output file (as golden.txt), stdout (as golden\_stdout.txt), and stderr (as golden\_stderr.txt) in the workload directory (e.g., nvbitfi/test-apps/simple\_add).
    * Create application-specific scripts: Create run.sh and sdc\_check.sh scripts in workload directory. Instead of using absolute paths, please use environment variables for paths such as BIN\_DIR, APP\_DIR, and DATASET\_DIR. These variables are set in set\_env function in scripts/common\_functions.py. See the scripts in the nvbitfi/test-apps/simple\_add directory for examples.
    * Workloads will be run from logs/workload-name/run-name directory. It would be great if the workload can run from this directory. If the program requires input files to be in a specific location, either update the workload or provide soft links to the input files in appropriate locations. 
    * The program output should be deterministic. Please exclude non-deterministic values (e.g., runtimes) from the file if they are present in one of the output files (see test-apps/simple\_add/sdc\_check.sh for more details).

## Step 1: Profile and generate injection list

 * Profile the application: Run the program once by using profiler/profiler.so. We provide scripts/run\_profiler.py script for this step. A new file named nvbitfi-igprofile.txt will be generated in logs/workload-name directory. This file contains the instruction counts for all the instruction groups and opcodes defined in common/arch.h. One line is created per dynamic kernel invocation.
   Profiling is often slow as it instruments every instruction in every dynamic kernel. Using an approximate profile can speed it up by orders of magnitude. There are many ways to approximate a profile and trade-off accuracy for speed. In this release we implement a method that approximates the profiles of all dynamic invocations of a static kernel with the profile of the first invocation of the static kernel. It essentially profiles all static kernels just ones, which can make the profiling very fast if a program has few static kernels and many dynamic involutions per kernel. This approximation can be enabled by using the `SKIP_PROFILED_KERNELS` flag while building the profiler. 
 * Generate injection sites:
    * Ensure that the parameters are set correctly in scripts/params.py.  Following are some of the parameters that need user attention: 
		* Setting maximum number of error injections to perform per instruction group and bit-flip model combination. See NUM\_INJECTION and THRESHOLD\_JOBS in scripts/params.py. 
		* Selecting instruction groups and bit-flip models (more details in scripts/params.py). 
		* Listing the applications, benchmark suite name, application binary file name, and the expected runtime on the system where the injection job will be run. See the apps dictionary in scripts/params.py for an example. The expected runtime defined here is used later to determine when to timeout injection runs (based on the TIMEOUT\_THRESHOLD defined in scripts/params.py).
    * Run scripts/generate\_injection\_list.py to generate a file that contains a list of errors to be injected during the injection campaign. Instructions are selected randomly from the instructions of the selected instruction group. 

## Step 2: Run the error injection campaign

Run scripts/run\_injections.py to launch the error injection campaign. This script will run one injection run at a time in the standalone mode.  If you plan to run multiple injection runs in parallel, please take special care to ensure that the output file is not clobbered. As of now, we support running multiple jobs on a multi-GPU system. Please see scripts/run\_one\_injection.py for more details. 

Tip: Perform a few dummy injections before proceeding with full injection campaign (by setting DUMMY flag in injector/Makefile. Setting this flag will allow you to go through most of the SASSI handler code but skip the error injection. This is to ensure that you are not seeing crashes/SDCs that you should not see.

## Step 3: Parse the results

Use the scripts/parse\_results.py script to parse the results. This script generates three tab-separated values (tsv) files. The first file shows the fraction of executed instructions for different instruction groups and opcodes. The second file shows the outcomes of the error injections.  Refer to CAT\_STR in scripts/params.py for the list of error outcome categories. The third file shows the average runtime for the injection runs for different applications and selected error models. These files can be opened using a spreadsheet program (e.g., Excel) for plotting and analysis.



# NVBitFI vs. SASSIFI

NVBitFI benefits from the featured offered by NVBit. It can run on newer GPUs (e.g., Turing and Volta GPUs). It works with pre-compiled libraries also, unlike SASSIFI. NVBitFI is expected to be faster than SASSIFI as it instruments just a single chosen dynamic kernel (SASSIFI, as it was implemented, instrumented all dynamic kernels) for the injection runs.  As of now (April 14, 2020), NVBitFI implements a subset of the error injection models and we may be expanding this over time (users are more than welcome to contribute). 



# Contributing to NVBitFI

If you are interested in contributing to NVBitFI, please initialize a [Pull Request](https://help.github.com/en/github/collaborating-with-issues-and-pull-requests/about-pull-requests) and complete the [Contributor License Agreement](https://www.apache.org/licenses/icla.pdf).
