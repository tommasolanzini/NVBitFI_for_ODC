# Orin black box: preliminary analysis (2026-12-15)

**Question:** do the black-box features (S11 snapshot + MMU-fault address) improve the classification of crashes?

- **Do the black-box features help on crashes? Yes.** Macro-F1 on the crashes (classes with ≥ 3 sites), M0+fw → M1+fw: 0.334 → 0.558 (Δ +0.225, 95% CI [+0.132, +0.303]); the same sign for all 5 fold seeds (Δ +0.17 … +0.22).
- **Which part: on the clean injector (full jobs, 77 crashes, 51 sites) the gain comes from the MMU-fault address checked against alloc.json, Δ +0.282 [+0.013, +0.401]; the snapshot proper (signature, harness.json, written/unwritten buffers) adds +0.037 [-0.043, +0.116] there: cannot say.**
- The snapshot gain is clear only in the first_kernel_only jobs (Δ +0.182 [+0.076, +0.275]), where every injection is in the first kernel and stage features are biased; all crashes, snapshot only: Δ +0.132 [+0.045, +0.207]; MMU address only: Δ +0.137 [+0.063, +0.206].
- Without fw_ the crash gain is larger (+0.308 [+0.192, +0.419]): part of it is the black box identifying the workload. Injector groups, crashes, with fw: group macro-F1 0.329 → 0.539 (Δ +0.211 [+0.115, +0.338]; majority 0.134). SHAP (M1+fw, crashes): 80% of mean |SHAP| on black-box features, 9 of the top 10.
- Preliminary: 381 sites; sfu (1 site) never scored, up has 1 crash site (excluded on crashes); the clean subset has 77 crashes. Read the intervals, not the point values.

Preliminary result: 484 crash + 205 timeout runs, 381 sites, 13 jobs. All intervals are 95% site-bootstrap intervals (1000 resamples of the sites) on out-of-fold predictions.

## 1. Setup

- Code: `ml/orin/orin_blackbox_prelim.py` (not committed). Numbers: `ml/orin/reports/orin-blackbox-prelim.json`. Feature table and OOF probabilities: `C:\Users\tomma\thesis-cache\orin\orin_blackbox_features.parquet` and `C:\Users\tomma\thesis-cache\orin\orin_blackbox_oof.parquet` (cache, outside the repo and OneDrive).
- Environment: Windows, venv `C:\Users\tomma\thesis-venv`, Python 3.13.5; lightgbm 4.7.0, shap 0.54.1, pandas 3.1.2, scikit-learn 1.10.0, pyarrow 26.0.1, numpy 2.5.5. No requirements/lock file in the repo: these are the installed versions.
- Repository state (read only, nothing changed): NVBitFI_for_ODC on branch odc-nvbit18 at 2f1019a, up to date with origin, after the reorganisation of ml/ into ml/ (general), ml/blackwell/ and ml/orin/. The `harness.h` of this checkout (test-apps/v2common) has no S11: the S11 `harness.h` and `signature.py` were read from the deep-thought clone. This script lives in `ml/orin/` and imports `ml/blackwell/train_gbdt.py` and `ml/blackwell/build_dataset.py`.
- Reused from `ml/blackwell/train_gbdt.py`: `PARAMS` (lr 0.05, 31 leaves, ...), `SEED` = 0, balanced class weights, early stopping (50 rounds) on a site-grouped sixth of the training fold (`fit`), `cross_val`, `fit_rounds`, `shap_importance`. From `ml/blackwell/build_dataset.py`: CUDA error categories and Xid names. Prefixes `f_` / `fw_` / `meta_` as there. `sampling_weight` is not used (as in `train_gbdt.py`, only class weights).
- Data were read from the zips and only the needed files extracted to the cache (jsonl, SASS, and per crash/timeout run `alloc.json`, `harness.json`, `stderr.txt`, `output_*.bin`, `wrong-*.bin`).

### 1.1 Inventory of the 13 jobs

| job | workload | status | commit | has fix 15a79519 | subset | zip entries | rows | crash | timeout | other outcomes |
|---|---|---|---|---|---|---|---|---|---|---|
| 6331327 | gemm_tc | success | 3b56a7ee | no | first_kernel_only | 6272 | 420 | 99 | 0 | 3: 107, 17: 214 |
| 6339742 | gemm_smem | failed | 736b2c07 | no | first_kernel_only | 7734 | 540 | 154 | 0 | 3: 122, 17: 264 |
| 6345520 | cnn_v2 | success | 3b878671 | no | first_kernel_only | 4202 | 240 | 14 | 0 | 3: 135, 17: 91 |
| 6350651 | cnn_v2 | success | 092e1819 | no | first_kernel_only | 3032 | 180 | 16 | 0 | 3: 113, 17: 51 |
| 6353307 | cnn_v2 | success | f49ad0ec | no | first_kernel_only | 3420 | 180 | 21 | 0 | 3: 73, 17: 86 |
| 6356568 | reduce | success | 9929e598 | no | first_kernel_only | 6888 | 480 | 44 | 0 | 3: 258, 17: 178 |
| 6366048 | attention | success | 39c3ca11 | no | first_kernel_only | 7490 | 480 | 59 | 0 | 3: 146, 17: 275 |
| 6374462 | attention | success | 6ff2403c | yes | full | 5194 | 360 | 43 | 20 | 3: 113, 17: 184 |
| 6378606 | attention | success | 3b8fa4a4 | yes | full | 4316 | 300 | 11 | 70 | 3: 38, 17: 181 |
| 6388546 | spmv | success | 54f9600f | yes | full | 4731 | 300 | 6 | 20 | 3: 151, 17: 123 |
| 6390239 | spmv | success | 0a45a981 | yes | full | 3707 | 240 | 14 | 52 | 3: 77, 17: 97 |
| 6407131 | stencil2d | failed | 86fdd310 | yes | full | 4181 | 300 | 1 | 19 | 3: 159, 17: 121 |
| 6408409 | stencil2d | success | fd874f74 | yes | full | 4325 | 300 | 2 | 24 | 3: 101, 17: 173 |
| **total** | | | | | | | 4320 | **484** | **205** | |

Expected 484 crash and 205 timeout: match. Every zip has `30_v2_dataset.jsonl`. Outcome 5 does not occur. The `first_kernel_only` flags agree with the commits: the 7 jobs without fix 15a79519 in their deep-thought commit are the 7 listed as first_kernel_only. 6339742 and 6407131 have `status: failed` (step 23b only); used.

### 1.2 Join, labels, sites

- Join row → run folder on (`site.stratum`, `app`, `igid`, `icount`): 0 duplicate keys over all rows, 0 crash/timeout rows without a folder. Every crash/timeout row has `alloc.json`; `harness.json` exists for 484/484 crashes and 0/205 timeouts.
- SASS check (`32_sass_full.txt` of the job, opcode at `site.target_pc` of `site.kernel`): 689/689 rows match `site.opcode`, 0 mismatches, 0 sites not found.
- **Relabelling fp16 → move: 40 rows**, 0 rejected. Sites (verified on the SASS):
  - gemm_smem `gemm_tile(floatconst*,floatconst*,float*,int,int,unsignedint*)` @0x420: `HFMA2.MMA R14, -RZ, RZ, 0, 2.384185791015625e-07` (16 rows)
  - attention `residual(__halfconst*,__halfconst*,__half*,int)` @0x1b0: `HFMA2.MMA R7, -RZ, RZ, 0, 2.384185791015625e-07` (24 rows)
  Note: the two fp16 sites are one in attention (`residual`, 0x1b0) and one in gemm_smem (`gemm_tile`, 0x420), not two in attention as the brief says; both are the same constant-move idiom.

Sites per stratum (crash + timeout), before the relabelling, against the expected table:

| stratum | runs | expected | sites | expected | workloads | expected |
|---|---|---|---|---|---|---|
| addr | 203 | 203 | 121 | 121 | 7 | 7 |
| int | 191 | 191 | 155 | 155 | 7 | 7 |
| ur | 96 | 96 | 32 | 32 | 5 | 5 |
| move | 66 | 66 | 32 | 32 | 7 | 7 |
| pr | 57 | 57 | 25 | 25 | 5 | 5 |
| fp16 | 40 | 40 | 2 | 2 | 2 | 2 |
| up | 24 | 24 | 4 | 4 | 2 | 2 |
| ld_data | 9 | 9 | 9 | 9 | 1 | 1 |
| sfu | 3 | 3 | 1 | 1 | 1 | 1 |

Differences: none.

After the relabelling (labels used below):

| class | runs | crash | timeout | sites | sites in full jobs | sites in fko jobs | workloads | injector group | in macro-F1 |
|---|---|---|---|---|---|---|---|---|---|
| addr | 203 | 134 | 69 | 121 | 65 | 58 | 7 | ADDR | yes |
| int | 191 | 141 | 50 | 155 | 67 | 90 | 7 | GPR | yes |
| move | 106 | 97 | 9 | 34 | 10 | 24 | 7 | GPR | yes |
| ur | 96 | 54 | 42 | 32 | 27 | 5 | 5 | UR | yes |
| pr | 57 | 35 | 22 | 25 | 20 | 7 | 5 | PR | yes |
| up | 24 | 16 | 8 | 4 | 3 | 1 | 2 | UP | yes |
| ld_data | 9 | 4 | 5 | 9 | 9 | 0 | 1 | GPR | yes |
| sfu | 3 | 3 | 0 | 1 | 0 | 1 | 1 | GPR | **no** (< 3 sites) |

## 2. Black box

### 2.1 What it contains

- **Timeouts have no black box**: no timeout has `harness.json` or a snapshot (the process is killed). Their `f_bb_` features are NaN, except the MMU-address ones (alloc.json exists for timeouts too); `f_bb_present` = 0.
- **signature** of the row (computed on the board, against the golden; goldens are not in the artifacts): 43 numeric keys, `f_bb_sig_*` (log10(1+x) for counts, as `build_dataset_v2.py`).
- **harness.json** (crash block, pass-1 snapshot): `f_bb_h_*`: progress (kernels completed, host-mapped word), kernels launched before the error surfaced (absolute, and / kernels per pass from the sources: attention 4, cnn_v2 9, gemm_smem 4, gemm_tc 4, reduce 2, spmv 16, stencil2d 16; the longest list actually seen is attention 4, cnn_v2 2, gemm_smem 2, gemm_tc 2, reduce 2, spmv 16, stencil2d 16, because a crash stops the launches at the next error check), `mem_ops`, wrong words / words per role (inter, output, harness), fraction of buffers with wrong words, changed canary words per role of the buffer, fraction on the after side. The snapshot has no event times (`event_ms` is empty).
- **Files + alloc.json** (sentinel: written or not): `f_bb_st_*` over the stage buffers (inter + output, in alloc order, the order `signature.py` uses): mean written fraction, fraction of stages complete / with data, last stage with data and first incomplete stage (relative position), written fraction and last written index of the last stage with data; `f_bb_final_written`. Counters (`cnt_*`, one per thread, written when the thread leaves its loop): `f_bb_cnt_*`: written fraction, **fraction of warps complete** (all 32 counters written) and partial, last counter buffer with data, last written index (relative). Iteration values against the golden come from the signature (`cnt_frac_wrong`, `cnt_max_abs_diff`, ...).
- **Compressed outputs.** `signature.py` deletes a buffer equal to the golden and rewrites a buffer with ≤ half of its words wrong as `wrong-<b>.bin` (word index, XOR with the golden). File states over the crash runs: counter|absent 52, counter|full 519, counter|wrong 240, inter|absent 140, inter|full 691, inter|wrong 266, output|absent 1, output|full 388, output|wrong 115. Deleted = all written. In `wrong-*` the words not listed are written; the listed ones are unknown, except in counters, where (XOR ⊕ sentinel) < 2^24 identifies the sentinel exactly. For stage buffers the unwritten count of the compressed ones is recovered from `stages_unwritten` of the signature (exact with one compressed stage, shared in proportion with more: 33 rows); the position features (last written index) are lower bounds there. Check: counter missing fraction vs signature, max |diff| = 0.0078; stage unwritten total ≠ signature in 0 rows.
- **"Last address written" does not exist**: the GPU does not record it. The only address observed is `nvgpu.mmu_faults[].addr` (4 KiB page, virt read / virt write), present in 255/484 crashes and 111/205 timeouts. `f_bb_mmu_*` against alloc.json: inside the data / inside a canary / inside an allocation; distance to the nearest allocation (pages and elements of that buffer, log10(1+x)); above or below it; role of the nearest buffer; minimum Hamming distance between the page number and any page of an allocation; Hamming 1 (a single flipped bit k ≥ 12 brings the page into an allocation) and k; log2 of the address.
- **Out-of-bounds writes within 256 B of a buffer are visible only through the canaries**: they stay inside the same 4 KiB page and do not fault.
- Not features: the `nvbitfi-*` files (injection record), the raw dmesg, `sampling_weight`, `meta_*`.

### 2.2 Coverage per class (crash runs)

| class | crashes | snapshot present | snapshot non-empty | MMU address (crash) | timeouts | MMU address (timeout) |
|---|---|---|---|---|---|---|
| int | 141 | 1.00 | 0.79 | 0.50 | 50 | 0.36 |
| addr | 134 | 1.00 | 1.00 | 0.54 | 69 | 0.74 |
| move | 97 | 1.00 | 0.70 | 0.74 | 9 | 0.44 |
| ur | 54 | 1.00 | 1.00 | 0.31 | 42 | 0.31 |
| pr | 35 | 1.00 | 1.00 | 0.49 | 22 | 0.73 |
| up | 16 | 1.00 | 1.00 | 0.00 | 8 | 0.50 |
| ld_data | 4 | 1.00 | 1.00 | 1.00 | 5 | 1.00 |
| sfu | 3 | 1.00 | 1.00 | 1.00 | 0 | – |

Non-empty = at least one element of a stage or counter buffer written. Empty snapshots are crashes in the first kernel before any thread wrote its result.

### 2.3 HARNESS buffers and dmesg carry-over

- **No MMU fault page falls inside an allocation** (data or canary): 0 of the 366 rows with an address. The faulting pages are outside every buffer, so `meta_mmu_harness` (page inside a HARNESS buffer) is 0 crash / 0 timeout rows. The *nearest* allocation is a HARNESS buffer for most of them (crash: harness 217, input 36, inter 1, weight 1; timeout: harness 96, weight 8, input 7) only because the HARNESS buffers are allocated last and most faulting pages lie above all allocations: this is position, not a hit on the counters.
- Wrong words only in HARNESS buffers (`meta_wrong_harness_only`): 0 crashes. Changed canary on a HARNESS buffer (`meta_canary_on_harness`): 0 crashes.
- dmesg carry-over: the fault address of the row also appears in the `mmu_faults` of the previous row of the same job (jsonl order): **1 rows** (suspect); the address text appears in the previous row's dmesg: 1; the same address in another row of the same job: 41. Suspect rows: 6390239 l.169 spmv/pr timeout 0x20351f000. They are kept (preliminary), marked `meta_mmu_dup_prev`.

## 3. Results

Folds: StratifiedGroupKFold(5), groups = site, seed 0, the same folds for the four models. Metrics on the pooled out-of-fold predictions, rows of the classes with ≥ 3 sites (sfu reported apart). Group = injector group (GPR / PR / UR / UP / ADDR) of the label and of the prediction.

Sites per class per fold (seed 0): addr [24, 24, 24, 24, 25]; int [31, 32, 31, 30, 31]; ld_data [2, 2, 1, 2, 2]; move [1, 10, 9, 6, 8]; pr [6, 6, 3, 6, 4]; sfu [1, 0, 0, 0, 0]; up [0, 1, 1, 1, 1]; ur [8, 2, 9, 9, 4]

### 3.1 Macro-F1 and accuracy

| subset | rows | sites | model | macro-F1 [95% CI] | accuracy | group macro-F1 | group accuracy |
|---|---|---|---|---|---|---|---|
| all | 686 | 380 | majority | 0.065  | 0.296 | 0.091 | 0.296 |
| all | 686 | 380 | majority_group | 0.062  | 0.278 | 0.123 | 0.446 |
| all | 686 | 380 | M0 | 0.182 [0.128, 0.229] | 0.200 | 0.257 | 0.378 |
| all | 686 | 380 | M1 | 0.372 [0.306, 0.427] | 0.455 | 0.449 | 0.590 |
| all | 686 | 380 | M0+fw | 0.269 [0.212, 0.323] | 0.335 | 0.318 | 0.433 |
| all | 686 | 380 | M1+fw | 0.402 [0.329, 0.471] | 0.468 | 0.483 | 0.605 |
| crash | 481 | 230 | majority | 0.073  | 0.279 | 0.087 | 0.279 |
| crash | 481 | 230 | majority_group | 0.076  | 0.293 | 0.134 | 0.503 |
| crash | 481 | 230 | M0 | 0.238 [0.130, 0.307] | 0.222 | 0.295 | 0.447 |
| crash | 481 | 230 | M1 | 0.546 [0.426, 0.626] | 0.514 | 0.534 | 0.690 |
| crash | 481 | 230 | M0+fw | 0.334 [0.242, 0.412] | 0.360 | 0.329 | 0.480 |
| crash | 481 | 230 | M1+fw | 0.558 [0.455, 0.639] | 0.518 | 0.539 | 0.696 |
| full | 282 | 201 | majority | 0.066  | 0.301 | 0.093 | 0.301 |
| full | 282 | 201 | majority_group | 0.059  | 0.259 | 0.118 | 0.418 |
| full | 282 | 201 | M0 | 0.119 [0.077, 0.170] | 0.138 | 0.209 | 0.333 |
| full | 282 | 201 | M1 | 0.262 [0.206, 0.312] | 0.344 | 0.318 | 0.440 |
| full | 282 | 201 | M0+fw | 0.204 [0.154, 0.263] | 0.270 | 0.266 | 0.340 |
| full | 282 | 201 | M1+fw | 0.319 [0.237, 0.386] | 0.376 | 0.383 | 0.465 |
| first_kernel_only | 404 | 185 | majority | 0.090  | 0.292 | 0.090 | 0.292 |
| first_kernel_only | 404 | 185 | majority_group | 0.090  | 0.292 | 0.127 | 0.465 |
| first_kernel_only | 404 | 185 | M0 | 0.272 [0.147, 0.342] | 0.243 | 0.287 | 0.408 |
| first_kernel_only | 404 | 185 | M1 | 0.561 [0.444, 0.639] | 0.532 | 0.542 | 0.696 |
| first_kernel_only | 404 | 185 | M0+fw | 0.349 [0.256, 0.419] | 0.381 | 0.331 | 0.498 |
| first_kernel_only | 404 | 185 | M1+fw | 0.557 [0.439, 0.634] | 0.532 | 0.548 | 0.703 |
| full_crash | 77 | 51 | majority | 0.069  | 0.208 | 0.086 | 0.208 |
| full_crash | 77 | 51 | majority_group | 0.092  | 0.299 | 0.206 | 0.701 |
| full_crash | 77 | 51 | M0 | 0.117 [0.046, 0.206] | 0.117 | 0.248 | 0.649 |
| full_crash | 77 | 51 | M1 | 0.461 [0.313, 0.566] | 0.416 | 0.460 | 0.662 |
| full_crash | 77 | 51 | M0+fw | 0.239 [0.134, 0.374] | 0.247 | 0.254 | 0.390 |
| full_crash | 77 | 51 | M1+fw | 0.493 [0.343, 0.595] | 0.442 | 0.470 | 0.662 |

`majority`: the most frequent class of the training fold; `majority_group`: a class of the most frequent injector group of the training fold (only its group counts). Macro-F1 over the classes with ≥ 3 sites **in that subset**:

- all: addr, int, ld_data, move, pr, up, ur
- crash: addr, int, ld_data, move, pr, ur; excluded (rows kept in accuracy): up (1 site)
- full: addr, int, ld_data, move, pr, up, ur
- first_kernel_only: addr, int, move, pr, ur; excluded (rows kept in accuracy): up (1 site)
- full_crash: addr, int, ld_data, move, pr; excluded (rows kept in accuracy): ur (1 site)

### 3.2 Difference M1 − M0 (paired, same folds), site bootstrap

The last two rows of each subset are an ablation (secondary): M0+fw plus only the snapshot part of the black box (signature, harness.json, files: 72 features) or only the MMU-address part (15 features).

| subset | pair | Δ macro-F1 [95% CI] | P(Δ>0) | Δ accuracy [95% CI] | Δ group macro-F1 [95% CI] |
|---|---|---|---|---|---|
| all | M1 − M0 | 0.190 [0.128, 0.245] | 1.00 | 0.255 [0.196, 0.316] | 0.192 [0.118, 0.266] |
| all | M1+fw − M0+fw | 0.133 [0.066, 0.197] | 1.00 | 0.133 [0.077, 0.194] | 0.166 [0.097, 0.245] |
| all | M0+fw+snapshot − M0+fw | 0.068 [0.023, 0.115] | 1.00 | 0.073 [0.022, 0.131] | 0.097 [0.039, 0.159] |
| all | M0+fw+mmu_addr − M0+fw | 0.097 [0.046, 0.148] | 1.00 | 0.083 [0.036, 0.141] | 0.066 [0.022, 0.117] |
| crash | M1 − M0 | 0.308 [0.192, 0.419] | 1.00 | 0.291 [0.210, 0.366] | 0.239 [0.127, 0.423] |
| crash | M1+fw − M0+fw | 0.225 [0.132, 0.303] | 1.00 | 0.158 [0.079, 0.238] | 0.211 [0.115, 0.338] |
| crash | M0+fw+snapshot − M0+fw | 0.132 [0.045, 0.207] | 1.00 | 0.112 [0.035, 0.190] | 0.164 [0.065, 0.288] |
| crash | M0+fw+mmu_addr − M0+fw | 0.137 [0.063, 0.206] | 1.00 | 0.083 [0.024, 0.155] | 0.073 [0.016, 0.152] |
| full | M1 − M0 | 0.142 [0.085, 0.187] | 1.00 | 0.206 [0.144, 0.264] | 0.109 [0.052, 0.171] |
| full | M1+fw − M0+fw | 0.116 [0.030, 0.180] | 1.00 | 0.106 [0.049, 0.162] | 0.116 [0.014, 0.201] |
| full | M0+fw+snapshot − M0+fw | 0.004 [-0.020, 0.026] | 0.62 | 0.000 [-0.035, 0.034] | -0.010 [-0.036, 0.017] |
| full | M0+fw+mmu_addr − M0+fw | 0.152 [0.038, 0.210] | 1.00 | 0.131 [0.048, 0.224] | 0.086 [0.007, 0.160] |
| first_kernel_only | M1 − M0 | 0.289 [0.166, 0.418] | 1.00 | 0.290 [0.206, 0.383] | 0.256 [0.149, 0.447] |
| first_kernel_only | M1+fw − M0+fw | 0.208 [0.105, 0.295] | 1.00 | 0.151 [0.067, 0.242] | 0.216 [0.123, 0.353] |
| first_kernel_only | M0+fw+snapshot − M0+fw | 0.182 [0.076, 0.275] | 1.00 | 0.124 [0.033, 0.219] | 0.195 [0.095, 0.333] |
| first_kernel_only | M0+fw+mmu_addr − M0+fw | 0.073 [0.023, 0.137] | 1.00 | 0.050 [0.005, 0.096] | 0.057 [0.013, 0.131] |
| full_crash | M1 − M0 | 0.344 [0.176, 0.460] | 1.00 | 0.299 [0.208, 0.464] | 0.213 [0.034, 0.441] |
| full_crash | M1+fw − M0+fw | 0.254 [0.090, 0.351] | 1.00 | 0.195 [0.117, 0.286] | 0.216 [0.023, 0.417] |
| full_crash | M0+fw+snapshot − M0+fw | 0.037 [-0.043, 0.116] | 0.84 | 0.052 [-0.019, 0.154] | -0.003 [-0.088, 0.087] |
| full_crash | M0+fw+mmu_addr − M0+fw | 0.282 [0.013, 0.401] | 0.98 | 0.260 [0.018, 0.427] | 0.161 [-0.069, 0.368] |

Other fold seeds (1, 2, 3, 4, secondary check: the early-stopping split inside `fit` keeps seed 0): Δ macro-F1 M1 − M0.

| seed | all, no fw | all, fw | crash, no fw | crash, fw |
|---|---|---|---|---|
| 0 | 0.190 | 0.133 | 0.308 | 0.225 |
| 1 | 0.153 | 0.108 | 0.251 | 0.173 |
| 2 | 0.144 | 0.140 | 0.229 | 0.201 |
| 3 | 0.160 | 0.098 | 0.223 | 0.168 |
| 4 | 0.174 | 0.136 | 0.237 | 0.178 |

### 3.3 F1 per class and per injector group (all rows, and crash only)

**all**

| model | addr (121 sites) | int (155 sites) | ld_data (9 sites) | move (34 sites) | pr (25 sites) | up (4 sites) | ur (32 sites) |
|---|---|---|---|---|---|---|---|
| majority | 0.457 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| M0 | 0.249 | 0.211 | 0.094 | 0.216 | 0.163 | 0.000 | 0.339 |
| M1 | 0.672 | 0.379 | 0.286 | 0.375 | 0.464 | 0.000 | 0.429 |
| M0+fw | 0.477 | 0.260 | 0.200 | 0.341 | 0.214 | 0.000 | 0.391 |
| M1+fw | 0.660 | 0.389 | 0.345 | 0.361 | 0.520 | 0.103 | 0.436 |

| model | GPR | PR | UR | UP | ADDR |
|---|---|---|---|---|---|
| majority_group | 0.617 | 0.000 | 0.000 | 0.000 | 0.000 |
| M0 | 0.532 | 0.163 | 0.339 | 0.000 | 0.249 |
| M1 | 0.680 | 0.464 | 0.429 | 0.000 | 0.672 |
| M0+fw | 0.508 | 0.214 | 0.391 | 0.000 | 0.477 |
| M1+fw | 0.697 | 0.520 | 0.436 | 0.103 | 0.660 |

**crash**

| model | addr (72 sites) | int (108 sites) | ld_data (4 sites) | move (28 sites) | pr (11 sites) | ur (6 sites) |
|---|---|---|---|---|---|---|
| majority | 0.436 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| M0 | 0.271 | 0.227 | 0.105 | 0.227 | 0.078 | 0.522 |
| M1 | 0.659 | 0.445 | 0.545 | 0.404 | 0.597 | 0.624 |
| M0+fw | 0.480 | 0.279 | 0.286 | 0.368 | 0.109 | 0.481 |
| M1+fw | 0.667 | 0.446 | 0.615 | 0.389 | 0.613 | 0.620 |

| model | GPR | PR | UR | UP | ADDR |
|---|---|---|---|---|---|
| majority_group | 0.669 | 0.000 | 0.000 | 0.000 | 0.000 |
| M0 | 0.604 | 0.078 | 0.522 | 0.000 | 0.271 |
| M1 | 0.789 | 0.597 | 0.624 | 0.000 | 0.659 |
| M0+fw | 0.573 | 0.109 | 0.481 | 0.000 | 0.480 |
| M1+fw | 0.796 | 0.613 | 0.620 | 0.000 | 0.667 |

sfu (3 runs, 1 site, attention; F1 not estimated): OOF predictions M0: addr, int, int; M1: int, int, int; M0+fw: int, int, int; M1+fw: int, move, move.

Confusion, crash rows, row-normalised (M0+fw, then M1+fw):

| true \ pred | addr | int | ld_data | move | pr | up | ur | n |
|---|---|---|---|---|---|---|---|---|
| addr | **0.50** | 0.20 | 0.03 | 0.21 | 0.01 | 0.05 | 0.01 | 133 |
| int | 0.35 | **0.22** | 0.04 | 0.25 | 0.04 | 0.07 | 0.04 | 138 |
| ld_data | . | . | **0.75** | . | 0.25 | . | . | 4 |
| move | 0.26 | 0.13 | 0.01 | **0.41** | 0.11 | 0.03 | 0.05 | 95 |
| pr | . | 0.14 | 0.09 | 0.14 | **0.09** | . | 0.54 | 35 |
| up | . | . | . | . | . | **.** | 1.00 | 16 |
| ur | 0.04 | . | 0.02 | 0.15 | . | 0.20 | **0.59** | 54 |

| true \ pred | addr | int | ld_data | move | pr | up | ur | n |
|---|---|---|---|---|---|---|---|---|
| addr | **0.66** | 0.15 | 0.02 | 0.07 | 0.04 | 0.02 | 0.03 | 134 |
| int | 0.20 | **0.42** | 0.01 | 0.28 | 0.06 | . | 0.03 | 137 |
| ld_data | . | . | **1.00** | . | . | . | . | 4 |
| move | 0.16 | 0.43 | . | **0.37** | 0.03 | . | 0.01 | 94 |
| pr | . | . | 0.03 | . | **0.66** | 0.03 | 0.29 | 35 |
| up | . | . | . | . | . | **.** | 1.00 | 16 |
| ur | 0.02 | 0.02 | . | . | 0.02 | 0.20 | **0.74** | 54 |

### 3.4 SHAP of M1 on the crash rows

Final model on all rows with the median best iteration of the folds; TreeExplainer on the 484 crash rows; mean |SHAP| summed over the classes.

**M1+fw** (26 rounds, 124 features): black-box share of the total mean |SHAP| = 0.80; black-box features in the top 10: 9.

| rank | feature | mean abs SHAP | share |
|---|---|---|---|
| 1 | **f_bb_st_written_mean** | 0.972 | 0.096 |
| 2 | **f_bb_mmu_ham1_bit** | 0.694 | 0.068 |
| 3 | f_nv_lines | 0.669 | 0.066 |
| 4 | **f_bb_cnt_warps_partial** | 0.586 | 0.058 |
| 5 | **f_bb_st_last_written_frac** | 0.568 | 0.056 |
| 6 | **f_bb_mmu_dist_pages_log10** | 0.539 | 0.053 |
| 7 | **f_bb_mmu_ham_min** | 0.460 | 0.045 |
| 8 | **f_bb_sig_final_bbox_fill** | 0.392 | 0.039 |
| 9 | **f_bb_sig_stages_unwritten** | 0.368 | 0.036 |
| 10 | **f_bb_sig_stage_growth_log10** | 0.357 | 0.035 |
| 11 | fw_wl_spmv | 0.305 | 0.030 |
| 12 | **f_bb_mmu_log2** | 0.301 | 0.030 |
| 13 | fw_wl_attention | 0.294 | 0.029 |
| 14 | f_nv_mmu_access_virt_write | 0.283 | 0.028 |
| 15 | **f_bb_h_wrong_frac_harness** | 0.281 | 0.028 |

Black-box features, top 10 by rank: f_bb_st_written_mean (#1, 9.6%), f_bb_mmu_ham1_bit (#2, 6.8%), f_bb_cnt_warps_partial (#4, 5.8%), f_bb_st_last_written_frac (#5, 5.6%), f_bb_mmu_dist_pages_log10 (#6, 5.3%), f_bb_mmu_ham_min (#7, 4.5%), f_bb_sig_final_bbox_fill (#8, 3.9%), f_bb_sig_stages_unwritten (#9, 3.6%), f_bb_sig_stage_growth_log10 (#10, 3.5%), f_bb_mmu_log2 (#12, 3.0%)

**M1** (26 rounds, 117 features): black-box share of the total mean |SHAP| = 0.86; black-box features in the top 10: 9.

| rank | feature | mean abs SHAP | share |
|---|---|---|---|
| 1 | **f_bb_st_written_mean** | 1.036 | 0.104 |
| 2 | **f_bb_mmu_ham1_bit** | 0.788 | 0.079 |
| 3 | f_nv_lines | 0.762 | 0.076 |
| 4 | **f_bb_st_last_written_frac** | 0.587 | 0.059 |
| 5 | **f_bb_cnt_warps_partial** | 0.570 | 0.057 |
| 6 | **f_bb_mmu_dist_pages_log10** | 0.566 | 0.057 |
| 7 | **f_bb_mmu_ham_min** | 0.459 | 0.046 |
| 8 | **f_bb_mmu_log2** | 0.426 | 0.043 |
| 9 | **f_bb_sig_stage_growth_log10** | 0.409 | 0.041 |
| 10 | **f_bb_sig_stages_unwritten** | 0.375 | 0.038 |
| 11 | **f_bb_sig_final_bbox_fill** | 0.322 | 0.032 |
| 12 | **f_bb_sig_cnt_frac_missing** | 0.307 | 0.031 |
| 13 | f_nv_mmu_access_virt_write | 0.306 | 0.031 |
| 14 | **f_bb_mmu_dist_elems_log10** | 0.284 | 0.028 |
| 15 | **f_bb_h_wrong_frac_inter** | 0.252 | 0.025 |

Black-box features, top 10 by rank: f_bb_st_written_mean (#1, 10.4%), f_bb_mmu_ham1_bit (#2, 7.9%), f_bb_st_last_written_frac (#4, 5.9%), f_bb_cnt_warps_partial (#5, 5.7%), f_bb_mmu_dist_pages_log10 (#6, 5.7%), f_bb_mmu_ham_min (#7, 4.6%), f_bb_mmu_log2 (#8, 4.3%), f_bb_sig_stage_growth_log10 (#9, 4.1%), f_bb_sig_stages_unwritten (#10, 3.8%), f_bb_sig_final_bbox_fill (#11, 3.2%)

## 3b. Leakage check

Same features, cache and training settings as above (`fit` of `train_gbdt.py`, StratifiedGroupKFold(5) by site, seed 0); the comparisons are retrained on their rows, with new folds, and use the same site bootstrap (1000 resamples).

### 3b.1 Can the black box tell the job?

A GBDT predicts the job id (13 classes) from one feature set at a time. Why it matters: several workloads are split over jobs that hold *different strata* (cnn_v2: int / move / addr in 3 jobs; attention, spmv, stencil2d in 2 parts each, plus the first_kernel_only attention job), so a feature that identifies the job inside a workload partly identifies the label. Identifying the *workload* is not leakage by itself (fw_ gives it anyway).

**crash rows** (484 rows, 13 jobs, 231 sites; 6 sites occur in more than one job). Baselines: majority job 0.318; majority job of the row's workload (an oracle that knows the workload) 0.808 overall, 0.503 on the 187 rows of the multi-job workloads (attention, cnn_v2, spmv, stencil2d).

| features | n | job accuracy | balanced acc. | workload of the predicted job correct | job accuracy, multi-job workloads | top SHAP features |
|---|---|---|---|---|---|---|
| black box (all f_bb_) | 87 | 0.802 | 0.587 | 0.971 | 0.487 | f_bb_sig_abft_bad_cols, f_bb_h_wrong_frac_inter, f_bb_sig_stages_unwritten, f_bb_sig_final_log10_bad |
| MMU/alloc only (f_bb_mmu_) | 15 | 0.105 | 0.127 | 0.200 | 0.096 | f_bb_mmu_log2, f_bb_mmu_dist_pages_log10, f_bb_mmu_ham1_bit, f_bb_mmu_dist_elems_log10 |
| snapshot only | 72 | 0.800 | 0.566 | 0.946 | 0.481 | f_bb_sig_abft_bad_cols, f_bb_h_wrong_frac_inter, f_bb_sig_stages_unwritten, f_bb_sig_final_log10_bad |
| reference: M0 (no fw) | 30 | 0.165 | 0.157 | 0.258 | 0.257 | f_nv_lines, f_nv_mmu_access_virt_read, f_nv_mmu_type_invalid_pde, f_nv_mmu_access_virt_write |

Per multi-job workload, job accuracy (oracle-workload majority baseline in brackets):

| features | attention (113 rows, 3 jobs) | cnn_v2 (51 rows, 3 jobs) | spmv (20 rows, 2 jobs) | stencil2d (3 rows, 2 jobs) |
|---|---|---|---|---|
| black box (all f_bb_) | 0.460 (0.522) | 0.490 (0.412) | 0.600 (0.700) | 0.667 (0.000) |
| MMU/alloc only (f_bb_mmu_) | 0.053 (0.522) | 0.118 (0.412) | 0.300 (0.700) | 0.000 (0.000) |
| snapshot only | 0.487 (0.522) | 0.471 (0.412) | 0.450 (0.700) | 0.667 (0.000) |
| reference: M0 (no fw) | 0.319 (0.522) | 0.118 (0.412) | 0.300 (0.700) | 0.000 (0.000) |

**all rows** (689 rows, 13 jobs, 381 sites; 6 sites occur in more than one job). Baselines: majority job 0.224; majority job of the row's workload (an oracle that knows the workload) 0.713 overall, 0.495 on the 392 rows of the multi-job workloads (attention, cnn_v2, spmv, stencil2d).

| features | n | job accuracy | balanced acc. | workload of the predicted job correct | job accuracy, multi-job workloads | top SHAP features |
|---|---|---|---|---|---|---|
| black box (all f_bb_) | 87 | 0.643 | 0.522 | 0.819 | 0.372 | f_bb_sig_abft_bad_cols, f_bb_sig_final_log10_bad, f_bb_sig_final_pattern_row, f_bb_sig_stages_unwritten |
| MMU/alloc only (f_bb_mmu_) | 15 | 0.158 | 0.166 | 0.241 | 0.166 | f_bb_mmu_log2, f_bb_mmu_dist_pages_log10, f_bb_mmu_dist_elems_log10, f_bb_mmu_ham1_bit |
| snapshot only | 72 | 0.585 | 0.474 | 0.761 | 0.270 | f_bb_sig_abft_bad_cols, f_bb_sig_stages_unwritten, f_bb_sig_final_log10_bad, f_bb_sig_final_pattern_row |
| reference: M0 (no fw) | 30 | 0.229 | 0.238 | 0.341 | 0.298 | f_nv_lines, f_out_crash, f_nv_mmu_access_virt_read, f_nv_mmu_type_invalid_pde |

Per multi-job workload, job accuracy (oracle-workload majority baseline in brackets):

| features | attention (203 rows, 3 jobs) | cnn_v2 (51 rows, 3 jobs) | spmv (92 rows, 2 jobs) | stencil2d (46 rows, 2 jobs) |
|---|---|---|---|---|
| black box (all f_bb_) | 0.379 (0.399) | 0.392 (0.412) | 0.283 (0.717) | 0.500 (0.565) |
| MMU/alloc only (f_bb_mmu_) | 0.172 (0.399) | 0.098 (0.412) | 0.207 (0.717) | 0.130 (0.565) |
| snapshot only | 0.291 (0.399) | 0.412 (0.412) | 0.065 (0.717) | 0.435 (0.565) |
| reference: M0 (no fw) | 0.325 (0.399) | 0.118 (0.412) | 0.348 (0.717) | 0.283 (0.565) |

On all rows the timeouts (only in full jobs, black box NaN) tell full from first_kernel_only jobs by construction; the crash rows are the fair test.

### 3b.2 M0+fw vs M1+fw without cnn_v2

Rows: 638 (433 crashes), 354 sites, workloads attention, gemm_smem, gemm_tc, reduce, spmv, stencil2d. Sites per class: addr 113, int 141, ld_data 9, move 29, pr 25, sfu 1, up 4, ur 32.

| subset | rows | sites | classes in macro-F1 | model | macro-F1 [95% CI] | accuracy | group macro-F1 |
|---|---|---|---|---|---|---|---|
| all | 635 | 353 | addr,int,ld_data,move,pr,up,ur | M0+fw | 0.277 [0.217, 0.339] | 0.345 | 0.315 |
| all | 635 | 353 | addr,int,ld_data,move,pr,up,ur | M1+fw | 0.439 [0.373, 0.506] | 0.506 | 0.477 |
| crash | 430 | 203 | addr,int,ld_data,move,pr,ur (excl. up) | M0+fw | 0.339 [0.231, 0.423] | 0.349 | 0.316 |
| crash | 430 | 203 | addr,int,ld_data,move,pr,ur (excl. up) | M1+fw | 0.580 [0.469, 0.660] | 0.537 | 0.512 |
| full | 282 | 201 | addr,int,ld_data,move,pr,up,ur | M0+fw | 0.245 [0.191, 0.312] | 0.312 | 0.309 |
| full | 282 | 201 | addr,int,ld_data,move,pr,up,ur | M1+fw | 0.368 [0.305, 0.430] | 0.443 | 0.420 |
| first_kernel_only | 353 | 158 | addr,int,move,pr,ur (excl. up) | M0+fw | 0.361 [0.244, 0.444] | 0.371 | 0.327 |
| first_kernel_only | 353 | 158 | addr,int,move,pr,ur (excl. up) | M1+fw | 0.575 [0.451, 0.661] | 0.555 | 0.525 |

| subset | pair | Δ macro-F1 [95% CI] | P(Δ>0) | Δ accuracy [95% CI] | Δ group macro-F1 [95% CI] | Δ macro-F1, fold seeds 1,2,3,4 |
|---|---|---|---|---|---|---|
| all | M1+fw − M0+fw | 0.162 [0.108, 0.210] | 1.00 | 0.161 [0.112, 0.209] | 0.162 [0.111, 0.206] | +0.144, +0.129, +0.116, +0.140 |
| crash | M1+fw − M0+fw | 0.241 [0.162, 0.317] | 1.00 | 0.188 [0.121, 0.263] | 0.196 [0.121, 0.318] | +0.168, +0.212, +0.179, +0.211 |
| full | M1+fw − M0+fw | 0.123 [0.050, 0.176] | 1.00 | 0.131 [0.081, 0.183] | 0.111 [0.046, 0.174] | +0.129, +0.045, +0.082, +0.092 |
| first_kernel_only | M1+fw − M0+fw | 0.214 [0.123, 0.289] | 1.00 | 0.184 [0.103, 0.274] | 0.197 [0.113, 0.317] | +0.178, +0.239, +0.169, +0.228 |

### 3b.3 Full jobs only: MMU/alloc vs snapshot

Rows: 282 (77 crashes), 201 sites, workloads attention, spmv, stencil2d. Sites per class: addr 65, int 67, ld_data 9, move 10, pr 20, up 3, ur 27.

| subset | rows | sites | classes in macro-F1 | model | macro-F1 [95% CI] | accuracy | group macro-F1 |
|---|---|---|---|---|---|---|---|
| all | 282 | 201 | addr,int,ld_data,move,pr,up,ur | M0+fw | 0.231 [0.182, 0.286] | 0.252 | 0.315 |
| all | 282 | 201 | addr,int,ld_data,move,pr,up,ur | M1+fw | 0.323 [0.261, 0.390] | 0.362 | 0.419 |
| all | 282 | 201 | addr,int,ld_data,move,pr,up,ur | M0+fw+snapshot | 0.228 [0.179, 0.283] | 0.252 | 0.315 |
| all | 282 | 201 | addr,int,ld_data,move,pr,up,ur | M0+fw+mmu_addr | 0.344 [0.285, 0.417] | 0.401 | 0.382 |
| crash | 77 | 51 | addr,int,ld_data,move,pr (excl. ur) | M0+fw | 0.231 [0.124, 0.345] | 0.195 | 0.220 |
| crash | 77 | 51 | addr,int,ld_data,move,pr (excl. ur) | M1+fw | 0.312 [0.190, 0.423] | 0.273 | 0.311 |
| crash | 77 | 51 | addr,int,ld_data,move,pr (excl. ur) | M0+fw+snapshot | 0.191 [0.092, 0.297] | 0.182 | 0.202 |
| crash | 77 | 51 | addr,int,ld_data,move,pr (excl. ur) | M0+fw+mmu_addr | 0.390 [0.260, 0.522] | 0.364 | 0.253 |

| subset | pair | Δ macro-F1 [95% CI] | P(Δ>0) | Δ accuracy [95% CI] | Δ group macro-F1 [95% CI] | Δ macro-F1, fold seeds 1,2,3,4 |
|---|---|---|---|---|---|---|
| all | M0+fw+mmu_addr − M0+fw | 0.113 [0.058, 0.164] | 1.00 | 0.149 [0.091, 0.206] | 0.067 [0.015, 0.124] | +0.053, +0.065, +0.035, +0.091 |
| all | M0+fw+snapshot − M0+fw | -0.002 [-0.028, 0.024] | 0.47 | 0.000 [-0.028, 0.027] | 0.000 [-0.026, 0.028] | -0.025, -0.006, -0.006, -0.012 |
| all | M0+fw+mmu_addr − M0+fw+snapshot | 0.116 [0.059, 0.166] | 1.00 | 0.149 [0.084, 0.208] | 0.066 [0.014, 0.124] | +0.077, +0.070, +0.041, +0.102 |
| all | M1+fw − M0+fw | 0.092 [0.041, 0.141] | 1.00 | 0.110 [0.056, 0.165] | 0.104 [0.023, 0.182] | +0.034, +0.055, +0.039, +0.069 |
| crash | M0+fw+mmu_addr − M0+fw | 0.159 [0.026, 0.269] | 0.99 | 0.169 [0.056, 0.241] | 0.033 [-0.092, 0.164] | +0.176, +0.124, -0.013, +0.166 |
| crash | M0+fw+snapshot − M0+fw | -0.040 [-0.151, 0.046] | 0.19 | -0.013 [-0.113, 0.073] | -0.018 [-0.145, 0.070] | -0.090, -0.086, -0.085, -0.088 |
| crash | M0+fw+mmu_addr − M0+fw+snapshot | 0.199 [0.078, 0.315] | 1.00 | 0.182 [0.056, 0.286] | 0.050 [-0.035, 0.169] | +0.266, +0.210, +0.072, +0.254 |
| crash | M1+fw − M0+fw | 0.081 [-0.065, 0.191] | 0.87 | 0.078 [-0.019, 0.170] | 0.091 [-0.148, 0.286] | +0.123, +0.059, -0.012, +0.104 |

- **Job from the black box (crashes): accuracy 0.80 vs majority 0.32, but it is the workload**: the predicted job has the right workload in 97% of the crashes, and an oracle that knows the workload and says its majority job already gets 0.81. Inside the multi-job workloads the black box gets 0.49 against 0.50 for that oracle: no sign that it tells apart the jobs of one workload (the ones that hold different strata). Single exception within noise: cnn_v2, 0.49 vs 0.41 on 51 rows. Caveat: the probe has to find the workload too, so it is slightly disadvantaged against the oracle.
- **MMU/alloc features do not identify the job, not even the workload**: job accuracy 0.11 (below the majority 0.32), right workload in 20% of the crashes. Their gain is therefore not a job or workload shortcut.
- **Without cnn_v2** (the workload whose 3 jobs are 3 strata) the gain holds: crashes, M1+fw − M0+fw = +0.241 [+0.162, +0.317].
- **Full jobs only, retrained**: MMU/alloc added to M0+fw +0.159 [+0.026, +0.269] on the crashes, +0.113 [+0.058, +0.164] on all rows; snapshot added -0.040 [-0.151, +0.046] on the crashes (negative in all 4 other fold seeds), -0.002 [-0.028, +0.024] on all rows; MMU/alloc − snapshot +0.199 [+0.078, +0.315]. The full black box on the full crashes: +0.081 [-0.065, +0.191], not significant: on the clean injector the snapshot features add only noise to the MMU ones (77 crashes, 51 sites).
- Reading: no leakage found through the job. The MMU/alloc gain survives every check; the snapshot gain is seen only with the first_kernel_only jobs and does not appear on the full jobs, so it should not be claimed yet.

## 4. How reliable is this

- The unit of evidence is the site, not the run: 381 sites for 689 runs; runs of one site share the instruction and mostly the outcome mechanism. Sites per class: addr 121, int 155, ld_data 9, move 34, pr 25, sfu 1, up 4, ur 32.
- up (4 sites, 2 workloads; 1 among the crashes, 16 of its 16 crash runs from one site) and ld_data (9 sites, spmv only; 4 among the crashes) have per-class F1 decided by a handful of sites; with 5 folds, some fold has no up site at all (sites per fold above). sfu (1 site) is not estimated. Per-class F1 of classes with < 10 sites should not be read as a number.
- Single-workload classes (ld_data: spmv) are confounded with the workload: with fw_ the model can learn 'spmv ⇒ ld_data'.
- The full subset (fixed injector) has 77 crashes and 205 timeouts; the first_kernel_only subset is crash-only and its injections are all in the first kernel, so stage-position features (first wrong stage, last stage with data) are biased there.
- The site bootstrap resamples whole sites (with their runs) from the OOF predictions; it does not refit the models, so it captures the sampling of sites but not the variance of the training; the fold-seed check gives an idea of the latter.
- No tuning; near-default parameters (as `train_gbdt.py`). Early stopping on a site-grouped sixth of each training fold (classes with few sites may be missing from that sixth).

## 5. Known limits

- Timeouts have no black box (no harness.json, no snapshot: the process is killed); only the MMU-address features exist for them.
- Goldens are not in the artifacts: every comparison with the golden comes from the signature or from harness.json (board side); from the files only written / not written (sentinel) is used.
- Compressed outputs (`wrong-*.bin`) make the written state of the listed words of non-counter buffers unknown; counts are recovered from the signature, positions are lower bounds (see 2.1).
- The GPU does not record the last address written; the MMU fault page (4 KiB) is the only address, in about half of the runs. Writes just outside a buffer (within its 256 B canary) are seen only by the canaries.
- dmesg can carry lines of the previous run; the fault address of 1 rows repeats the previous row's (kept, marked).
- HARNESS buffers (counters, ABFT vectors) are not workload outputs; rows where the fault or the wrong words are there are marked.
- first_kernel_only jobs: the snapshot sees all kernels but the injection is in the first only; first wrong stage and stage positions are biased.
- Stage order = allocation order (as `signature.py`); for spmv the per-iteration buffers interleave with partials/norms, so it is only approximately the launch order.

