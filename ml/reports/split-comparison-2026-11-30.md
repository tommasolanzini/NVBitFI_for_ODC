# Split comparison (2026-11-30)

Script: `ml/split_comparison.py` (CPU only). Numbers: `ml/reports/split-comparison-{v1,v2}-2026-11-30.json`.
Out-of-fold posteriors: `ml/reports/split/`. Logs: `logs/split-comparison-2026-11-30/`.

**Data**
- **v1:** final-2026-11-05, train split, 22,217 visible runs. Model A+xid. Quantification on the 5 small apps.
- **v2:** pilot only (6,612 visible runs, about 100 runs per workload and class). Model A+xid+v2, 7 workloads.
- The full campaign is not included yet. Rerun with `STAGE1_V2=... V2_TAG=... V2_ROOTS=pilot:full` when the interim dataset exists.

**Model and protocol** are the same in every variant: features, LightGBM parameters, seed and 5 folds. Only the split and the weights change.

**Variants**

| Variant | Split | Weights |
|---|---|---|
| site | Site-grouped folds (the reference); calibration/pool split by site | none |
| a) run | Random by run, stratified by class, no groups | none |
| b) run_w | As a) | Liveness weights inside each class, in training, in the test metrics and in the calibration (soft/hard confusion matrices, EM calibrator) |
| c) wl_run_w | One model per workload, split b) | As b) |

**Weights**
- The weight is bits × time; in v2 it is also multiplied by the sampling weight of the site-stratified draw.
- A run without a weight (memory, addr) gets the mean of its (workload, class).
- Weights are normalised to mean 1 inside each (workload, class), so class totals, balanced weights and priors are unchanged.

**Quantification**
- Realistic scenario: physical proportions, N = 1000 events per campaign, events drawn with the site weights.
- At most 150 calibration rows per class.
- 20 calibration splits × 200 campaigns per cell, by site for "site" and by run for a) to c).
- Values are means over the cells. No interval is computed per variant: the differences below 0.03 TV are within the cell-to-cell spread.

## 1. Weighted coverage

The table gives the share of each class's weight (bits × time) that falls on sites with at least 20 or at least 5 runs.
- A site is the static kernel+PC for registers, and the 128-byte line for memory.
- Runs are counted over all outcomes. Visible runs are SDC, crash and timeout.
- Values are means over the workloads of the class, each workload weighing 1.

| class | v1 ≥20 | v1 ≥5 | v1 ≥5 visible | v2 ≥20 | v2 ≥5 | v2 ≥5 visible |
|---|---|---|---|---|---|---|
| addr | 0.66 | 0.97 | 0.88 | 0.00 | 0.31 | 0.18 |
| fp32 | 0.29 | 0.88 | 0.75 | 0.20 | 0.24 | 0.20 |
| fp16 | – | – | – | 0.57 | 1.00 | 0.29 |
| fp64 | – | – | – | 0.00 | 0.00 | 0.00 |
| int | 0.12 | 0.81 | 0.79 | 0.00 | 0.09 | 0.09 |
| ld_const | 0.05 | 0.67 | 0.67 | 0.00 | 0.64 | 0.50 |
| ld_data | 0.28 | 0.86 | 0.72 | 0.04 | 0.26 | 0.23 |
| move | 0.00 | 0.43 | 0.33 | 0.00 | 0.10 | 0.07 |
| sfu | 1.00 | 1.00 | 1.00 | 0.71 | 0.93 | 0.91 |
| tc | 0.33 | 0.33 | 0.33 | 0.00 | 0.64 | 0.27 |
| pr | 1.00 | 1.00 | 0.68 | 0.00 | 0.50 | 0.44 |
| up | 0.50 | 0.61 | 0.61 | 0.38 | 0.98 | 0.78 |
| ur | 0.97 | 0.98 | 0.36 | 0.00 | 0.30 | 0.10 |
| mem_global | 0.00 | 0.03 | 0.00 | 0.00 | 0.00 | 0.00 |
| mem_shared | 1.00 | 1.00 | 1.00 | 0.32 | 0.74 | 0.48 |

- **v1** has a few hundred to thousands of runs per class. Most weight is on sites with ≥5 runs, but in most register classes less than a third is on sites with ≥20.
- **The v2 pilot** has about 100 runs per (workload, class), spread over the site strata. Most weight is on sites with fewer than 5 runs, and almost nothing reaches 20. The full campaign (cap 1000 runs per cell) will raise these numbers. This table is the pilot baseline.
- **Memory has almost no line with ≥5 runs in either campaign.** The words are drawn uniformly, so memory sites are effectively single-run.
- **A single site often carries a large share of a class.** Examples of sites with < 20 runs:

| campaign | workload | class | site | runs (visible) | share of class weight |
|---|---|---|---|---|---|
| v1 | gemm_n1024 | ld_const | gemm_core 0x220 | 9 (9) | 1.00 |
| v1 | gemm_n1024 / n2048 | tc | gemm_tc 0x940 / 0x600 | 1 (1) | 1.00 |
| v1 | ptr_chase | int | k_walk 0x60 | 8 (8) | 0.97 |
| v1 | shm_stencil | move | 0x10 | 11 (11) | 0.90 |
| v1 | gemm | up | gemm_tc 0x150 | 4 (4) | 0.78 |
| v2 | reduce | ld_data | reduce_partial 0x190 | 3 (3) | 0.97 |
| v2 | reduce | fp32 | reduce_partial 0x200 | 3 (0) | 0.96 |
| v2 | attention | up | gemm_wmma 0x3e0 | 7 (7) | 0.86 |
| v2 | spmv | ur | 0x90 | 2 (0) | 0.73 |
| v2 | spmv | up | norm_partial 0xa90 | 10 (0) | 0.69 |
| v2 | gemm_smem | ld_const | 0x4f0 | 10 (0) | 0.66 |

  The liveness weight is heavy-tailed. The Kish effective sample size of the weights inside a (workload, class), as a share of its rows, is:
  - v1: median 0.83, 10th percentile 0.20;
  - v2: median 0.45, 10th percentile 0.12.

  So the weighted variants b) and c) learn from, and are tested on, far fewer effective runs than they have.

## 2. Stage 1

Macro-F1 / accuracy on SDC and crash rows, unweighted (u) and liveness-weighted (w).

| | v1 SDC F1 u / w | v1 SDC acc u / w | v1 crash F1 u / w | v1 crash acc u / w |
|---|---|---|---|---|
| site | 0.372 / 0.362 | 0.423 / 0.422 | 0.269 / 0.303 | 0.443 / 0.487 |
| a) run | 0.512 / 0.510 | 0.592 / 0.592 | 0.442 / 0.467 | 0.617 / 0.612 |
| b) run_w | 0.506 / 0.515 | 0.594 / 0.602 | 0.419 / 0.465 | 0.584 / 0.616 |
| c) wl_run_w | 0.477 / 0.487 | 0.561 / 0.571 | 0.324 / 0.382 | 0.441 / 0.500 |

| | v2 SDC F1 u / w | v2 SDC acc u / w | v2 crash F1 u / w | v2 crash acc u / w |
|---|---|---|---|---|
| site | 0.345 / 0.352 | 0.411 / 0.413 | 0.238 / 0.187 | 0.272 / 0.186 |
| a) run | 0.481 / 0.493 | 0.541 / 0.547 | 0.322 / 0.290 | 0.371 / 0.315 |
| b) run_w | 0.426 / 0.511 | 0.503 / 0.569 | 0.313 / 0.317 | 0.320 / 0.313 |
| c) wl_run_w | 0.415 / 0.481 | 0.495 / 0.542 | 0.279 / 0.316 | 0.301 / 0.337 |

Difference from the site split, on the same metric (b and c compared on the weighted metric):

| | v1 SDC F1 | v1 crash F1 | v2 SDC F1 | v2 crash F1 |
|---|---|---|---|---|
| a) run | +0.14 | +0.17 | +0.14 | +0.08 |
| b) run_w (w) | +0.15 | +0.16 | +0.16 | +0.13 |
| c) wl_run_w (w) | +0.13 | +0.08 | +0.13 | +0.13 |

**Leakage.** Share of test rows that have, in the training folds, a run of the same site, or an identical one (same site, same register and bit; for memory, same word and bit):

| | v1 same site | v1 identical | v2 same site | v2 identical |
|---|---|---|---|---|
| site | 0 | 0 | 0 | 0 |
| a), b) | 0.86 (SDC 0.85, crash 0.91) | 0.53 | 0.72 (SDC 0.71, crash 0.75) | 0.23 |
| c) | 0.87 | 0.53 | 0.72 | 0.23 |

In v1 more than half of the test runs have an identical twin in training. The v1 draw is per dynamic instance and the hot sites have few registers and bits. In v2 the share is 0.23, because the site-stratified draw spreads the runs.

**The per-workload model (c) does not help.** It loses 0.08–0.10 crash F1 in v1 against b). In gemm_smem, fp16 (1 row) had too few rows for a model and was predicted by fold 0.

## 3. Quantification

Realistic total variation (TV), mean over the cells. The splits are by site for "site" and by run for a) to c).

| | v1 SDC PACC | v1 SDC EM | v1 SDC group EM | v1 crash PACC | v1 crash EM | v1 crash group EM |
|---|---|---|---|---|---|---|
| site | 0.242 | 0.211 | 0.141 | 0.353 | 0.330 | 0.084 |
| a) run | 0.205 | 0.181 | 0.122 | 0.344 | 0.286 | 0.104 |
| b) run_w | 0.195 | 0.153 | 0.104 | 0.297 | 0.261 | 0.083 |
| c) wl_run_w | 0.175 | 0.154 | 0.098 | 0.294 | 0.280 | 0.101 |

| | v2 SDC PACC | v2 SDC EM | v2 SDC group EM | v2 crash PACC | v2 crash EM | v2 crash group EM |
|---|---|---|---|---|---|---|
| site | 0.259 | 0.242 | 0.132 | 0.539 | 0.514 | 0.276 |
| a) run | 0.268 | 0.265 | 0.141 | 0.533 | 0.564 | 0.347 |
| b) run_w | 0.254 | 0.251 | 0.140 | 0.542 | 0.568 | 0.291 |
| c) wl_run_w | 0.260 | 0.285 | 0.159 | 0.519 | 0.541 | 0.269 |

Mean absolute error per a-priori group (EM), in the order site / a / b / c:

| group | v1 SDC | v1 crash | v2 SDC | v2 crash |
|---|---|---|---|---|
| datapath | 0.116 / 0.098 / 0.087 / 0.080 | 0.090 / 0.149 / 0.109 / 0.138 | 0.091 / 0.100 / 0.106 / 0.114 | 0.240 / 0.285 / 0.178 / 0.171 |
| address (SDC), address computation (crash) | 0.063 / 0.041 / 0.043 / 0.034 | 0.071 / 0.053 / 0.045 / 0.051 | 0.044 / 0.046 / 0.062 / 0.057 | 0.262 / 0.327 / 0.269 / 0.245 |
| control | 0.017 / 0.022 / 0.025 / 0.026 | – | 0.053 / 0.053 / 0.042 / 0.039 | 0.073 / 0.167 / 0.138 / 0.125 |
| uniform | 0.025 / 0.013 / 0.011 / 0.014 | 0.036 / 0.022 / 0.023 / 0.028 | 0.008 / 0.016 / 0.007 / 0.004 | 0.144 / 0.149 / 0.158 / 0.149 |
| mem_global | 0.055 / 0.073 / 0.040 / 0.048 | 0.034 / 0.216 / 0.164 / 0.204 | 0.049 / 0.049 / 0.051 / 0.071 | – |
| mem_shared | 0.088 / 0.046 / 0.073 / 0.040 | – | 0.038 / 0.039 / 0.037 / 0.057 | – |

Per class, the largest errors stay the same in every split:
- **SDC:** int (v1 0.06–0.09, v2 0.10–0.11) and the datapath mix.
- **Crash:** addr and int (v1 0.17–0.25, v2 0.22–0.42).
- Per-class values are in the JSON (`quant.<oc>.EM.per_class`).

## Findings

1. **The random split inflates stage 1 by 0.08 to 0.17 macro-F1.** It is not a better model. 72–86% of the test runs have a training run of the same site, and in v1 53% have an identical one. The site split is the honest number for a beam campaign that hits sites the FI never sampled.
2. **Quantification barely moves.** The changes are about −0.06 to +0.05 TV, against +0.14 F1 in stage 1. PACC and EM correct with a calibration matrix taken from the same split as the events, so leakage favours both sides of the calibration. Only v1 gains with b) and c) (EM TV −0.06 on SDC, −0.05 to −0.07 on crash). v2 does not gain, and its crash cells get worse with random splits (EM 0.51 → 0.56). Given the cell-to-cell spread, the realistic TV is robust to the choice of split, and the site split is not what makes the v2 crash cells bad.
3. **Liveness weights (b) change the weighted metrics more than the unweighted ones.** On v2 SDC, unweighted F1 drops 0.06 while weighted F1 rises 0.02. The model follows the heavy runs, and the effective sample size of the weights is low. Either way the weighted numbers stand on few effective runs.
4. **A model per workload (c) is no better than one global model.** It loses on crash (v1 −0.08 to −0.10 F1 against b) and is equal on quantification within noise.
5. **Coverage is the bottleneck, not the split.** In the v2 pilot most of each class's weight sits on sites with fewer than 5 runs, and single sites carry 60–97% of some classes. The full campaign (cap 1000 runs per cell) should raise the ≥5 and ≥20 shares. Repeat this analysis on the interim dataset (pilot + full) to see whether the site-split penalty shrinks.
