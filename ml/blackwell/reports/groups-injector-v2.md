# Stage 1 on coarse groups: injector vs mitigation (v2 final, A+xid+v2)

CPU only, no campaign and no retraining: `ml/blackwell/groups_injector_v2.py`. Input: the out-of-fold posteriors of the v2 final dataset (pilot + full campaign + register top-up), variant A+xid+v2, site split (StratifiedGroupKFold by site, `ml/blackwell/train_v2.py`): `ml/blackwell/reports/oof_v2-final_A_xid_v2.parquet`, 42853 visible rows. Per event, the probability of a group is the sum of the probabilities of its fine classes; the predicted group is the argmax of those sums. SDC rows (`f_out_sdc = 1`) and crash + timeout rows separately.

Groupings:

- **INJECTOR**: GPR = {fp32, fp16, fp64, int, move, ld_data, ld_const, tc, sfu}; PR = {pr}; UR = {ur}; UP = {up}; ADDR = {addr}; MEM_G = {mem_global}; MEM_S = {mem_shared}
- **MITIGATION (`GROUPS`)**: datapath = {fp32, fp64, fp16, int, move, tc, sfu, ld_data, ld_const}; control = {pr, up}; uniform = {ur}; address = {addr}; mem_global = {mem_global}; mem_shared = {mem_shared}
- **MITIGATION crash (`GROUPS_CRASH`)**: datapath = {fp32, fp64, fp16, move, tc, sfu, ld_data}; address_computation = {addr, int, ld_const}; control = {pr, up}; uniform = {ur}; mem_global = {mem_global}; mem_shared = {mem_shared}

The trained classes are addr, fp16, fp32, fp64, int, ld_const, ld_data, mem_global, mem_shared, move, pr, sfu, tc, up, ur; every one falls in exactly one group of each grouping.

## 1. Classification

Macro-F1 over the groups present in the subset. *Majority* = always predict the most frequent group of the subset. *Fine argmax* = argmax over the fine classes, then mapped to its group (for reference: the sum of probabilities is the rule asked for).

| subset | grouping | groups | rows | accuracy | macro-F1 | majority: group acc. / macro-F1 | fine argmax acc. / macro-F1 |
|---|---|---|---|---|---|---|---|
| SDC | INJECTOR | 7 | 31452 | 0.700 | 0.488 | GPR 0.624 / 0.110 | 0.628 / 0.520 |
| SDC | MITIGATION | 6 | 31452 | 0.701 | 0.509 | datapath 0.624 / 0.128 | 0.629 / 0.524 |
| CRASH | INJECTOR | 6 | 11401 | 0.590 | 0.387 | GPR 0.554 / 0.119 | 0.531 / 0.412 |
| CRASH | MITIGATION | 5 | 11401 | 0.598 | 0.471 | datapath 0.554 / 0.143 | 0.539 / 0.492 |
| CRASH | MITIGATION crash | 5 | 11401 | 0.604 | 0.473 | address_computation 0.629 / 0.154 | 0.554 / 0.483 |
| SDC | fine classes (reference) | 15 | 31452 | 0.399 | 0.385 | ld_data 0.165 / 0.019 | – |
| CRASH | fine classes (reference) | 11 | 11401 | 0.336 | 0.258 | int 0.327 / 0.045 | – |

### SDC, INJECTOR

F1 per group (rows): GPR 0.816 (19624), PR 0.170 (3451), UR 0.541 (1444), UP 0.524 (1809), ADDR 0.214 (2246), MEM_G 0.711 (1284), MEM_S 0.438 (1594)

Confusion, normalised by row (true group, rows in brackets); · = below 0.005:

| true \ pred | GPR | PR | UR | UP | ADDR | MEM_G | MEM_S |
|---|---|---|---|---|---|---|---|
| GPR (19624) | 0.93 | 0.02 | · | 0.01 | 0.01 | 0.02 | 0.02 |
| PR (3451) | 0.89 | 0.10 | · | · | · | · | · |
| UR (1444) | 0.16 | · | 0.57 | 0.27 | · | · | · |
| UP (1809) | 0.15 | · | 0.39 | 0.47 | · | · | · |
| ADDR (2246) | 0.84 | 0.01 | 0.01 | 0.01 | 0.13 | · | 0.01 |
| MEM_G (1284) | 0.25 | · | · | · | · | 0.74 | 0.01 |
| MEM_S (1594) | 0.65 | · | · | · | · | · | 0.35 |

### SDC, MITIGATION

F1 per group (rows): datapath 0.817 (19624), control 0.335 (5260), uniform 0.539 (1444), address 0.214 (2246), mem_global 0.711 (1284), mem_shared 0.438 (1594)

Confusion, normalised by row (true group, rows in brackets); · = below 0.005:

| true \ pred | datapath | control | uniform | address | mem_global | mem_shared |
|---|---|---|---|---|---|---|
| datapath (19624) | 0.93 | 0.03 | · | 0.01 | 0.02 | 0.02 |
| control (5260) | 0.63 | 0.24 | 0.13 | · | · | · |
| uniform (1444) | 0.15 | 0.29 | 0.56 | · | · | · |
| address (2246) | 0.84 | 0.02 | 0.01 | 0.13 | · | 0.01 |
| mem_global (1284) | 0.25 | · | · | · | 0.74 | 0.01 |
| mem_shared (1594) | 0.65 | · | · | · | · | 0.35 |

### CRASH, INJECTOR

F1 per group (rows): GPR 0.734 (6316), PR 0.034 (587), UR 0.256 (2071), UP 0.172 (355), ADDR 0.301 (2046), MEM_G 0.824 (26)

Confusion, normalised by row (true group, rows in brackets); · = below 0.005:

| true \ pred | GPR | PR | UR | UP | ADDR | MEM_G |
|---|---|---|---|---|---|---|
| GPR (6316) | 0.93 | · | 0.03 | 0.01 | 0.03 | · |
| PR (587) | 0.70 | 0.02 | 0.12 | 0.16 | · | · |
| UR (2071) | 0.74 | 0.02 | 0.17 | 0.04 | 0.03 | · |
| UP (355) | 0.69 | · | 0.15 | 0.16 | · | · |
| ADDR (2046) | 0.79 | · | · | · | 0.20 | · |
| MEM_G (26) | 0.19 | · | · | · | · | 0.81 |

### CRASH, MITIGATION

F1 per group (rows): datapath 0.734 (6316), control 0.239 (942), uniform 0.259 (2071), address 0.301 (2046), mem_global 0.824 (26)

Confusion, normalised by row (true group, rows in brackets); · = below 0.005:

| true \ pred | datapath | control | uniform | address | mem_global |
|---|---|---|---|---|---|
| datapath (6316) | 0.93 | 0.02 | 0.02 | 0.03 | · |
| control (942) | 0.69 | 0.17 | 0.13 | · | · |
| uniform (2071) | 0.74 | 0.06 | 0.17 | 0.03 | · |
| address (2046) | 0.79 | · | · | 0.20 | · |
| mem_global (26) | 0.19 | · | · | · | 0.81 |

### CRASH, MITIGATION crash

F1 per group (rows): datapath 0.259 (1196), address_computation 0.759 (7166), control 0.238 (942), uniform 0.278 (2071), mem_global 0.830 (26)

Confusion, normalised by row (true group, rows in brackets); · = below 0.005:

| true \ pred | datapath | address_computation | control | uniform | mem_global |
|---|---|---|---|---|---|
| datapath (1196) | 0.30 | 0.65 | · | 0.04 | · |
| address_computation (7166) | 0.12 | 0.83 | 0.02 | 0.04 | · |
| control (942) | 0.06 | 0.55 | 0.17 | 0.21 | · |
| uniform (2071) | 0.15 | 0.58 | 0.06 | 0.20 | · |
| mem_global (26) | · | 0.15 | · | · | 0.85 |

## 2. Quantification, INJECTOR grouping

Realistic protocol of `ml/blackwell/final_v2_report.py`: config `site|physical|sites` (calibration and pool share no site, campaigns of N = 1000 events with the physical proportions of the workload and, inside each class, the site bit x time weight), at most 150 calibration rows per class, 200 campaigns; full bootstrap (20 campaigns x 200 resamples per cell, events, calibration rows and sites resampled together, nominal 95%). Rerun of `quantify_v2_pilot.py` with the same posteriors, settings and seeds as `quantify-v2-pilot-final-A_xid_v2-2026-12-03.json`, only the group matrix changed: the fine EM estimates are the same (max |difference| of the fine TV per cell against the report: 0.0e+00), so fine, injector and mitigation TV are paired. Group TV = TV of the sums of the fine EM estimates. Mitigation = `GROUPS` on SDC cells, `GROUPS_CRASH` on crash cells (as in the report); its TV is the report's, its coverage from this bootstrap.

Means over the cells:

| cells | level | n cells | EM TV | coverage 95% | CI width |
|---|---|---|---|---|---|
| SDC | fine classes | 7 | 0.200 | 0.936 | 0.126 |
| SDC | INJECTOR | 7 | 0.099 | 0.965 | 0.143 |
| SDC | MITIGATION | 7 | 0.099 | 0.957 | 0.162 |
| CRASH | fine classes | 7 | 0.372 | 0.951 | 0.484 |
| CRASH | INJECTOR | 7 | 0.209 | 0.944 | 0.468 |
| CRASH | MITIGATION | 7 | 0.240 | 0.912 | 0.476 |

CI width: mean width of the 95% interval of one share (one class or one group), averaged over the items of the cell.

### SDC cells

| workload | classes / inj. groups | fine TV [95%] | INJECTOR TV [95%] | MITIGATION TV | inj. cov. | inj. width | mit. cov. | fine cov. |
|---|---|---|---|---|---|---|---|---|
| attention | 13 / 7 | 0.157 [0.091, 0.239] | 0.070 [0.020, 0.114] | 0.070 | 0.971 | 0.102 | 0.967 | 0.858 |
| cnn_v2 | 14 / 7 | 0.475 [0.211, 0.628] | 0.237 [0.058, 0.574] | 0.237 | 0.936 | 0.262 | 0.908 | 0.925 |
| gemm_smem | 12 / 7 | 0.099 [0.040, 0.177] | 0.059 [0.011, 0.131] | 0.059 | 0.986 | 0.088 | 0.983 | 0.975 |
| gemm_tc | 12 / 7 | 0.138 [0.084, 0.219] | 0.053 [0.010, 0.119] | 0.053 | 0.971 | 0.109 | 0.967 | 0.950 |
| reduce | 10 / 5 | 0.117 [0.034, 0.185] | 0.015 [0.001, 0.083] | 0.015 | 0.990 | 0.172 | 0.990 | 0.940 |
| spmv | 11 / 6 | 0.052 [0.030, 0.086] | 0.030 [0.010, 0.062] | 0.030 | 0.967 | 0.056 | 0.960 | 0.955 |
| stencil2d | 12 / 7 | 0.364 [0.137, 0.571] | 0.230 [0.035, 0.428] | 0.230 | 0.936 | 0.213 | 0.925 | 0.950 |

INJECTOR groups, mean over the cells that have the group: true share, EM absolute error, coverage and width of its 95% interval:

| group | cells | true share | abs. error | coverage | width |
|---|---|---|---|---|---|
| MEM_G | 7 | 0.570 | 0.045 | 0.964 | 0.266 |
| GPR | 7 | 0.391 | 0.065 | 0.950 | 0.330 |
| ADDR | 6 | 0.038 | 0.034 | 0.917 | 0.120 |
| UR | 7 | 0.006 | 0.005 | 0.971 | 0.043 |
| PR | 7 | 0.001 | 0.037 | 1.000 | 0.123 |
| UP | 6 | 0.000 | 0.001 | 1.000 | 0.009 |
| MEM_S | 6 | 0.000 | 0.018 | 0.942 | 0.083 |

### CRASH cells

| workload | classes / inj. groups | fine TV [95%] | INJECTOR TV [95%] | MITIGATION TV | inj. cov. | inj. width | mit. cov. | fine cov. |
|---|---|---|---|---|---|---|---|---|
| attention | 6 / 4 | 0.447 [0.044, 0.854] | 0.154 [0.025, 0.312] | 0.364 | 1.000 | 0.611 | 0.963 | 0.983 |
| cnn_v2 | 7 / 5 | 0.456 [0.224, 0.713] | 0.230 [0.070, 0.486] | 0.366 | 0.950 | 0.413 | 0.863 | 0.971 |
| gemm_smem | 7 / 4 | 0.275 [0.130, 0.609] | 0.161 [0.048, 0.434] | 0.182 | 0.975 | 0.503 | 0.950 | 0.914 |
| gemm_tc | 7 / 5 | 0.419 [0.136, 0.780] | 0.258 [0.038, 0.758] | 0.191 | 0.990 | 0.371 | 1.000 | 0.993 |
| reduce | 4 / 3 | 0.401 [0.185, 0.923] | 0.315 [0.108, 0.436] | 0.143 | 0.817 | 0.705 | 0.700 | 0.887 |
| spmv | 8 / 6 | 0.204 [0.104, 0.355] | 0.150 [0.060, 0.290] | 0.136 | 0.950 | 0.256 | 0.970 | 0.956 |
| stencil2d | 6 / 4 | 0.399 [0.123, 0.688] | 0.196 [0.034, 0.548] | 0.301 | 0.925 | 0.417 | 0.938 | 0.950 |

INJECTOR groups, mean over the cells that have the group: true share, EM absolute error, coverage and width of its 95% interval:

| group | cells | true share | abs. error | coverage | width |
|---|---|---|---|---|---|
| GPR | 7 | 0.699 | 0.176 | 0.964 | 0.735 |
| MEM_G | 1 | 0.687 | 0.090 | 0.950 | 0.463 |
| ADDR | 7 | 0.148 | 0.110 | 0.964 | 0.516 |
| UR | 7 | 0.055 | 0.075 | 0.921 | 0.384 |
| PR | 5 | 0.001 | 0.029 | 0.940 | 0.185 |
| UP | 4 | 0.000 | 0.041 | 0.963 | 0.218 |

## Reproduce

```
~/thesis/venv-ml/bin/python ml/blackwell/groups_injector_v2.py            # ~20 min, 16 processes
~/thesis/venv-ml/bin/python ml/blackwell/groups_injector_v2.py --reuse-quant  # report only
```
