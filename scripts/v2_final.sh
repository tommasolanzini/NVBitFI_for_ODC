#!/bin/bash
# Final analysis of the v2 campaigns (2026-12-03), CPU only: pilot + full campaign + register
# top-up, site as stratum (ml/blackwell/build_dataset_v2.py meta_ss_*), against the same data without
# the top-up ("pre") and the interim analysis of 2026-11-30.
#   1. datasets: stage1_v2_pre (pilot + full), stage1_v2_final (+ top-up), same code
#   2. stage 1 (train_v2.py, site split): A+xid, B2+xid, A+xid+v2, B2+xid+v2; SHAP on A+xid+v2,
#      also inside each outcome subset (ml/blackwell/shap_v2_within.py)
#   3. quantification, SDC and crash cells, site split, QV2_WEIGHTS=site, full bootstrap,
#      at most CAL calibration rows per class: v2 A+xid and A+xid+v2 on pre and final, v1 A+xid
#   4. report: ml/blackwell/final_v2_report.py -> ml/blackwell/reports/final-v2-<date>.md
#
#   scripts/v2_final.sh [CAL]      default CAL = 150; STEPS="data train shap quant v1 report"
set -euo pipefail
cd "$(dirname "$0")/.."
CAL=${1:-150}
STEPS=${STEPS:-"data train shap quant v1 report"}
PY=~/thesis/venv-ml/bin/python
P=logs/pilot-v2-2026-11-25
F=logs/full-v2-2026-11-27
T=logs/topup-v2-2026-11-30
DATE=${DATE:-$(date +%F)}
LOG=logs/final-v2-$DATE
mkdir -p $LOG
has() { [[ " $STEPS " == *" $1 "* ]]; }
if has data; then
	$PY ml/blackwell/build_dataset_v2.py $P:$F ml/data/stage1_v2_pre.parquet > $LOG/dataset-pre.log 2>&1
	$PY ml/blackwell/build_dataset_v2.py $P:$F:$T ml/data/stage1_v2_final.parquet > $LOG/dataset-final.log 2>&1
fi
for t in pre final; do
	if has train; then
		STAGE1_V2=ml/data/stage1_v2_$t.parquet V2_TAG=-$t $PY ml/blackwell/train_v2.py $DATE > $LOG/train-$t.log 2>&1
	fi
	if has shap; then
		$PY ml/blackwell/shap_v2_within.py ml/data/stage1_v2_$t.parquet ml/blackwell/reports/train-v2-$t-$DATE.json ml/blackwell/reports/shap-v2-within-$t-$DATE.json > $LOG/shap-$t.log 2>&1
	fi
	if has quant; then
		for v in A_xid_v2 A_xid; do
			echo "$(date +%T) quantify $t $v"
			STAGE1_V2=ml/data/stage1_v2_$t.parquet V2_TAG=-$t QV2_WEIGHTS=site QV2_CAL_CAP=$CAL OMP_NUM_THREADS=1 \
				$PY ml/blackwell/quantify_v2_pilot.py $v $DATE > $LOG/quantify-$t-$v.log 2>&1
		done
	fi
done
if has v1; then
	echo "$(date +%T) quantify v1"
	V2_TAG=-final-v1-cal$CAL QV2_CAL_CAP=$CAL OMP_NUM_THREADS=1 $PY ml/blackwell/quantify_v2.py $DATE > $LOG/quantify-v1.log 2>&1
fi
if has report; then
	$PY ml/blackwell/final_v2_report.py $DATE
fi
echo "final analysis done: $LOG, ml/blackwell/reports/final-v2-$DATE.md"
