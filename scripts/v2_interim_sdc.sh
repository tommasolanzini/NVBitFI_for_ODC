#!/bin/bash
# Interim analysis of the full v2 campaign, SDC only (decision of 2026-11-29), when every cell
# whose SDC target is reachable is at its target (run_v2_full.py prints it). No GPU.
#   1. dataset: pilot + full campaign, one dataset (build_dataset_v2.py root:root)
#   2. GBDT: train_v2.py (A+xid, A+xid+v2, B2 variants), out-of-fold posteriors
#   3. quantification, SDC cells only, same protocol, at most CAL calibration rows per class
#      for every campaign (QV2_CAL_CAP):
#        v2 A+xid and v2 A+xid+v2 (quantify_v2_pilot.py): the controlled comparison
#        v1 A+xid (quantify_v2.py on the v1 dataset): the same calibration size
#
#   scripts/v2_interim_sdc.sh [CAL]      default CAL = 150
# Outputs in ml/blackwell/reports with the tag -interim; logs in logs/interim-sdc-<date>/.
set -euo pipefail
cd "$(dirname "$0")/.."
CAL=${1:-150}
PY=~/thesis/venv-ml/bin/python
PILOT=logs/pilot-v2-2026-11-25
FULL=logs/full-v2-2026-11-27
DATA=ml/data/stage1_v2_interim.parquet
LOG=logs/interim-sdc-$(date +%F)
mkdir -p $LOG
python3 scripts/run_v2_full.py status --root $FULL > $LOG/status.txt
$PY ml/blackwell/build_dataset_v2.py $PILOT:$FULL $DATA 2>&1 | tee $LOG/dataset.log
STAGE1_V2=$DATA V2_TAG=-interim $PY ml/blackwell/train_v2.py 2>&1 | tee $LOG/train.log
for v in A_xid A_xid_v2; do
	STAGE1_V2=$DATA V2_TAG=-interim QV2_OC=sdc QV2_CAL_CAP=$CAL OMP_NUM_THREADS=1 \
		$PY ml/blackwell/quantify_v2_pilot.py $v > $LOG/quantify-v2-$v.log 2>&1
done
V2_TAG=-interim-v1-cal$CAL QV2_OC=sdc QV2_CAL_CAP=$CAL OMP_NUM_THREADS=1 $PY ml/blackwell/quantify_v2.py > $LOG/quantify-v1.log 2>&1
echo "interim SDC analysis done: $LOG, ml/blackwell/reports/*-interim*"
