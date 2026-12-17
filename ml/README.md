# ml/

Classificazione di stadio 1 (classe di manifestazione del guasto) e quantificazione, sui dati di fault injection delle due GPU.

## Struttura

```
ml/
  labels.py, label_map.yaml   generali: usati per entrambe le GPU
  data/                       dataset parquet (ignorati da git), condivisi
  blackwell/                  solo dati Blackwell (sm_120): Xid, dataset v1/v2, campagne del portatile Ubuntu
    reports/
  orin/                       solo dati Orin (sm_87): nvgpu, artifacts GitLab, scatola nera
    reports/
```

Uno script è generale se non dipende dal formato dei dati di una GPU (Xid o nvgpu, percorsi di log e artifacts, colonne specifiche). Gli script che mescolano parti generali e specifiche stanno nella cartella specifica.

## Script

Generali (`ml/`):
- `labels.py`: applica `label_map.yaml` (classe dall'opcode o dal gruppo); `python3 ml/labels.py [runs.csv]` stampa i conteggi per classe. Importato anche da `scripts/v2_lists.py` e `scripts/v2_sass_census.py`.
- `label_map.yaml`: definizione delle classi, regole, selezione e split.

Blackwell (`ml/blackwell/`):
- `build_dataset.py`: dataset v1 (`ml/data/stage1_v0.parquet`) dai log delle campagne v1 e dai messaggi Xid.
- `build_dataset_v2.py`: dataset v2 (`ml/data/stage1_v2*.parquet`) dai log pilot/full/top-up, con le firme v2.
- `xid_features.py`: feature dai dettagli dei messaggi Xid 13 e 31 (modulo, senza main).
- `train_gbdt.py`: baseline LightGBM su v1 (varianti A e B, LOWO); contiene anche le funzioni GBDT riusate dagli altri script (`PARAMS`, `fit`, `cross_val`, `metrics`, `shap_importance`).
- `train_xid.py`: A contro A+xid e B2 contro B2+xid; scrive `reports/oof_Axid.parquet`.
- `train_v2.py`: GBDT sul dataset v2 (variabili d'ambiente `STAGE1_V2`, `V2_TAG`).
- `shap_v2_within.py`: SHAP dentro ogni sottoinsieme di outcome del v2.
- `quantify.py`: quantificazione (CC, PCC, ACC, PACC, EM) su campagne finte dai posteriori OOF di A+xid.
- `quantify_v2.py`: secondo giro di quantificazione, stesso input di `quantify.py`.
- `quantify_v2_pilot.py`: stesso protocollo di `quantify_v2.py` sui posteriori del v2.
- `split_comparison.py`: confronto tra split per sito e per run, v1 o v2.
- `render_report.py`: tabelle del report baseline da `reports/baseline-<data>.json`.
- `final_v2_report.py`: report finale v2 (`reports/final-v2-<data>.md`).

Orin (`ml/orin/`):
- `orin_blackbox_prelim.py`: analisi preliminare della scatola nera (S11) sui crash Orin, M0 contro M1, con il controllo di leakage; report in `orin/reports/orin-blackbox-prelim.{md,json}`, parquet nella cache `~/thesis-cache/orin`.

## Come si lancia

Dalla radice del repo, come file (non è un package):

```
~/thesis/venv-ml/bin/python ml/blackwell/train_v2.py [data]
~/thesis/venv-ml/bin/python ml/blackwell/final_v2_report.py [data]
scripts/v2_final.sh            # driver completo del v2 (dataset, training, SHAP, quantificazione, report)
python ml/orin/orin_blackbox_prelim.py --date AAAA-MM-GG [--data DIR] [--cache DIR] [--force]
```

Ogni script mette in `sys.path` la propria cartella e `ml/`, per importare `labels`. `ml/orin/orin_blackbox_prelim.py` aggiunge anche `ml/blackwell/`. I percorsi dei dati usano `ml/data/`, quelli dei report `<cartella dello script>/reports/`.

## Da fare

- `orin/` dipende da `blackwell/train_gbdt.py` (`PARAMS`, `SEED`, `N_FOLDS`, `EARLY_STOP`, `cross_val`, `fit_rounds`, `metrics`, `fmt_cm`, `shap_importance`) e da `blackwell/build_dataset.py` (`CUDA_ERRORS`, `XIDS`).
- Il primo candidato è estrarre una libreria generale `ml/gbdt.py` dalle funzioni di `train_gbdt.py`.
- Altri script misti, da valutare dopo:
  - `quantify.py` e `quantify_v2.py`: stimatori generali, ma con input Blackwell fissi;
  - `split_comparison.py`.

## Dopo il pull sull'Ubuntu

Git sposta solo i file tracciati. I file ignorati scritti dagli script restano in `ml/reports/` e vanno spostati a mano: i json, `oof_v2*.parquet`, `split/` e gli altri output. Dalla radice del repo:

```
ls -A ml/reports/                      # cosa è rimasto (solo file ignorati)
mkdir -p ml/blackwell/reports
mv -n ml/reports/* ml/blackwell/reports/      # -n: non sovrascrive niente
ls -A ml/reports/                      # deve essere vuota; altrimenti controllare i nomi in conflitto
rmdir ml/reports
rm -rf ml/__pycache__
```

Verifica che percorsi e import funzionino:

```
PY=~/thesis/venv-ml/bin/python
# import di ogni script, senza eseguire main()
for f in ml/*.py ml/blackwell/*.py; do PYTHONDONTWRITEBYTECODE=1 $PY -c "import importlib.util as u, sys; s = u.spec_from_file_location('m', sys.argv[1]); s.loader.exec_module(u.module_from_spec(s))" "$f" && echo "OK $f"; done
# rigenera due report tracciati da file ignorati in ml/blackwell/reports e ml/data: il diff deve essere vuoto
$PY ml/blackwell/render_report.py 2026-11-24
$PY ml/blackwell/final_v2_report.py 2026-12-03
git diff --stat ml/blackwell/reports/
```

`render_report.py` legge `ml/blackwell/reports/baseline-2026-11-24.json`. `final_v2_report.py` legge `ml/data/stage1_v2_{pre,final}*.parquet`, gli OOF e i json in `ml/blackwell/reports/`. Se manca un file, il percorso è sbagliato oppure il file non è stato spostato.
