# ml/

Classificazione di stadio 1 (classe di manifestazione del guasto) e quantificazione, sui dati di fault injection delle due GPU.

## Struttura

```
ml/
  labels.py, label_map.yaml, cv.py, gbdt.py, mlp.py, gpu_errors.py, paths.py   generali: usati per entrambe le GPU
  data/                       dataset parquet (ignorati da git), condivisi
  blackwell/                  solo dati Blackwell (sm_120): Xid, dataset v1/v2, campagne del portatile Ubuntu
    reports/
  orin/                       solo dati Orin (sm_87): nvgpu, artifacts GitLab, scatola nera
    reports/
```

Uno script è generale se non dipende dal formato dei dati di una GPU (Xid o nvgpu, percorsi di log e artifacts, colonne specifiche). Gli script che mescolano parti generali e specifiche stanno nella cartella specifica.

## Script

Generali (`ml/`):
- `paths.py`: radici dei dati (`DATA`, `REPORTS`, `LOGS`, `APPS_DATA`, `THESIS_OUT`, `REPORTS_MD`), spostabili con `THESIS_DATA`; `python ml/paths.py` le stampa e dice se esistono. Vedi [Dati fuori dal repo](#dati-fuori-dal-repo-thesis_data-windows).
- `labels.py`: applica `label_map.yaml` (classe dall'opcode o dal gruppo); `python3 ml/labels.py [runs.csv]` stampa i conteggi per classe. Importato anche da `scripts/v2_lists.py` e `scripts/v2_sass_census.py`.
- `label_map.yaml`: definizione delle classi, regole, selezione e split.
- `cv.py`: impalcatura della cross-validation, indipendente dal modello (vedi [Cross-validation](#cross-validation-cvpy)).
- `gbdt.py`: il modello LightGBM per `cv.py` (`GBDT`, `PARAMS`, `EARLY_STOP`), più `fit_rounds` (numero di iterazioni fisso) e `shap_importance`.
- `mlp.py`: la MLP per `cv.py` (PyTorch, CPU): `Preprocessor` (calcolato solo sulle righe di fit), architetture `ARCH` A e B, media di 5 seed; `embed` restituisce gli embedding, `state`/`from_state` salvano e ricostruiscono il modello.
- `gpu_errors.py`: nomi degli errori CUDA e degli Xid usati come feature su entrambe le GPU (`CUDA_ERRORS`, `XIDS`).

Blackwell (`ml/blackwell/`):
- `build_dataset.py`: dataset v1 (`ml/data/stage1_v0.parquet`) dai log delle campagne v1 e dai messaggi Xid.
- `build_dataset_v2.py`: dataset v2 (`ml/data/stage1_v2*.parquet`) dai log pilot/full/top-up, con le firme v2.
- `xid_features.py`: feature dai dettagli dei messaggi Xid 13 e 31 (modulo, senza main).
- `train_gbdt.py`: baseline LightGBM su v1 (varianti A e B, LOWO); contiene anche le tabelle per sottoinsieme SDC/crash riusate da `train_xid.py` e `train_v2.py`, e riesporta i nomi di `cv.py` e `gbdt.py` (`T.PARAMS`, `T.metrics`, ...).
- `train_xid.py`: A contro A+xid e B2 contro B2+xid; scrive `reports/oof_Axid.parquet`.
- `train_v2.py`: GBDT sul dataset v2 (variabili d'ambiente `STAGE1_V2`, `V2_TAG`).
- `shap_v2_within.py`: SHAP dentro ogni sottoinsieme di outcome del v2.
- `quantify.py`: quantificazione (CC, PCC, ACC, PACC, EM) su campagne finte dai posteriori OOF di A+xid.
- `quantify_v2.py`: secondo giro di quantificazione, stesso input di `quantify.py`.
- `quantify_v2_pilot.py`: stesso protocollo di `quantify_v2.py` sui posteriori del v2.
- `split_comparison.py`: confronto tra split per sito e per run, v1 o v2.
- `render_report.py`: tabelle del report baseline da `reports/baseline-<data>.json`.
- `final_v2_report.py`: report finale v2 (`reports/final-v2-<data>.md`).
- `train_mlp_v2.py`: MLP contro GBDT sul v2 finale, modello unico o separato per SDC e crash, con calibrazione e quantificazione: `python ml/blackwell/train_mlp_v2.py [all|estimate|train|quant|report] [data]`. Salva ogni configurazione appena finita e salta quelle già fatte; una quantificazione richiede circa 20-30 minuti con 16 processi.
- `mlp_v2_report.py`: report di `train_mlp_v2.py` (`reports/mlp-v1-<data>.md`); il testo tra i segni `NOTE` è scritto a mano e viene conservato.

Orin (`ml/orin/`):
- `orin_blackbox_prelim.py`: analisi preliminare della scatola nera (S11) sui crash Orin, M0 contro M1, con il controllo di leakage; report in `orin/reports/orin-blackbox-prelim.{md,json}`, parquet nella cache `~/thesis-cache/orin`.

## Cross-validation (cv.py)

`cv.cross_val(model_factory, X, y, groups, k, folds=None)` fa tutto tranne il modello:

- fold esterni per sito (`site_folds`: `StratifiedGroupKFold`, 5 fold, seed 0);
- dentro ogni fold di training, un sesto dei siti tenuto da parte per l'early stopping (`inner_split`), lo stesso per ogni modello;
- pesi di classe bilanciati (`balanced_weights`), calcolati a parte su fit e siti tenuti da parte;
- probabilità out-of-fold.

`model_factory(k)` restituisce un oggetto con `fit(X, y, w, X_val, y_val, w_val)` e `predict_proba(X)`; `best_iteration` è facoltativo. `y` contiene i codici 0..k-1 (`encode`), `X` è un DataFrame.

```python
r = cv.cross_val(gbdt.GBDT, d[feats], cv.encode(d.label, classes), d.meta_site.to_numpy(), len(classes))
r.proba, r.fold, r.iters    # OOF, fold di test di ogni riga, iterazioni scelte
r.models, r.splits          # modelli e Split(fit, val, test) di ogni fold: val serve per calibrare senza toccare il test
```

Ci sono anche le metriche (`metrics`: macro-F1, accuracy, F1 per classe, confusione; `fast_scores` per il bootstrap) e il bootstrap per sito (`site_bootstrap`, `ci`): le differenze tra modelli sono appaiate se la funzione passata li valuta sugli stessi ricampionamenti. I modelli non vengono riaddestrati.

Per confrontare modelli addestrati su sottoinsiemi con gli stessi fold: `make_splits` calcola gli split una volta, `restrict(splits, mask)` li limita ad alcune righe, `cross_val(..., splits=...)` li usa. Per la calibrazione: `fit_temperature` e `apply_temperature` (una temperatura, stimata sui siti tenuti da parte), `log_loss`, `ece`.

## Come si lancia

Dalla radice del repo, come file (non è un package):

```
~/thesis/venv-ml/bin/python ml/blackwell/train_v2.py [data]
~/thesis/venv-ml/bin/python ml/blackwell/final_v2_report.py [data]
scripts/v2_final.sh            # driver completo del v2 (dataset, training, SHAP, quantificazione, report)
python ml/orin/orin_blackbox_prelim.py --date AAAA-MM-GG [--data DIR] [--cache DIR] [--force]
```

Ogni script mette in `sys.path` la propria cartella e `ml/`, per importare i moduli generali. `ml/orin/` non importa niente da `ml/blackwell/`. I percorsi dei dati vengono da `ml/paths.py`: senza `THESIS_DATA` sono `ml/data/`, `ml/blackwell/reports/`, `logs/`, `test-apps/` e `thesis_out/` del repo, come prima. I report markdown tracciati (`*.md` scritti da `render_report.py`, `final_v2_report.py`, `groups_injector_v2.py`) vanno sempre in `ml/blackwell/reports/` del repo (`REPORTS_MD`), anche con `THESIS_DATA`, così `git diff` li controlla. `ml/orin/` non usa ancora `paths.py`.

## Dati fuori dal repo (THESIS_DATA, Windows)

Con `THESIS_DATA=<dir>` le radici dei dati diventano `<dir>/ml/data`, `<dir>/ml/blackwell/reports`, `<dir>/logs`, `<dir>/test-apps` (solo `golden_alloc.json`) e `<dir>/thesis_out`: stessa struttura relativa del repo. Serve per tenere i dati fuori da OneDrive sul PC Windows; il repo può stare dove si vuole.

L'archivio `blackwell-data-<data>.tar.gz` (creato sull'Ubuntu in `~/thesis/export/`) ha già questa struttura, più `MANIFEST.txt` (file, byte, sha256). Contiene solo gli input degli script CPU (`train_v2`, `shap_v2_within`, `quantify`, `quantify_v2`, `quantify_v2_pilot`, `final_v2_report`, `render_report`, `groups_injector_v2`, `thesis_figures`), non i log grezzi delle campagne: `build_dataset*.py`, `train_gbdt.py`, `train_xid.py` e `split_comparison.py` restano sull'Ubuntu.

Su Windows (PowerShell), una volta:

```powershell
$D = "$env:USERPROFILE\thesis-data\blackwell"      # fuori da OneDrive
New-Item -ItemType Directory -Force $D | Out-Null
tar -xzf blackwell-data-AAAA-MM-GG.tar.gz -C $D      # tar.exe di Windows 10+
[Environment]::SetEnvironmentVariable("THESIS_DATA", $D, "User")   # permanente (nuove shell)
[Environment]::SetEnvironmentVariable("PYTHONUTF8", "1", "User")
$env:THESIS_DATA = $D; $env:PYTHONUTF8 = "1"          # anche nella shell aperta
```

Gli script di `ml/` aprono i file di testo con `encoding="utf-8"`. `PYTHONUTF8=1` resta consigliato: vale anche per l'output a terminale e per gli script fuori da `ml/`.

Verifica, dalla radice del repo (con il Python dell'ambiente ml):

```powershell
python ml/paths.py                                   # tutte le radici "ok" tranne al più THESIS_OUT
python ml/blackwell/render_report.py 2026-11-24
python ml/blackwell/final_v2_report.py 2026-12-03
python ml/blackwell/groups_injector_v2.py --reuse-quant   # senza --reuse-quant rifà la quantificazione (lunga)
git diff --ignore-cr-at-eol --stat ml/blackwell/reports/  # deve essere vuoto
```

Python su Windows scrive `\r\n`: `--ignore-cr-at-eol` (o `core.autocrlf=true`) evita che ogni riga risulti cambiata. Per controllare i file estratti contro il manifest:

```powershell
Get-Content $D\MANIFEST.txt | Select-Object -Skip 2 | ForEach-Object { $h, $n, $p = $_ -split '\s+', 3; if ((Get-FileHash -Algorithm SHA256 (Join-Path $D $p)).Hash.ToLower() -ne $h) { "BAD $p" } }
```

Multiprocessing su Windows: `quantify_v2_pilot.py` è verificato (EM differisce da Linux fino a 4.7e-4 di TV per cella, gli altri stimatori entro 1e-13), e così le funzioni di `groups_injector_v2.py` usate da `train_mlp_v2.py`. Non verificati: `quantify_v2.py` lanciato da solo, `groups_injector_v2.py` senza `--reuse-quant`, `split_comparison.py`.

## Da fare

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
