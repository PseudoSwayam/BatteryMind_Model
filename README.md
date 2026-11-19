# BatteryMind

BatteryMind is a research proof of concept for battery SoH, RUL, early-life cycle-life prediction, anomaly scoring, and evidence-gated sensor reliability. NASA, MATR Severson 2019, MATR 2018 diagnostics, and Mendeley data are kept separate unless an explicit cross-domain experiment maps comparable features.

## Environment setup

The project uses Python 3.11. Create the isolated project environment while reusing the existing numerical packages, then install the pinned project dependencies:

```powershell
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import catboost, xgboost, shap, numpy, pandas, scipy, sklearn, matplotlib, seaborn, joblib, h5py; print('All imports successful')"
```

On this Windows machine, Task Manager lists Intel Graphics as adapter 0 and the NVIDIA GeForce RTX 5060 as adapter 1. `nvidia-smi` exposes the RTX 5060 as the only CUDA device, ordinal 0. Phase 2 CatBoost/XGBoost GPU fits select that NVIDIA device using CUDA ordinal 0. CPU-only models remain CPU-bound.

## Run commands

Run Phase 2 from the project root:

```powershell
.\.venv\Scripts\python.exe scripts\run_phase2.py
```

The run validates and streams the three MATR Severson files, writes processed cycle/target features, trains MATR and NASA models, evaluates early-life and cross-domain experiments, scores anomalies, generates SHAP output, and writes reports. Logs go to `results/logs/phase2_run.log`. Raw MAT files are read-only. The source time field is retained in its original units.

To inspect the original NASA/Mendeley inventory or rerun the prior current-data proof of concept:

```powershell
.\.venv\Scripts\python.exe scripts\inspect_datasets.py
.\.venv\Scripts\python.exe scripts\train_current_data.py
```

Phase 2 writes versioned artifacts under `models/nasa/phase2/`, `models/matr/`, and retains the previously trained artifacts. See `results/reports/final_run_summary.md`, `results/reports/matr_data_validation.md`, `results/reports/matr_model_results.md`, and `results/reports/cross_dataset_analysis.md` for definitions, splits, metrics, and limitations.

Run final integrity, baseline, uncertainty, SensorTrust, decision-engine, and reporting validation after Phase 2:

```powershell
.\.venv\Scripts\python.exe scripts\run_final_validation.py
```

This uses the authors’ published 124-cell MATR population in separate `*_published_124` files and model directories. It preserves the raw 140-row extraction and records both complete and right-censored life labels. The final report is `results/reports/BatteryMind_Final_Technical_Report.md`; the comparison report is `results/reports/baseline_comparison_report.md`.

## Evaluation safeguards

- NASA's README-defined 2 Ah nominal and 70% EOL are used only for NASA.
- MATR uses the source study's 1.1 Ah nominal capacity and 80% EOL definition.
- MATR SoH models exclude capacity and direct capacity transforms from their predictors.
- RUL inputs use current and historical cycle features only; source lifetime is a label, not an input.
- Early-life features are restricted to the chosen first 50, 100, or 150 valid measured cycles.
- Validation keeps all records from a cell in one fold.
- Cross-dataset SoH is called cross-domain evaluation; it does not isolate chemistry effects.
- Synthetic anomaly faults are labeled as injected corruption. Original signal anomaly scores have no observed-fault ground truth.
- SHAP and model feature importance are reported only for computed model outputs.
