# OJAS — Battery Research Platform

OJAS (the repository was previously presented as BatteryMind) is a research proof of concept for battery SoH, RUL, early-life cycle-life prediction, anomaly scoring, and evidence-gated sensor reliability. NASA, MATR Severson 2019, MATR 2018 diagnostics, and Mendeley data are kept separate unless an explicit cross-domain experiment maps comparable features.

## Interactive project explorer

An offline React/Vite dashboard explores the datasets, baselines, trained models, architectures, metrics, training logs, and known limits using a checked-in evidence snapshot. It does not load raw datasets or model weights. See [`dashboard/README.md`](dashboard/README.md) for setup, run, build, and snapshot regeneration commands; the repository evidence map is [`dashboard/project-knowledge.md`](dashboard/project-knowledge.md).

## Live Model Playground (FastAPI + React)

The dashboard includes a Model Playground backed by saved NASA and MATR artifacts and measured records. It supports the NASA Ames B0005/B0006/B0007/B0018 cohort, the published 124-cell MATR cohort, stored SoH/RUL baselines, 50/100/150-cycle MATR lifetime models, physics/protocol point heads, the CNN-LSTM reconstruction model, DeepSurv relative risk, and CPDT-RUL when its trained artifact is present. Models without a loadable artifact or inference path are not advertised as live.

Create `dashboard/.env.local` from `dashboard/.env.example` only if the API is hosted at a non-default URL. Start the API and frontend in separate terminals from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

```powershell
cd dashboard
npm install
npm run dev -- --host 127.0.0.1
```

Open `http://127.0.0.1:5173/` and choose **Model Playground**. Swagger documentation is at `http://127.0.0.1:8000/docs`. The API loads saved artifacts and prepared MATR tables once at startup; it does not retrain models or load the 1.4 GB raw time-series CSV. Sequence inference and SensorTrust use the existing measured/resampled tensor.

The selected sample uses a final all-cell fit for the live prediction demonstration; its cell may have appeared in that final fit. The chart and metrics labelled held-out use saved cell-grouped out-of-fold predictions. Actual RUL is displayed only for observed EOL cells; censored cells do not have a known remaining-life label. NASA standard models use their recorded 18-feature SoH and 11-feature RUL schemas; NASA RUL training includes the three event-observed cells, while SoH uses all four cells. DeepSurv emits relative risk, not cycle RUL. SensorTrust calls the repository's existing heuristic validation and decision functions on measured MATR curves; its score is not calibrated uncertainty. Mendeley processed records exist, but there is no matching loadable trained artifact in this checkout, so Mendeley is not offered for live inference.

The earlier 12.2% hybrid headline used a different fold assignment and is retained only as a historical result. The current matched-fold audit retrained both hybrid point heads on the same 100-cycle cell folds as the tabular baselines: Ridge MAE 32.88 cycles, best tabular baseline Random Forest MAE 38.89, and hybrid CatBoost MAE 42.45 versus standard CatBoost 40.80. A paired cell bootstrap interval for the Ridge improvement crosses zero, so the point advantage is promising but inconclusive. See [`docs/OJAS_MODEL_BENCHMARK.md`](docs/OJAS_MODEL_BENCHMARK.md).

## Environment setup

The project uses Python 3.11. Create the isolated project environment while reusing the existing numerical packages, then install the pinned project dependencies:

```powershell
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import catboost, xgboost, shap, numpy, pandas, scipy, sklearn, matplotlib, seaborn, joblib, h5py; print('All imports successful')"
```

For backend tests install `requirements-dev.txt` and run `.\.venv\Scripts\python.exe -m pytest -q`. Browser tests use Edge via Playwright: from `dashboard/`, run `npm install` and `npm run test:e2e`.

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

For the MATR baseline-versus-physics/protocol-hybrid score tables, paired RUL comparison, and survival ranking results, see `results/reports/baseline_and_hybrid_model_evaluation.md`.

Run final integrity, baseline, uncertainty, SensorTrust, decision-engine, and reporting validation after Phase 2:

```powershell
.\.venv\Scripts\python.exe scripts\run_final_validation.py
```

The OJAS research implementation uses the authors’ published 124-cell MATR population in separate `*_published_124` files and model directories. It preserves the raw 140-row extraction and records both complete and right-censored life labels. The final report is `results/reports/BatteryMind_Final_Technical_Report.md`; the comparison report is `results/reports/baseline_comparison_report.md`.

## Self-supervised CNN-LSTM + DeepSurv

The separate PyTorch pipeline reads the three raw MATR v7.3 batches, reconstructs the author-defined 124-cell cohort, interpolates the first 100 cycles of voltage, current, temperature, and discharge `dQ/dV` to 256 steps, and preserves all 81 right-censored cells for Cox survival training. It requires the NVIDIA RTX 5060 at CUDA ordinal `cuda:0`; it fails if a different device or CPU fallback is detected. The pinned `torch==2.14.1+cu130` wheel supports this Blackwell GPU.

Run the full 5-fold cell-grouped evaluation and final all-cell fit:

```powershell
.\.venv\Scripts\python.exe scripts\train_matr_ssl_deepsurv.py
```

The run writes the prepared tensors under `dataset/processed/ssl_deepsurv/`, the final checkpoint under `models/matr/self_supervised_deepsurv/`, fold/anomaly metrics under `results/metrics/self_supervised_deepsurv/`, and the report at `results/reports/matr_ssl_deepsurv_report.md`. Adjust runtime with `--ae-epochs`, `--survival-epochs`, `--batch-size`, and `--num-workers`.

The recorded pooled out-of-fold C-index for this run is 0.7350. Synthetic +15 °C temperature-spike detection had low recall; it is not evidence of real sensor-fault performance. All observed MATR EOL events are in the June 2017 batch, so the survival result does not validate cross-batch generalization. See the generated report for fold metrics and limitations.

## Physics/protocol-aware survival hybrid

Run the additional MATR hybrid experiment after the processed MATR tables are available:

```powershell
.\.venv\Scripts\python.exe scripts\train_matr_physics_hybrid.py
```

This experiment combines early measured history, Q(V) curve summaries and shifts, and parsed fast-charge protocol descriptors. It trains capacity-leakage-safe SoH XGBoost, cell-grouped early-life/RUL point heads, and right-censor-aware XGBoost AFT models. GPU tree fits use CUDA ordinal `cuda:0` (the RTX 5060 in this environment). Metrics and OOF predictions are saved under `results/metrics/physics_protocol_hybrid/` and `results/predictions/`; final models are under `models/matr/physics_protocol_hybrid/`. The report is `results/reports/matr_physics_protocol_hybrid_report.md`.

The original hybrid run reported a 100-cycle MAE of 32.23, but it used a different fold assignment from the later canonical benchmark. It is retained as historical, unmatched evidence and must not be used for the current improvement claim. The matched-fold rerun reports Ridge MAE 32.88 versus the best matched tabular baseline (RandomForest) at 38.89; paired cell-bootstrap uncertainty crosses zero. See the canonical OOF report below. Every observed EOL is in the June 2017 batch; cross-batch validation is not available.

## CPDT-RUL degradation trajectory experiment

Train and compare the censor-aware monotone capacity-trajectory model on the canonical MATR cohort:

```powershell
.\.venv\Scripts\python.exe scripts\train_cpdt_rul.py --epochs 150 --seed 42
.\.venv\Scripts\python.exe scripts\compare_cpdt_baselines.py
.\.venv\Scripts\python.exe scripts\run_cpdt_ablations.py --epochs 75 --seed 42
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The training script reports GPU selection and fold losses, uses five cell-grouped folds, and saves OOF metrics/predictions/splits under `results/metrics/cpdt_rul/` and a final demonstration checkpoint under `models/matr/cpdt_rul/`. Inputs include Q(V)-derived curve summaries, history-only degradation trends, and parsed protocol descriptors. CPDT-RUL inference is available at `POST /api/cpdt/predict`; the Model Playground shows its capacity trajectory and the 0.88 Ah threshold. Its MC-dropout spread is uncalibrated, so the evidence gate returns VERIFY. The experimental multi-view candidate can be reproduced with:

```powershell
.\.venv\Scripts\python.exe scripts\train_cpdt_multiview.py --epochs 30 --seed 42
.\.venv\Scripts\python.exe scripts\train_cpdt_multiview.py --epochs 30 --seed 123
.\.venv\Scripts\python.exe scripts\train_cpdt_multiview.py --epochs 30 --seed 777
.\.venv\Scripts\python.exe scripts\summarize_cpdt_multiview.py
```

It is not the live model because its point RUL error was worse than matched tree baselines. See [`docs/CPDT_RUL_UPGRADE_STATUS.md`](docs/CPDT_RUL_UPGRADE_STATUS.md), [`docs/CPDT_RUL_MULTI_VIEW_EXPERIMENT.md`](docs/CPDT_RUL_MULTI_VIEW_EXPERIMENT.md), [`docs/CPDT_RUL_AUDIT.md`](docs/CPDT_RUL_AUDIT.md), [`docs/CPDT_RUL_IMPLEMENTATION_AUDIT.md`](docs/CPDT_RUL_IMPLEMENTATION_AUDIT.md), [`docs/CPDT_RUL_ARCHITECTURE.md`](docs/CPDT_RUL_ARCHITECTURE.md), [`docs/RUL_EXPERIMENTAL_RESULTS.md`](docs/RUL_EXPERIMENTAL_RESULTS.md), [`docs/RUL_ABLATION_STUDY.md`](docs/RUL_ABLATION_STUDY.md), [`docs/RUL_LIMITATIONS.md`](docs/RUL_LIMITATIONS.md), and [`docs/RESEARCH_NOVELTY_ASSESSMENT.md`](docs/RESEARCH_NOVELTY_ASSESSMENT.md).

The continuation experiments and live research-results panel can be reproduced with:

```powershell
.\.venv\Scripts\python.exe scripts\run_cpdt_trajectory_alternatives.py
.\.venv\Scripts\python.exe scripts\evaluate_cpdt_trajectory_artifacts.py
.\.venv\Scripts\python.exe scripts\recover_multiview_aft_oof.py
.\.venv\Scripts\python.exe scripts\evaluate_cpdt_survival_metrics.py
.\.venv\Scripts\python.exe scripts\evaluate_deepsurv_ipcw.py
.\.venv\Scripts\python.exe scripts\evaluate_cpdt_cell_disjoint_calibration.py --epochs 60 --seed 42
.\.venv\Scripts\python.exe scripts\calibrate_cpdt_ood.py
.\.venv\Scripts\python.exe scripts\evaluate_cpdt_stage_features.py
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Run the React dashboard in a second terminal from `dashboard/` using `npm run dev -- --host 127.0.0.1`. Research endpoints and frontend setup are described in [`docs/CPDT_RESEARCH_DASHBOARD.md`](docs/CPDT_RESEARCH_DASHBOARD.md); calibration and OOD limits are in [`docs/CPDT_CALIBRATION_AND_OOD.md`](docs/CPDT_CALIBRATION_AND_OOD.md), and the stage ablation is in [`docs/CPDT_STAGE_FEATURE_ABLATION.md`](docs/CPDT_STAGE_FEATURE_ABLATION.md).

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


## OJAS RUL research validation

The final research report, matched-cell OOF benchmark, CPDT diagnostics, survival validation, uncertainty limits, SensorTrust/OOD validation, and research limitations are documented in [`docs/OJAS_FINAL_RESEARCH_REPORT.md`](docs/OJAS_FINAL_RESEARCH_REPORT.md), [`docs/OJAS_MODEL_BENCHMARK.md`](docs/OJAS_MODEL_BENCHMARK.md), [`docs/OJAS_CPDT_RUL_VALIDATION.md`](docs/OJAS_CPDT_RUL_VALIDATION.md), [`docs/OJAS_SURVIVAL_EVALUATION.md`](docs/OJAS_SURVIVAL_EVALUATION.md), [`docs/OJAS_UNCERTAINTY_CALIBRATION.md`](docs/OJAS_UNCERTAINTY_CALIBRATION.md), [`docs/OJAS_OOD_SENSORTRUST_VALIDATION.md`](docs/OJAS_OOD_SENSORTRUST_VALIDATION.md), [`docs/OJAS_RESEARCH_LIMITATIONS.md`](docs/OJAS_RESEARCH_LIMITATIONS.md), and the architecture/deployment references below.

The new matched baseline register can be reproduced with:

```powershell
.\.venv\Scripts\python.exe scripts\build_ojas_benchmark_registry.py
.\.venv\Scripts\python.exe scripts\build_ojas_final_benchmark.py
.\.venv\Scripts\python.exe scripts\validate_survival_metrics_sksurv.py
.\.venv\Scripts\python.exe scripts\evaluate_ojas_ood_stress.py
.\.venv\Scripts\python.exe scripts\revalidate_ojas_stage_ablation.py
```

All commands write versioned outputs and refuse to overwrite a populated output directory. Survival metrics are independently checked with `scikit-survival==0.28.0`.

The canonical benchmark builder only re-aggregates saved out-of-fold predictions; it does not train models. Its immutable outputs are written to `results/metrics/ojas_benchmark/final_v1/`. If that version already exists, pass `--output-dir results/metrics/ojas_benchmark/final_v2` (or another new path). For API/frontend startup and test commands, see [`docs/OJAS_DEPLOYMENT.md`](docs/OJAS_DEPLOYMENT.md).

For a non-specialist overview, verified novelty claims, full validation matrix, exact website walkthrough and evaluator preparation, see [`docs/OJAS_EXECUTIVE_SUMMARY.md`](docs/OJAS_EXECUTIVE_SUMMARY.md), [`docs/OJAS_RESEARCH_AND_NOVELTY.md`](docs/OJAS_RESEARCH_AND_NOVELTY.md), [`docs/OJAS_COMPLETE_VALIDATION_REPORT.md`](docs/OJAS_COMPLETE_VALIDATION_REPORT.md), [`docs/OJAS_PITCH_AND_DEMO_SCRIPT.md`](docs/OJAS_PITCH_AND_DEMO_SCRIPT.md), and [`docs/OJAS_EVALUATOR_QA.md`](docs/OJAS_EVALUATOR_QA.md).
