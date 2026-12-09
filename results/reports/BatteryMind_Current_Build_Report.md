# BatteryMind — Current Build Report

**Report date:** 8 December 2026  
**Purpose:** Describe what is implemented in the current repository and what its evidence supports. This report is an implementation inventory, not a claim that the system is a field-validated BMS.

## 1. Executive summary

BatteryMind is a battery prognostics research POC with four connected parts:

1. Data loaders and feature pipelines for NASA Ames, MATR/Severson, and supplementary Mendeley data.
2. Trained tabular and sequence models for State of Health (SoH), Remaining Useful Life (RUL), early-life lifetime prediction, relative survival risk, and anomaly scoring.
3. SensorTrust and an evidence-gated decision engine that can flag poor inputs or abstain.
4. A React/Vite research showcase with a Model Playground connected to a FastAPI inference service.

The strongest current **canonical MATR SoH** result is XGBoost, with MAE **0.845 percentage points**, RMSE **1.321 percentage points**, and R² **0.911**. The best standard **canonical MATR point-RUL** row in the current comparison is Random Forest at the **400-cycle observation cutoff**: MAE **11.88 cycles**, RMSE **29.94 cycles**, R² **0.633**. At 100 cycles, the physics/protocol Ridge head has MAE **32.23 cycles** versus the standard CatBoost result of **36.73** on the same 43 observed-EOL cells; this is a specific 12.2% lower MAE result, not a general hybrid-model win.

The core current limitations are significant: the canonical MATR cohort has 124 cells, but only 43 observed EOL events and 81 censored records; all 43 observed EOL cells are from one batch. Cross-validation is cell-wise, but this does not demonstrate generalization to an event-bearing unseen batch. Some older artifacts use the 140-row raw extraction, so reports must keep those results separate from the published-124 cohort.

## 2. What is implemented

| Component | Current implementation | Evidence / code location |
|---|---|---|
| Data preparation | NASA, MATR HDF5/MATLAB, and Mendeley inventory/loaders; cycle and battery feature tables; canonical published-124 MATR reconciliation | `src/matr_loader.py`, `src/matr_integrity.py`, `src/phase2_pipeline.py` |
| SoH models | Linear/Ridge, Random Forest, Extra Trees, CatBoost, XGBoost across supported datasets and splits | `src/phase2_pipeline.py`, `scripts/run_final_validation.py` |
| RUL models | Linear Regression, Ridge, Random Forest, Extra Trees, CatBoost, XGBoost; cutoff-specific RUL and trend baselines | `src/phase2_pipeline.py`, `scripts/run_final_validation.py` |
| Early-life lifetime | 50-, 100-, and 150-cycle observation windows on MATR; cell-wise validation | `src/phase2_pipeline.py` |
| Survival / sequence learning | CNN-LSTM curve autoencoder and DeepSurv head; all 124 canonical cells, including censored histories, are used for the survival objective | `scripts/train_matr_ssl_deepsurv.py` |
| Physics/protocol hybrid | Protocol descriptors and Q(V) curve-history features; XGBoost AFT survival and Ridge/CatBoost point heads at landmarks | `scripts/train_matr_physics_hybrid.py` |
| Anomaly detection | Isolation Forest, MAD, EWMA and controlled synthetic corruption evaluations | `src/phase2_pipeline.py`, `results/metrics/anomaly_comparison_final.csv` |
| SensorTrust | Per-channel voltage/current/temperature quality scores; missingness, outliers, drift, stuck values, jumps, bounds and phase-consistency checks | `src/sensortrust.py` |
| Evidence-gated decisions | PREDICT, FLAG, VERIFY, ABSTAIN, and RECOMMEND DIAGNOSTIC states using sensor, anomaly, shift, and interval evidence | `src/decision_engine.py` |
| Explainability | SHAP summaries and individual explanations for supported tree models; model-native feature importance | `src/phase2_pipeline.py`, `results/reports/shap_status.csv` |
| Uncertainty | Split-conformal experiments with cell-wise train/calibration/test partitions on MATR; NASA calibration withheld for insufficient battery count | `results/reports/uncertainty_calibration_report.md` |
| Inference API | FastAPI model loading, dataset/cell/cycle/sample retrieval, prediction, evaluation and sensor-test routes | `api/main.py` |
| Frontend | React/Vite project showcase with overview, model approach, measured results, research details and Model Playground | `dashboard/src/App.tsx`, `dashboard/src/components/ModelPlayground.tsx` |

## 3. Datasets and labels

### NASA Ames

The project uses NASA cells B0005, B0006, B0007, and B0018. NASA SoH is based on discharge capacity relative to its 2 Ah nominal capacity. NASA RUL follows the project’s NASA EOL threshold of 1.4 Ah (70% of nominal). The current selected NASA group has four batteries for SoH and three event-observed batteries for RUL, so NASA RUL scores are based on very few independent batteries.

### MATR / Severson

The three supplied MATLAB v7.3/HDF5 files were read and validated. The raw extraction has **140 source rows**. Replaying the authors’ documented continuation mapping and exclusions produces the separate **124-cell canonical population** used for published-cohort reporting. Its EOL definition is the first valid measured discharge capacity below **0.88 Ah** (80% of 1.1 Ah nominal); the cycle-1 zero placeholder is ignored. The canonical cohort contains **43 observed EOL cells and 81 right-censored cells**. All 43 observed EOL cells are from the June 2017 batch; May 2017 and April 2018 cells are censored in this audited cohort.

Source fields include cycle and cell identifiers, charge policy, cycle lifetime/summary information, voltage, current, temperature, time, charge/discharge capacity, Q(V) data, internal resistance and discharge dQ/dV where available. Original raw data are preserved. Source time units are retained rather than assumed to be seconds.

### Mendeley

Mendeley data are kept as supplementary SoH evidence. The final report identifies a single-pack limitation; it is not independent multi-cell RUL evidence. Processed records exist, but the current API does not offer a Mendeley live-inference model because a matching loadable trained artifact is not available in this checkout.

## 4. Model catalogue and measured results

### MATR SoH — published-124 cell-wise OOF

The SoH label is measured discharge capacity divided by 1.1 Ah nominal capacity. SoH predictor features exclude discharge capacity and direct capacity transformations to avoid target leakage.

| Model | MAE (percentage points) | RMSE | R² |
|---|---:|---:|---:|
| XGBoost | **0.845** | **1.321** | **0.911** |
| Extra Trees | 0.874 | 1.402 | 0.900 |

The full comparison contains Linear Regression, Ridge, Random Forest, Extra Trees, CatBoost, XGBoost, and a capacity-definition reference row. The reference row is a label-definition check, not a predictive model.

### MATR point RUL — published-124, 43 complete-EOL cells

RUL is total observed EOL cycle minus the observation cycle. The table below shows selected strongest standard-model rows at each evaluated cutoff. Metrics are from cell-grouped evaluation and the observed-EOL population; they are not survival metrics for the 81 censored cells.

| Observation cutoff | Best standard model in stored comparison | MAE (cycles) | RMSE (cycles) | R² |
|---:|---|---:|---:|---:|
| 50 | CatBoost | 35.86 | 58.99 | 0.396 |
| 100 | CatBoost | 36.73 | 63.34 | 0.304 |
| 200 | CatBoost | 32.50 | 54.01 | 0.421 |
| 400 | Random Forest | **11.88** | 29.94 | 0.633 |

RUL baselines are Linear Regression, Ridge, Random Forest, Extra Trees, CatBoost and XGBoost. The threshold detector reports an observed threshold crossing when it occurs; it is not a pre-EOL predictive model. Trend baselines may return no estimate when the fitted degradation slope is unsuitable.

### MATR early-life total cycle-life prediction

This is a different target from remaining cycles at a landmark. It predicts total cycle life from the first N measured cycles and is evaluated only on cells with observed EOL.

| Early observation window | Best stored model | MAE (cycles) | RMSE (cycles) | R² | Eligible event cells |
|---:|---|---:|---:|---:|---:|
| 50 | CatBoost | 40.14 | 72.95 | 0.077 | 43 |
| 100 | Ridge | 30.05 | 50.09 | 0.565 | 43 |
| 150 | Ridge | **25.46** | 47.20 | 0.329 | 42 |

The 150-cycle CatBoost MAE of 29.33 cycles seen in older 140-row/previous-run results is not the best score in the current published-124 metrics. Do not combine these cohorts in a single comparison.

### Physics/protocol hybrid results

This branch adds parsed fast-charge policy descriptors and Q(V) curve level/change features. It runs an XGBoost AFT model that includes censored cells in the survival likelihood, plus point-estimation heads evaluated on observed EOL cells.

| Landmark | AFT C-index | Ridge point RUL MAE | CatBoost point RUL MAE | Event cells at risk |
|---:|---:|---:|---:|---:|
| 50 | 0.887 | 45.77 | 40.64 | 43 |
| 100 | 0.874 | **32.23** | 41.65 | 43 |
| 150 | 0.898 | 28.04 | 32.98 | 42 |
| 200 | 0.899 | 29.85 | 31.18 | 42 |
| 400 | 0.957 | 22.23 | 20.58 | 40 |

The 100-cycle Ridge point head has **12.2% lower MAE** than the stored CatBoost baseline at that cutoff (36.73 → 32.23 cycles), on the same 43 event cells. It is a result for that model, target, and observation point. Hybrid point heads do not win at every cutoff, and their AFT median cycle estimates have poor point-error calibration at some early landmarks. C-index measures risk ranking, not cycle-level RUL accuracy.

### CNN-LSTM / DeepSurv

The pipeline creates `[124, 100, 256, 4]` inputs (voltage, current, temperature, discharge dQ/dV), trains a reconstruction autoencoder and uses a DeepSurv head for relative hazard. The current report/run summary gives pooled five-fold cell-grouped C-index **0.7350** using 124 cells (43 events and 81 censored). DeepSurv returns a relative-risk score; the build does not convert it into calibrated remaining cycles or a failure probability.

### NASA, Mendeley and cross-domain results

NASA SoH includes four cells; its best stored baseline is Linear Regression (MAE 2.80 percentage points, RMSE 3.51, R² 0.875). NASA RUL comparisons use three complete-life batteries and must be treated as exploratory.

NASA-trained SoH models evaluated on MATR have strongly negative R² (best stored row approximately **−34.0** for Extra Trees) and MAE around **26.7 percentage points**. This is poor cross-domain transfer. The comparison does not isolate chemistry effects because sensors, target reference, protocol and source domains differ. Mendeley is supplementary SoH analysis, not an available multi-cell RUL model.

## 5. Anomaly detection, SensorTrust and uncertainty

### Anomaly detection

Isolation Forest, robust MAD and EWMA are retained. Evaluations include source measurements and controlled synthetic corruption of source-derived windows. Injected faults cover Gaussian noise, gradual drift, stuck readings, missing values, spikes, and physically inconsistent values. The labels for these fault experiments are synthetic; original battery records do not include verified real sensor-fault labels. Consequently, reported precision/recall/F1/PR-AUC describe these controlled tests only.

### SensorTrust and decision engine

SensorTrust calculates separate voltage/current/temperature quality scores and checks missingness, robust outliers, noise, drift, stuck readings, physical bounds, irregular time steps, current polarity by charge/discharge phase, and sudden temperature jumps. Its thresholds are configurable heuristics; the scores are not calibrated probabilities.

The evidence-gated engine combines sensor scores, anomaly/shift flags and intervals to produce PREDICT, FLAG, VERIFY, ABSTAIN or RECOMMEND DIAGNOSTIC decisions. In the recorded held-out validation the observed states were 4,516 VERIFY and 222 FLAG; those flags are statistical and are not independently confirmed faults.

### Uncertainty

Split-conformal experiments use cell-wise disjoint train/calibration/test groups. MATR calibration/test sets have 19 calibration cells and 9 test cells, which is small and yields coarse intervals. For MATR RUL, nominal 90% calibration produced 77.8% empirical battery-level coverage and a mean interval width of about 386 cycles. NASA intervals are marked not calibrated due to insufficient independent batteries. Intervals are valid only for their recorded split/task, and no guarantee is claimed under domain shift.

## 6. API and frontend

FastAPI serves the saved artifacts and preprocessed data; it does not train models on each request. Current endpoints include:

- `GET /api/health`, `/api/models`, `/api/model-metrics`
- `GET /api/datasets`, dataset cells, cell detail and cycle detail
- `GET /api/sample`
- `POST /api/predict`, `/api/evaluate`, `/api/sensor-test`

Pydantic schemas, CORS configuration, logging, startup model loading and Swagger UI are implemented in `api/main.py`. Dataset-based prediction uses project feature construction and the saved model’s feature order. Manual tabular inputs must match the trained model schema. Sequence models use selected MATR cells and the stored sequence tensor.

The React/Vite dashboard is a product-style research showcase. It includes the animated landing hero, model approach and architecture, measured result visualizations, research details/limitations, and Model Playground. Most showcase content is from a generated local evidence snapshot. The Playground calls FastAPI through `VITE_API_BASE_URL`; it therefore needs a reachable backend for live inference, data retrieval and SensorTrust testing. The static site can be hosted on Vercel, but a static Vercel deployment does not itself host this Python model service; the API must be separately hosted or converted to a compatible serverless/runtime deployment.

Live dataset predictions use final all-cell model fits for demonstration, and the selected battery may have been in final fitting. The Playground/API warns that displayed held-out metrics come from recorded out-of-fold results; use those OOF rows for evaluation rather than treating a live sample prediction as unseen-cell testing.

## 7. What is complete and what remains limited

### Implemented

- Raw MATR file validation and read-only integrity records; canonical published-124 manifest and separately preserved raw 140-row extraction.
- Cycle, battery, target and sequence feature artifacts.
- NASA and MATR baseline models, MATR early-life predictions, physics/protocol hybrid and CNN-LSTM/DeepSurv training artifacts.
- Cell-wise OOF metrics and predictions, selected SHAP outputs, cross-domain metrics, anomaly experiments, conformal calibration tables, SensorTrust and decision-engine artifacts.
- FastAPI model/data/inference routes and a frontend Model Playground integrated through HTTP.
- Training and launch instructions in the root README and dashboard README.

### Limits that should remain visible

- Only 43 canonical MATR cells have observed EOL; censored cells help survival models but cannot be scored with ordinary known-RUL MAE.
- All observed MATR events are from one batch. Current cell-wise GroupKFold does not establish transfer to a held-out event-bearing batch.
- Standard point RUL, AFT ranking, DeepSurv risk, and early-life total lifetime are different outputs and must not be compared as if they were the same task.
- Some older artifacts use the raw 140-row cohort; the published-124 results are separate. One earlier pending file reports an older DeepSurv C-index (0.6781), while the current run summary, model report and API record 0.7350; the latter is the current aligned artifact value.
- NASA-to-MATR transfer is poor and domain-shifted. Mendeley does not provide a supported live RUL model in this checkout.
- Sensor fault metrics use synthetic corruption rather than observed fault labels. SensorTrust scores and its thresholds are heuristic, not probabilities.
- Conformal RUL intervals are broad and based on small calibration/test cell counts; calibrated output is limited to the saved evaluation partitions.
- The whole application is a research demonstration, not a validated production BMS or a safety controller.

## 8. Reproduction and local launch

From the repository root, run training/evaluation when reproducing the artifacts:

```powershell
.\.venv\Scripts\python.exe scripts\run_phase2.py
.\.venv\Scripts\python.exe scripts\run_final_validation.py
.\.venv\Scripts\python.exe scripts\train_matr_ssl_deepsurv.py
.\.venv\Scripts\python.exe scripts\train_matr_physics_hybrid.py
```

Start the API and frontend in separate terminals:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

```powershell
cd dashboard
npm install
npm run dev -- --host 127.0.0.1
```

Set `VITE_API_BASE_URL` in `dashboard/.env` when the API is not at the default local URL. Swagger UI is available at `http://127.0.0.1:8000/docs` when the API is running.

## 9. Source files and reports

- Training and feature code: [`src/`](../../src/), [`scripts/`](../../scripts/)
- API: [`api/main.py`](../../api/main.py)
- Frontend: [`dashboard/src/App.tsx`](../../dashboard/src/App.tsx), [`ModelPlayground.tsx`](../../dashboard/src/components/ModelPlayground.tsx)
- Technical report: [`BatteryMind_Final_Technical_Report.md`](BatteryMind_Final_Technical_Report.md)
- Executive summary: [`BatteryMind_Executive_Summary.md`](BatteryMind_Executive_Summary.md)
- MATR validation and model results: [`matr_data_validation.md`](matr_data_validation.md), [`matr_model_results.md`](matr_model_results.md), [`matr_physics_protocol_hybrid_report.md`](matr_physics_protocol_hybrid_report.md)
- Cross-domain and uncertainty: [`cross_dataset_analysis.md`](cross_dataset_analysis.md), [`uncertainty_calibration_report.md`](uncertainty_calibration_report.md)
- Sensor and decision logic: [`sensortrust_validation_report.md`](sensortrust_validation_report.md), [`evidence_gated_engine_validation.md`](evidence_gated_engine_validation.md)

