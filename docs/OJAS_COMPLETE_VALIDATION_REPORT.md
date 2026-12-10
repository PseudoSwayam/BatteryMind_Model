# OJAS Complete Validation Report

**Validation refresh:** 9 December 2026. This report describes the latest executable checks in this checkout and separately classifies scientific evidence.

## Overall assessment

OJAS passes the current Python suite (38 tests) and frontend browser suite (2 E2E tests). The local FastAPI service loads the available saved models, serves real MATR data and returns CPDT/AFT predictions and sensor checks. Those results establish software and integration function for tested paths. They do **not** establish high-accuracy early RUL, calibrated live uncertainty, cross-batch EOL generalisation, field fault detection or production BMS readiness.

The current canonical benchmark is 5-fold GroupKFold by cell over the 124-cell MATR analysis population (43 observed EOL events, 81 right-censored). Point MAE/RMSE/R² are scored only on complete EOL event cells at each landmark; survival metrics retain censoring. All 43 event cells are in the June 2017 batch. Thus cell-wise folds test held-out cells from the available population but cannot test EOL transfer to an unseen batch.

## Validation matrix

| Component | What was tested | Testing method | Actual result | Validation status | Remaining limitation |
|---|---|---|---|---|---|
| Dataset and cohort definitions | MATR published124 population, event/censor and threshold reporting | Audited manifests, processed tables and dataset API | 124 cells, 99,198 valid cycle rows, 43 EOL events, 81 censored, 0.88 Ah threshold; raw 140-row extraction is separate | Passed for cohort identity | All events in June-2017 batch; raw and canonical counts must never be silently combined. |
| Preprocessing/features | Landmark features, curve inputs and train/test identity separation | Existing fold-local scripts and manifests; matched benchmark builder checks cell/event/fold/label consistency across OOF artifacts | Shared five-fold GroupKFold manifest `d7d12c4a2cb60356`; no cross-cell split in canonical OOF benchmark | Partially validated | No exhaustive formal proof over every legacy dataset path; hidden batch evaluation unavailable. |
| Tabular model evaluation | SoH and landmark RUL regressors | Grouped OOF metrics; event-only point labels | MATR SoH best XGBoost: MAE 0.845 percentage points, RMSE 1.321, R² 0.911; RUL best tabular MAE 41.29/38.89/35.77/33.95/14.97 cycles at 50/100/150/200/400 | Experimental research evaluation | SoH is a cycle-level row metric with grouping by cell; RUL events only n=40–43. Near-zero/negative R² at several RUL landmarks. |
| CPDT-RUL | Latent trajectory crossing and per-landmark RUL | Saved held-out OOF results, residual diagnostics, trajectory alternatives/ablations | MAE 77.05/59.18/46.97/47.67/14.11; weak through 200; L400 edge vs ExtraTrees is 0.86 cycles and bootstrap includes zero | Experimental; not point-accuracy improvement | No validated electrochemical mechanism. Early point scores trail the simpler baselines. |
| PhysicsProtocol hybrid | Ridge/CatBoost heads under same 100-cycle folds | Matched OOF head-to-head and cell-paired bootstrap | Ridge MAE 32.88 vs RandomForest 38.89; reduction 6.01 cycles, paired 95% interval -2.05 to 18.08. Hybrid CatBoost MAE 42.45 vs standard 40.80 | Partially validated; point estimate promising but inconclusive | Only 43 cells, no independent-batch event test; old 12.2% headline was unmatched. |
| Multi-view | Temporal + sparse Q(V) + operating views and ablations | Five cell folds, three seeds, saved OOF and ablation outputs | Mean MAE 64.80/50.46/45.71/56.40/33.45; better later survival ranking but no point-MAE win over the tabular winner | Experimental | The Q(V) view is sparse; seed/fold variability is descriptive, not population CI. |
| Censor-aware survival | Event/censor likelihood and time-dependent metrics | Fold-local censoring KM; independent scikit-survival cross-check | Uno C/Brier/IBS implementations match external library to ~1e-17 mean absolute difference. Multi-view Uno C at L400 0.947; DeepSurv fold mean Uno C 0.749 ± 0.041 | Metric implementation passed; model evidence experimental | Small events/fold; censoring assumptions not proven. C-index is not point RUL accuracy. DeepSurv remains relative risk. |
| Uncertainty/calibration | Train/calibration/test cell isolation and coverage/width | 74/25/25 cell split, nine calibration events per landmark | At nominal 90%, test coverage 100% in observed small test sets, but mean widths ~365–947 cycles | Experimental / not calibrated for live inference | Tiny event samples and broad intervals. Artifact is not applied to final all-cell fit; MC-dropout bands uncalibrated. |
| OOD | Cell-disjoint feature-shift screen | Held-out in-cohort plus synthetic perturbations | v2 in-cohort flag rate ~4.2%; 20% missingness 100% flagged; protocol shift 2 SD ~7.4%; subtle Gaussian/stuck shifts near baseline | Experimental robustness test | Artificial distribution shifts, not labeled real-world domain changes. |
| SensorTrust | Quality/outlier/drift checks on measured curves and controlled fault copies | API endpoint and browser workflow; actual MATR curve input with injected fault copy | Temperature-spike test returns baseline and post-injection findings, quality/severity/decision and newly increased finding list | Partially validated software behavior | Source sensor windows can already be flagged; not every injection is separable from baseline. Heuristic score, not a physical-fault label. Raw sensor tensor only covers cycles 1–100. |
| Decision engine | Five evidence-gate states and reason mapping | Unit tests for priority branches plus API contract assertions | PREDICT/FLAG/VERIFY/ABSTAIN/RECOMMEND DIAGNOSTIC preserved; reason codes returned; later CPDT landmark with no same-cycle sensor record returns VERIFY | Passed for tested branches | Thresholds are configurable heuristics; not safety policy or validated risk thresholds. |
| Backend/model loading | Health, artifact registry and prediction/evaluation/sensor endpoints | FastAPI TestClient plus local HTTP requests | All 53 API-available models listed; tested CPDT predict/evaluate and SensorTrust responses HTTP 200 | Passed for tested paths | Does not validate every model/task/data combination; local model files needed. |
| Website/API integration | Model Playground loads model/cell, runs prediction, retrieves OOF evaluation and tests sensor input | Playwright Edge E2E | 2 browser tests passed, including live CPDT workflow, OOF display, temperature fault test and dataset API cohort definitions | Passed for covered paths | UI displays local research API; cloud deployment requires separately hosted Python service and artifacts. |
| Research artifact generation | OOF benchmark assembly and reproducibility metadata | Executed `build_ojas_final_benchmark.py` on saved OOF artifacts; validates cell/fold/label consistency | 11,201 normalized OOF records, 122 model/config rows, 22 paired bootstrap comparisons; append-only manifest and files generated | Passed for this artifact set | Rebuild requires source experiment artifacts and a new output directory. It does not retrain models. |
| Automated software tests | Existing and newly added unit/API tests | Latest `.venv` pytest run | 38 passed, 2 non-failing dependency deprecation warnings | Passed | No frontend component-level unit framework; E2E has 2 scenarios. |
| Reproducible environment | Python build/compile and browser dependencies | `compileall`, local package/environment, documented commands | Compilation passed; backend and Vite returned HTTP 200; two Edge E2E tests passed | Passed for current machine | Windows-local CUDA/artifacts; not a portable cloud bundle. |

## Consolidated model performance

The following SoH estimates are percentage points. All MATR models use the same cell-wise split, 124 cells and 99,198 cycle rows. The target definition row is excluded because it is a formula, not a predictor.

| Dataset/task | Model | MAE | RMSE | R² | Population/split |
|---|---|---:|---:|---:|---|
| MATR SoH | Linear Regression | 1.607 | 2.339 | 0.721 | 124 cells; 5-fold GroupKFold |
| MATR SoH | Ridge | 1.607 | 2.339 | 0.721 | 124 cells; 5-fold GroupKFold |
| MATR SoH | Random Forest | 0.897 | 1.467 | 0.890 | 124 cells; 5-fold GroupKFold |
| MATR SoH | Extra Trees | 0.874 | 1.402 | 0.900 | 124 cells; 5-fold GroupKFold |
| MATR SoH | CatBoost | 0.964 | 1.464 | 0.891 | 124 cells; 5-fold GroupKFold |
| MATR SoH | XGBoost | 0.845 | 1.321 | 0.911 | 124 cells; 5-fold GroupKFold |
| MATR early-life total cycle life from first 50 cycles | CatBoost | 40.14 cycles | 72.95 cycles | 0.077 | 43 complete-EOL cells; grouped 5-fold |
| MATR early-life total cycle life from first 100 cycles | Ridge | 30.05 cycles | 50.09 cycles | 0.565 | 43 complete-EOL cells; grouped 5-fold |
| MATR early-life total cycle life from first 150 cycles | CatBoost | 29.33 cycles | 53.75 cycles | 0.130 | 42 complete-EOL cells; grouped 5-fold |
| NASA SoH | XGBoost | 2.970 percentage points | 3.701 percentage points | 0.861 | 4 batteries, 636 cycles; grouped by battery |

Early-life rows predict **total measured cycle life**, not remaining RUL, and use complete EOL cells only. They come from `results/metrics/published_124_early_life_metrics.csv`, a separate experiment from the current canonical point-RUL registry. NASA RUL estimates use only three complete batteries; see `results/metrics/baseline_comparison.csv` and do not compare those values directly with MATR. The main comparison artifacts contain no matched held-out Mendeley SoH/RUL score, so Mendeley remains supplementary rather than a performance claim.

## Statistical validity and leakage safeguards

- Every row from a cell is grouped under a single outer fold. The canonical fold manifest is shared by the registered baseline models, CPDT OOF records, hybrid head-to-head and other comparison artifacts. The new benchmark builder rejects differences in labels, event state or fold assignment for a cell/landmark.
- Point RUL errors are computed on observed EOL cells only; censored cells are not given exact RUL labels. Cohort and censor counts remain in the results.
- Landmark histories are truncated at the prediction cycle in the evaluation/training pipelines. The model metadata and experiment reports document target definitions and features.
- Survival censor distributions are fit on training folds, and survival metrics were cross-checked independently.
- Uncertainty split uses separate cell IDs for train, calibration and test.
- Evidence supports the tested, versioned pipelines. This report does not assert a perfect static leakage proof of every historical notebook or unrelated preprocessing script.

## Separate dataset definitions

- **MATR canonical analysis:** 124 cells, 99,198 valid cycle rows, 43 events, 81 censored; 0.88 Ah threshold; cycle-1 zero placeholder excluded. Raw 140-row extraction is retained separately. All events are from batch June 2017.
- **NASA:** cells B0005/B0006/B0007/B0018. SoH uses grouped cycle rows and a 1.4 Ah end-of-life threshold (70% of 2 Ah nominal). Only three complete observed EOL outcomes support the recorded NASA RUL task; these scores are exploratory and highly sample-limited.
- **Mendeley:** supplementary SoH/data workflow; this repository does not establish a matched loadable Mendeley RUL artifact and independent RUL evaluation.
- **MATR 2018 diagnostics:** separate diagnostic/auxiliary data; not merged as the 124-cell lifetime cohort.

## Software correctness vs scientific validity vs field validation

- **Software correctness:** code/API/UI returns expected structures and states for covered test inputs. Current suites pass for tested paths.
- **Statistical validity:** split, target and metric choices reflect the desired estimand. OJAS has cell-wise OOF and censor-aware measures, but small event counts and one event-bearing batch limit inference.
- **Real-world validation:** transfer to new chemistries, cells, batches, sensors, temperatures, loads and pack/BMS operation. This has not been established.

## Explicit unresolved limitations

1. No held-out-batch EOL validation: all canonical MATR events are in one batch.
2. Small calibration population: nine event cells per landmark; broad intervals and no live-calibrated interval.
3. DeepSurv is relative risk; fold-training risk artifacts needed for baseline-hazard conversion were not saved.
4. Synthetic OOD/fault experiments do not establish real fault precision/recall.
5. SensorTrust's raw measured curve archive ends at cycle 100; later same-cycle evidence is unavailable and the API reports it.
6. NASA RUL validation has only three complete cells; Mendeley does not have a corresponding validated RUL benchmark.
7. CPDT does not outperform tree point baselines through 200 cycles. Protocol/stage improvements are inconsistent/inconclusive.

## Commands and latest results

```powershell
.\.venv\Scripts\python.exe -m compileall -q api scripts src tests
.\.venv\Scripts\python.exe -m pytest -q
cd dashboard
npm run test:e2e
npm run build
```

Latest run recorded for this report: **38 passed** in Python; **2 passed** in Edge Playwright E2E; `npm run build` passed. The build emitted the existing large JavaScript/WebGL chunk warning (about 923 kB and 1,118 kB uncompressed for the GL and main chunks). The Python suite shows two non-failing pytest/Starlette/httpx deprecation warnings.

Additional documented research reproduction commands appear in `OJAS_MODEL_BENCHMARK.md`, `OJAS_SURVIVAL_EVALUATION.md`, `OJAS_UNCERTAINTY_CALIBRATION.md`, `OJAS_OOD_SENSORTRUST_VALIDATION.md` and `OJAS_DEPLOYMENT.md`.
