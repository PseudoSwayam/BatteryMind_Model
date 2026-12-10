# BatteryMind dashboard knowledge map

This document is the evidence index for the React explorer. The dashboard uses the checked-in snapshot at `src/data/projectData.json`; regenerate it from the repository root with `python dashboard/scripts/build_snapshot.py` (or the project venv Python). The browser app does not load raw data or model weights.

## Project purpose

BatteryMind is an offline research proof of concept for battery state of health (SoH), remaining useful life (RUL), early-life total lifetime, anomaly scoring, and evidence-gated sensor decisions. Its primary prediction/evaluation cohorts are MATR Severson 2019 and four NASA aging cells. Mendeley is supplementary; MATR 2018 diagnostics are exploratory and kept separate.

## Cohorts and dataset facts

| Source | Verified scope | Usage and limitation | Evidence |
|---|---|---|---|
| MATR Severson 2019 | 3 MATLAB v7.3 batches, 140 source rows, 124 canonical paper cohort, 99,322 processed rows, 99,198 valid cycle records, 43 observed EOL and 81 right-censored | Main model and survival cohort. All 43 EOL events belong to June 2017, so cell-grouped CV cannot test batch transfer. | `results/reports/matr_data_validation.md`; `dataset/processed/matr_cycle_features_published_124.csv`; `dataset/processed/ssl_deepsurv/matr_survival_targets.csv` |
| NASA Ames | Four main development batteries B0005/B0006/B0007/B0018; 636 cycle feature records | Leave-one-battery-out evaluation. NASA target definitions are kept separate from MATR. | `results/metrics/nasa_model_comparison.csv`; `src/batterymind.py`; `src/phase2_pipeline.py` |
| Mendeley industrial LFP | One pack sequence, 3,000 rows, 17 source variables | Supplementary SoH models were trained. RUL was skipped because its cycle-count label leaks the cycle position. No independent sensor-fault labels. | `results/reports/data_inventory.csv`; `results/metrics/model_comparison.csv`; `dataset/processed/mendeley_cycle_features.csv` |
| MATR 2018 diagnostics | Three schema-specific diagnostic/variable-charge files | Inventory only; no unified comparable supervised benchmark was established. | `results/reports/data_inventory.csv` |

The raw Severson validation found 46/48/46 source rows in the May/June/April batches and 38,811/24,920/51,007 cycle records. Per-cell fields include barcode, channel, source cycle life, cycle groups, charging policy, summary fields, and voltage/current/temperature/capacity diagnostic arrays. Source time units are retained without conversion. No temperature or resistance values are fabricated.

## Targets, inputs, and metric meanings

- **SoH (%)** is a continuous capacity-health target. MATR reference capacity is 1.1 Ah in the source study; NASA uses its own project-defined target. The safe MATR SoH feature set excludes measured discharge capacity and direct capacity transforms.
- **RUL (cycles)** is remaining cycles at an observed landmark. RUL evaluation uses current/historical cycle measurements; the lifetime label is not an input. For the hybrid's point heads, point errors use complete EOL cells only.
- **Total cycle life (cycles)** is estimated from early observed cycles 50, 100, or 150. Inputs are constrained to the selected early window.
- **Survival event/time** uses event=1 for observed EOL and event=0 for right-censoring at the last observed cycle. The AFT likelihood and concordance evaluation retain censored records.
- **Anomaly labels** exist only for controlled synthetic corruption in evaluated detectors. Synthetic precision/recall/F1/PR-AUC are not real-fault validation.
- **MAE/RMSE/R²** evaluate continuous regression predictions. **C-index** evaluates survival-risk ordering, not point RUL or calibrated event probability. **SHAP** values describe model output attribution and are not predicted targets.

## Baselines: implementation and status

The shared baseline builder in `src/phase2_pipeline.py` implements Linear Regression, Ridge, Random Forest, Extra Trees, CatBoost, and XGBoost for the tasks where applicable. Tree GPU configurations use CUDA ordinal 0 on the RTX 5060; the linear models and sklearn forests run on CPU. MATR/NASA group evaluation results are in `results/metrics/final_baseline_*` and `results/metrics/nasa_model_comparison.csv`.

Baseline algorithms are documented as follows:

- **Linear Regression:** least-squares linear combination of imputed/scaled features.
- **Ridge:** linear regression with L2 penalty; early-life baseline applies variance filtering and top-15 univariate feature selection.
- **Random Forest:** bootstrap ensemble of 160 trees for baseline tasks; mean aggregation.
- **Extra Trees:** randomized tree ensemble with 160 estimators; mean aggregation.
- **CatBoost:** gradient-boosted trees; shared baseline uses 160 iterations, depth 5, learning rate 0.05 for standard tasks. Hybrid CatBoost has a separate configuration.
- **XGBoost:** regularized gradient-boosted trees; shared baseline uses histogram tree construction with 200 estimators, depth 5, learning rate 0.05.

These are algorithmic diagrams; exact fitted tree topologies are not available in the dashboard snapshot. Trained/evaluated status is sourced from metric records and verified model metadata, not inferred from a filename.

## Developed models and reconstructed architectures

### Self-supervised CNN-LSTM + DeepSurv

**Status:** trained, 5-fold cell-grouped evaluated, and final all-cell artifact saved; all model architecture facts below are reconstructed from `scripts/train_matr_ssl_deepsurv.py`.

**Input:** tensor `[124, 100, 256, 4]` (cells × cycles × normalized within-cycle time steps × voltage/current/temperature/discharge dQ/dV), an observation mask, and cycle lengths. Four intra-cycle signals are interpolated with SciPy; missing measurements stay masked.

**Encoder, per cycle:** Conv1d 4→32 (k=7, s=1, p=3), BatchNorm, GELU, channelwise Dropout2d p=.3; Conv1d 32→64 (k=5, s=2, p=2), BatchNorm, GELU, Dropout2d p=.3; Conv1d 64→64 (k=3, s=2, p=1), BatchNorm, GELU. At 256 time points, sequence lengths become 256→128→64. Mean and max pooling concatenate the 64 channel values into 128 features per cycle. A 2-layer, batch-first LSTM maps 128 to hidden size 96, with inter-layer dropout .2. Packed sequences respect cell cycle lengths.

**Self-supervised decoder:** each 96-dimensional cycle representation passes through a Linear layer to 32×64, reshapes to 32 channels × 64 positions, then ConvTranspose1d 32→16 (k=4, s=2, p=1) and 16→4 (same), producing 256 positions and reconstructing the four input channels. Masked MSE trains on the first 50 cycles in each fold's training cells. Mahalanobis distance over reconstruction errors uses a training-calibrated 99th percentile threshold.

**Survival head:** frozen encoder outputs are masked-mean-pooled across observed cycles; MLP Linear 96→64, ReLU, Dropout(.2), Linear 64→32, ReLU, Linear 32→1 outputs a relative-risk score. Cox partial likelihood trains the head using events and right-censored cells. The score is a risk ranking, not a calibrated survival probability or direct cycle estimate.

**Recorded output:** pooled OOF C-index 0.7350. The synthetic +15 °C temperature impulse detector had precision .2039, recall .0169, F1 .0313; do not characterize this as real fault performance. Artifacts: `models/matr/self_supervised_deepsurv/`, `results/metrics/self_supervised_deepsurv/`, `results/reports/matr_ssl_deepsurv_report.md`.

### Physics/protocol hybrid

**Status:** trained and 5-fold cell-grouped evaluated; source is `scripts/train_matr_physics_hybrid.py`, metrics `results/metrics/physics_protocol_hybrid/`.

- **SoH XGBoost:** cycle summaries and lags plus parsed charge policy descriptors; capacity-based inputs excluded. GPU XGBoost, 280 estimators, depth 4, eta .035, regularized, histogram tree method.
- **Landmark survival XGBoost AFT:** early-cycle history summaries, Q(V) per-bin mean/std/latest/slope and change from cycle 10, and parsed fast-charge descriptors. Right-censored lower/upper labels train XGBoost `survival:aft` with normal distribution, scale 1, 220 rounds, depth 2, eta .035. OOF scoring is at landmarks 50/100/150/200/400, restricted to cells still at risk.
- **Point heads:** Ridge uses median imputation, variance threshold, top-15 `f_regression` selection, standard scaling, and alpha 10. CatBoost point head uses GPU, 220 iterations, depth 2, learning rate .03, L2 leaf regularization 12. These point-head errors are on complete EOL cells; censored cells remain in AFT training.

At 100-cycle RUL, the physics/protocol Ridge head scored MAE 32.234, RMSE 51.597, R² .538 on the same 43 cells as the stored CatBoost baseline (36.729 / 63.344 / .304). This is the clearest measured point-RUL gain. The hybrid did not beat best stored early-life total-life or SoH baselines. AFT C-index spans .874–.957, while AFT median cycle errors are poor early in life; do not use it as point RUL. Every observed failure in this cohort is June 2017, leaving batch transfer unresolved.

### SensorTrust and Evidence-Gated Decision Engine

These are transparent rules/quality checks, not learned neural architectures. `src/sensortrust.py` implements missingness, physical-bound, robust outlier/drift, and sensor quality scoring. `src/decision_engine.py` gates outputs to PREDICT/FLAG/VERIFY/ABSTAIN using configurable thresholds and optional prediction uncertainty/shift/anomaly signals. `results/metrics/sensortrust_fault_metrics.csv` evaluates synthetically corrupted held-out windows; the synthetic labels are not real-world fault annotations.

## Training, validation, and evidence

- Baselines use cell-wise GroupKFold on MATR and leave-one-battery-out on the primary NASA cohort. Early-life splits keep each cell in one fold.
- CNN-LSTM/DeepSurv cross-validation fits normalization, autoencoder, threshold, and survival head within each training fold, then refits on the full cohort after OOF scoring.
- Physics/protocol AFT uses censored likelihood. Point-model metrics are complete-case and should not be equated with survival concordance.
- Cross-domain NASA→MATR SoH is recorded separately. Feature mappings and score rows are in `results/metrics/cross_dataset_results.csv`; large negative R² reflects a domain mismatch and is not evidence of transfer.
- SHAP values are present in `results/metrics/shap_feature_comparison.csv`; no hybrid SHAP result is documented, so the UI must not imply one.
- Boosted model epoch curves for traditional baselines are not documented. The dashboard plots only recorded CNN-LSTM/DeepSurv training-log values.
- Real inference API or deployment endpoint: not found. A displayed OOF example must say it is an offline held-out prediction.

## Source reference index

`README.md`; `src/batterymind.py`; `src/phase2_pipeline.py`; `src/matr_loader.py`; `src/matr_integrity.py`; `src/sensortrust.py`; `src/decision_engine.py`; `scripts/train_matr_ssl_deepsurv.py`; `scripts/train_matr_physics_hybrid.py`; `scripts/run_final_validation.py`; `results/reports/data_inventory.csv`; `results/reports/matr_data_validation.md`; `results/reports/matr_ssl_deepsurv_report.md`; `results/reports/matr_physics_protocol_hybrid_report.md`; the CSV/JSON artifacts under `results/metrics/`.
