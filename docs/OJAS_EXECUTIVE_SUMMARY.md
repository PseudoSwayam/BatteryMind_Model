# OJAS Executive Summary

## In one sentence

**OJAS is a battery research platform that estimates battery health and lifetime from cycling measurements, then checks whether the available evidence is reliable enough to act on the estimate.**

## Executive overview

Batteries gradually lose the amount of energy they can deliver. OJAS studies that change using measured charge and discharge records. It estimates State of Health (how much usable capacity remains relative to a reference) and Remaining Useful Life (how many cycles remain before the dataset's end-of-life threshold), and tests whether early-cycle patterns can indicate eventual lifetime. It also includes a trajectory model that predicts how capacity may evolve, survival methods that retain batteries whose failure was not observed, and sensor/data-quality checks that can ask a user to verify evidence instead of treating every model output as certain. Its strongest current measured results are from the canonical 124-cell MATR research cohort. It is a research proof of concept, not a validated vehicle battery-management system.

## Short explanations

### 30 seconds

“OJAS looks at battery cycling data and estimates how healthy a cell is and how much useful life may remain. It compares several models, including standard machine-learning baselines and a model that forecasts a degradation curve. Some test cells never reached the end-of-life limit during the experiment; OJAS keeps those partial histories for survival analysis instead of pretending their lifetimes are known. It also checks sensor evidence and can ask for verification when the input or uncertainty is not good enough.”

### One minute

“Battery health is not directly visible from one reading. It changes over repeated charge and discharge cycles, and remaining life is difficult to estimate because cells age differently and some experiments stop before a cell reaches the end-of-life threshold. OJAS uses cycle measurements from NASA and MATR research datasets to estimate State of Health, remaining cycles, and—in early-life experiments—eventual cycle life. Its tree models are strong point-prediction baselines. Its CPDT-RUL model follows a latent capacity-degradation trajectory and estimates life from when that trajectory crosses the dataset-specific threshold. Survival models use both completed and right-censored cell histories. Finally, SensorTrust and the evidence gate provide quality and distribution-shift checks; if uncertainty is uncalibrated or evidence is missing, the application can return VERIFY instead of presenting a prediction as dependable. The system has been tested as a research prototype, but its current dataset does not establish transfer to new battery batches or field deployment.”

## Problem and motivation

- **SoH:** an estimate of present capacity relative to a stated reference capacity. For MATR, the experiment uses a 1.1 Ah nominal reference and its analysis EOL threshold is 0.88 Ah.
- **RUL:** remaining cycles from an observation point to the dataset-specific EOL crossing. It is different from total cycle life.
- **Degradation:** a battery's usable capacity changes over cycles, with cell-to-cell variability, measurement noise and potentially changing rates.
- **Early-life prediction:** at an early landmark, the model has little history on which to estimate long-term behavior; an accurate ranking is not automatically an accurate cycle count.
- **Right-censoring:** a cell is still above the EOL limit when observations end. Its lifetime is known only to exceed the recorded follow-up, not to equal that follow-up.
- **Evidence quality:** missing, unusual or shifted measurements can make an otherwise valid model output misleading. OJAS uses quality checks and a decision gate, though its uncertainty is not yet calibrated for live RUL.

These questions matter to EV battery monitoring, energy storage, maintenance planning and battery lifecycle management. Those are intended application areas. OJAS has not been validated on live EV packs, commercial storage sites or operational BMS telemetry.

## Five key capabilities

1. Cell-wise SoH and RUL baselines, including Ridge, Random Forest, Extra Trees, CatBoost and XGBoost where available.
2. CPDT-RUL latent capacity trajectory and EOL-threshold-crossing inference.
3. Survival training/evaluation that accounts for event and right-censored outcomes.
4. Multi-view experiments that combine temporal history, sparse Q(V) curve information and operating-condition features.
5. FastAPI-backed Model Playground with actual measured MATR samples, prediction/OOF comparison and SensorTrust fault experiments.

## Three strongest technical achievements

1. **Censor-aware cohort handling:** the canonical MATR analysis keeps 124 cells (43 events and 81 censored) and does not invent exact RUL labels for censored cells.
2. **Comparable model evaluation:** the current canonical benchmark uses a shared five-fold GroupKFold cell manifest and reports event-only point errors separately from censor-aware survival metrics.
3. **Evidence-aware live application:** saved model inference is connected to the website; sensor evidence availability is explicit; decision responses include machine-readable reason codes, and unsupported live uncertainty routes to verification.

## Actual system flow

```mermaid
flowchart LR
    A[Research battery data<br/>NASA · MATR · Mendeley] --> B[Dataset-specific parsing<br/>integrity and cohort rules]
    B --> C[Cycle features<br/>voltage · current · temperature<br/>capacity · Q(V) · protocol]
    C --> D1[SoH point models]
    C --> D2[Landmark RUL baselines]
    C --> D3[CPDT-RUL trajectory<br/>plus survival likelihood]
    C --> D4[DeepSurv / AFT<br/>risk or survival outputs]
    C --> D5[CNN-LSTM curve<br/>reconstruction / anomaly score]
    D1 --> E[FastAPI inference and evaluation]
    D2 --> E
    D3 --> E
    D4 --> E
    D5 --> E
    E --> F[SensorTrust + OOD checks<br/>where evidence exists]
    F --> G[Decision gate<br/>PREDICT · FLAG · VERIFY<br/>ABSTAIN · RECOMMEND DIAGNOSTIC]
    G --> H[React/Vite OJAS<br/>Model Playground and results]
```

## Component guide and implementation status

| Component | Input and processing | Output | Status and evidence |
|---|---|---|---|
| Dataset ingestion | NASA MATLAB; MATR raw v7.3/HDF5 batches and canonical cohort loader; supplementary Mendeley tables | Preserved batch/cell IDs, cycle tables and targets | Implemented. Raw MATR extraction and published-124 cohort are kept distinct; canonical manifest has 124 cells and 99,198 valid cycle rows. |
| Feature engineering | Cycle voltage/current/temperature, capacity, durations, resistance when present, Q(V) summaries, protocol descriptors and historical trends | Tabular features, aligned curve tensors and temporal history | Implemented across separate pipelines. Not every source field is available at every cycle; missing measurements are not fabricated. |
| SoH prediction | Dataset-specific cycle/measurement features; capacity excluded from MATR predictors where it defines SoH target | SoH percentage estimate | Implemented/evaluated. MATR published124 XGBoost MAE 0.845 percentage points, RMSE 1.321, R² 0.911 on cell-grouped folds. |
| Direct RUL baselines | Landmark-truncated historical features | Remaining cycles to observed EOL, for event cells | Implemented/evaluated. MATR best tabular MAE ranges from 41.29 at 50 cycles to 14.97 at 400 cycles; only 40–43 event cells contribute. |
| CPDT-RUL | Historical cycle features, latent nonnegative degradation rate, robust capacity observations and event/censor term | Future latent-capacity curve and threshold-crossing RUL distribution | Implemented/evaluated experimentally. Point errors trail tree baselines through 200 cycles; slight 400-cycle edge is inconclusive. |
| PhysicsProtocol hybrid | Early history plus Q(V) and charge-protocol descriptors; Ridge/CatBoost heads | SoH, point RUL and AFT survival estimates | Implemented/evaluated. Matched 100-cycle Ridge MAE 32.88; paired confidence interval crosses zero. |
| Multi-view | Temporal, sparse Q(V) and operating-condition views fused in a compact encoder; auxiliary reconstruction/prediction objectives tested | Point RUL, trajectory and survival ranking outputs | Implemented/ablated. It does not improve point MAE over tabular winners; survival ranking is stronger at later landmarks. |
| Survival | Event/censor label, observed time and fold-local censoring curve | Risk ranking, AFT survival distribution and censor-aware scores | Implemented/evaluated. Metric implementations cross-checked to numerical precision against scikit-survival; DeepSurv is relative risk only. |
| Uncertainty | Cell-disjoint conformal calibration and stochastic trajectory samples | Exploratory quantiles/intervals | Experimental. Intervals are broad; calibration has nine event cells per landmark and is not attached to final-refit live predictions. |
| OOD | Standardized feature-space distance, range and missingness rules calibrated on disjoint cells | Shift signal and threshold flag | Experimental. Synthetic tests only; subtle noise/stuck-value shifts are often missed. |
| SensorTrust | Available intra-cycle MATR sensor windows, with threshold-based quality/outlier/drift checks | Quality score, issues, severity and modified-vs-original evidence | Implemented as heuristic research checks. Archived tensor covers cycles 1–100; a flagged trace is not proof of a physical fault. |
| Decision engine | Sensor quality, anomalies, shift, diagnostics and interval calibration/width | PREDICT, FLAG, VERIFY, ABSTAIN or RECOMMEND DIAGNOSTIC | Implemented. Missing sensor evidence and uncalibrated uncertainty lead to verification; reason codes are included in API output. |
| Website/API | Actual selected dataset/cell/landmark and loaded artifacts | Live inference, saved held-out comparison and sensor checks | Implemented and integration-tested locally. Local artifacts/backend are not deployed as a managed cloud service. |

## Measured performance at a glance

Canonical MATR point-RUL results (pooled OOF; observed event cells only):

| Landmark | Best tabular baseline | MAE cycles | CPDT-RUL MAE cycles |
|---:|---|---:|---:|
| 50 | Extra Trees | 41.29 | 77.05 |
| 100 | Random Forest | 38.89 | 59.18 |
| 150 | CatBoost | 35.77 | 46.97 |
| 200 | CatBoost | 33.95 | 47.67 |
| 400 | Extra Trees | 14.97 | 14.11 |

The hybrid Ridge point estimate improves on the 100-cycle tabular winner in this fixed set, but a paired cell bootstrap includes no improvement. The 12.2% historical headline used a different fold setup and is not the current matched estimate.

## Research maturity and practical relevance

OJAS is a **research proof of concept with a working local inference demonstration**. It is suitable for demonstrating battery-cycle analytics, cell-wise evaluation, survival treatment of censored lifetimes and evidence-gated software behavior. It is not yet a high-accuracy early-life RUL system: it lacks EOL events in held-out MATR batches, has small event counts, lacks field-labeled sensor faults and does not provide calibrated live RUL intervals.

Application promise includes earlier awareness of degradation, support for maintenance planning and avoiding unsupported predictions. Those are potential benefits, not benefits measured in deployed fleets. The next research value is to improve early-landmark point accuracy and calibration while validating on truly separate battery populations—capabilities not established by current data.

## Repository evidence

- Main consolidated findings: `docs/OJAS_FINAL_RESEARCH_REPORT.md`
- Canonical benchmark: `docs/OJAS_MODEL_BENCHMARK.md`, `results/metrics/ojas_benchmark/final_v1/`
- API and dashboard: `api/main.py`, `dashboard/src/App.tsx`, `dashboard/src/components/ModelPlayground.tsx`
- CPDT: `src/cpdt_rul.py`, `scripts/train_cpdt_rul.py`, `docs/OJAS_CPDT_RUL_VALIDATION.md`
- Survival and uncertainty: `docs/OJAS_SURVIVAL_EVALUATION.md`, `docs/OJAS_UNCERTAINTY_CALIBRATION.md`
- OOD and SensorTrust: `src/sensortrust.py`, `src/decision_engine.py`, `docs/OJAS_OOD_SENSORTRUST_VALIDATION.md`
- Limits: `docs/OJAS_RESEARCH_LIMITATIONS.md`
