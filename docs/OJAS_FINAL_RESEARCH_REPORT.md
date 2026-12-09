# OJAS Final Research and Model Development Report

**Audit date:** 9 December 2026  
**Status:** Existing model experiments consolidated; benchmark-integrity checks and decision reason-code coverage added in this continuation.

## Executive summary

OJAS/BatteryMind is a working battery prognostics research platform with NASA, MATR/Severson and supplementary Mendeley workflows; tabular SoH/RUL, hybrid, trajectory, survival, anomaly and sensor-quality components; FastAPI inference; and a React/Vite research interface. The central current evidence is the canonical MATR-124 cohort: 124 cells, 43 observed EOL and 81 right-censored, using its 0.88 Ah (80% nominal) threshold. Point RUL is evaluated only on actual event cells and uses a shared five-fold cell-grouped manifest.

The strongest single point-RUL results are still compact tabular baselines. Best MAE by landmark is ExtraTrees 41.29 cycles at 50, RandomForest 38.89 at 100, CatBoost 35.77 at 150, CatBoost 33.95 at 200, and ExtraTrees 14.97 at 400. The joint CPDT model is weak at early landmarks (MAE 77.05–59.18 through 100; negative R² at 50–200), and is only 0.86 cycles better than ExtraTrees at 400; paired cell-bootstrap uncertainty spans no difference. Physics/protocol Ridge has an encouraging matched 100-cycle MAE 32.88 versus RandomForest 38.89, but its paired interval also crosses zero. The previous 12.2% claim is not a supported matched-fold claim.

Survival ranking and point cycle error are distinct: multi-view Uno C-index reaches 0.947 at 400 cycles but its point MAE remains worse than the tabular winner at all landmarks. DeepSurv is relative risk, not RUL. RUL intervals are broad and too weakly sampled to claim calibration. OOD and sensor fault checks are synthetic software checks, not real-world fault validation.

## Existing architecture and RUL pipeline audit

The repository retains dataset loading and feature builders; canonical and raw MATR cohorts; point regressors; physics/protocol hybrid heads; CPDT monotone latent degradation trajectory plus event/censor likelihood; multi-view curve/temporal/operating encoders; AFT and DeepSurv survival models; anomaly/OOD, SensorTrust, decision engine, FastAPI and React dashboard. Existing model checkpoints, training records, OOF predictions and experiment reports were reviewed; this report reuses saved evidence. The canonical matched benchmark script in this continuation consumes saved OOF predictions and explicitly checks labels, event status and folds before comparing.

CPDT estimates a latent health trajectory with nonnegative degradation rate, observation fitting and a right-censor-aware event-time objective. It infers RUL from the learned EOL threshold crossing (MATR 0.88 Ah; NASA uses the separately documented 1.4 Ah threshold). Raw observed capacity is not constrained to be monotone. The scalar tabular models predict remaining cycles at a landmark directly and are scored on event cells. DeepSurv predicts relative risk; AFT/multi-view survival functions produce model-implied event-time distributions, with no claim that their probabilities are calibrated.

## Canonical benchmark and interpretation

The complete 122-row configuration summary and 11,201-row normalized OOF table are in `results/metrics/ojas_benchmark/final_v1/`. The canonical summary uses matched group folds and pooled event-only point metrics; censored counts remain visible. See [OJAS_MODEL_BENCHMARK.md](OJAS_MODEL_BENCHMARK.md) for the full results, paired bootstrap comparisons, stage replication and reproduction command.

| Landmark | Best tabular | MAE | RMSE | R² | CPDT MAE | CPDT R² |
|---:|---|---:|---:|---:|---:|---:|
| 50 | ExtraTrees | 41.29 | 67.39 | 0.212 | 77.05 | -0.934 |
| 100 | RandomForest | 38.89 | 69.48 | 0.162 | 59.18 | -0.282 |
| 150 | CatBoost | 35.77 | 58.24 | -0.021 | 46.97 | -0.570 |
| 200 | CatBoost | 33.95 | 57.23 | 0.014 | 47.67 | -2.011 |
| 400 | ExtraTrees | 14.97 | 33.19 | 0.468 | 14.11 | 0.668 |

At L100, the matched Ridge hybrid's observed MAE reduction against RandomForest is 6.01 cycles (15.45% of baseline MAE), but its 95% paired bootstrap interval is -2.05 to 18.08 cycles and includes zero. The claim is therefore an inconclusive point estimate, not a confirmed improvement. The hybrid CatBoost score is worse than its standard matched counterpart. Three-seed stage experiments show varying landmark effects and are not promoted over the canonical registered baseline. See `OJAS_CPDT_RUL_VALIDATION.md`.

## Survival, uncertainty, reliability

Internal Uno C-index, time-dependent Brier and integrated Brier computations match scikit-survival to numerical precision on saved fold outputs. Multi-view achieves strong ranking, but this does not establish point accuracy or probability calibration. DeepSurv remains risk-only because training-fold risks required for baseline hazard were not saved. Full scope and reproduction appear in `OJAS_SURVIVAL_EVALUATION.md`.

Cell-disjoint conformal calibration used 74/25/25 train/calibration/test cells and only nine calibration events per landmark. Nominal 90% intervals have 100% observed test coverage at most landmarks but average widths of roughly 365–947 cycles. The small sample and interval width preclude a calibrated live confidence claim. See `OJAS_UNCERTAINTY_CALIBRATION.md`.

Cell-disjoint OOD thresholds and SensorTrust are integrated as advisory checks. Synthetic perturbations detect large missingness but often miss subtle shifts; there are no real fault labels. API decision responses now include reason codes. Sensor evidence is limited to archived cycles 1–100, and later-cycle calls route to VERIFY when same-cycle sensor quality is unavailable. See `OJAS_OOD_SENSORTRUST_VALIDATION.md`.

## Research contribution assessment

The demonstrable contribution is an integrated, reproducible research workflow that keeps event/censor semantics, cell-wise splits, threshold-specific outputs, uncertainty limits, and decision evidence explicit. The model concepts (monotone latent trajectory, survival likelihood, curve features, protocol conditioning) are established research directions and are not claimed as novel in themselves. The present results do not establish that CPDT or multi-view improves cycle-level RUL over tabular baselines, nor that it transfers across batches. A publishable methodological claim needs stronger matched gains or a distinct validated objective, independent event-bearing domain evidence, and reliable calibration; those are not available from the current cohort.

## Verification and reproduction

This continuation reassembled comparisons from existing OOF artifacts; it did not rerun expensive model training. Verification performed:

```powershell
.\.venv\Scripts\python.exe scripts\build_ojas_final_benchmark.py
.\.venv\Scripts\python.exe -m compileall -q api scripts src tests
.\.venv\Scripts\python.exe -m pytest -q
npm run build
npm run test:e2e
```

Training and experiment-specific evaluation commands are indexed in `OJAS_FINAL_VALIDATION.md`, `OJAS_MODEL_BENCHMARK.md`, `CPDT_RUL_ABLATIONS.md`, `CPDT_SURVIVAL_EVALUATION.md` and `CPDT_CALIBRATION_AND_OOD.md`. Existing API and frontend remain on localhost ports 8000 and 5173 when their running sessions are active. See [OJAS_RESEARCH_LIMITATIONS.md](OJAS_RESEARCH_LIMITATIONS.md) for claims that remain unsupported.
