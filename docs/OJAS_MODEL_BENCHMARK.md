# OJAS MATR RUL benchmark register

## Cohort and estimand

This benchmark uses the canonical published-124 MATR cohort: 124 cells, 43 observed EOL events, 81 right-censored cells, and an 0.88 Ah EOL threshold. It uses the saved five-fold cell-grouped split manifest. Point-regression metrics are computed on the same observed-event cells at each landmark; censored cells are never assigned an exact point RUL. The 140-row raw extraction remains separate.

The new registry is `results/metrics/ojas_benchmark/v1/model_benchmark_registry.csv`; baseline row-level OOF predictions are in `baseline_oof_predictions.csv`, and fold metrics/configuration in adjacent CSVs. Existing artifacts were not overwritten. This baseline run uses seed 42 and a single fit per fold; fold spread is not a substitute for repeated-seed uncertainty.

## Matched cell-wise point RUL results

MAE in cycles (pooled OOF). R² is the pooled event-cell result. Tabular baselines were retrained with the shared cell manifest and documented feature builder; CPDT rows use saved OOF predictions under that same manifest.

| Landmark | Model | n events | MAE | RMSE | R² | Fold MAE mean ± SD |
|---:|---|---:|---:|---:|---:|---:|
| 50 | Extra Trees | 43 | 41.29 | 67.39 | 0.212 | 41.25 ± 16.43 |
| 50 | CPDT-RUL joint | 43 | 77.05 | 105.57 | -0.934 | 77.36 ± 24.29 |
| 100 | Random Forest | 43 | 38.89 | 69.48 | 0.162 | 38.97 ± 18.95 |
| 100 | Extra Trees | 43 | 39.19 | 64.21 | 0.284 | 39.25 ± 20.46 |
| 100 | CPDT-RUL joint | 43 | 59.18 | 85.93 | -0.282 | 59.50 ± 22.04 |
| 150 | CatBoost | 42 | 35.77 | 58.24 | -0.021 | 35.82 ± 11.90 |
| 150 | Extra Trees | 42 | 37.15 | 58.92 | -0.045 | 37.42 ± 15.02 |
| 150 | CPDT-RUL joint | 42 | 46.97 | 72.21 | -0.570 | 47.53 ± 27.50 |
| 200 | CatBoost | 42 | 33.95 | 57.23 | 0.014 | 33.89 ± 18.57 |
| 200 | CPDT-RUL joint | 42 | 47.67 | 100.00 | -2.011 | 48.12 ± 30.65 |
| 400 | CPDT-RUL joint | 40 | 14.11 | 26.19 | 0.668 | 14.11 ± 8.13 |
| 400 | Extra Trees | 40 | 14.97 | 33.19 | 0.468 | 14.97 ± 10.26 |

The full table contains Ridge, Random Forest, Extra Trees, CatBoost, XGBoost, CPDT, three multi-view seeds, and the power-law alternative. At 50–200 cycles, selected tree baselines beat CPDT on point RUL MAE. At 400 cycles, CPDT leads by 0.86 cycles in pooled MAE, while Extra Trees remains close. This is a small event cohort; the narrow 400-cycle point advantage is not evidence of broad generalisation. No claim is made that CPDT is best at every landmark.

The older summary reports used different evaluation estimands in a few places: stage features used fold-dependent estimator seeds, and multi-view reports averaged seed-level pooled metrics while the alternative-trajectory table also contained different aggregation. These are retained as historical evidence. A corrected three-seed stage replication is stored at `results/metrics/ojas_benchmark/v1/stage_replication/`.

## Hybrid point-head claim audit at 100 cycles

The earlier headline stated a 12.2% MAE reduction for the physics/protocol Ridge head (32.23 cycles) against standard CatBoost (36.73 cycles). The stored predictions covered the same 43 event cells but used a different fold assignment than the new benchmark manifest, so that percentage is not a matched-fold estimate and should not be used as the current headline.

Both hybrid heads were rerun with the exact five-fold manifest used by the new tabular benchmark. Results are in `results/metrics/ojas_benchmark/v1/claim_audit_v3/`:

| Model | n | MAE (cycles) | RMSE (cycles) | R² |
|---|---:|---:|---:|---:|
| Physics/protocol Ridge | 43 | 32.88 | 51.71 | 0.536 |
| Physics/protocol CatBoost | 43 | 42.45 | 73.60 | 0.060 |
| Random Forest | 43 | 38.89 | 69.48 | 0.162 |
| Extra Trees | 43 | 39.19 | 64.21 | 0.284 |
| CatBoost | 43 | 40.80 | 70.77 | 0.131 |
| XGBoost | 43 | 43.62 | 71.65 | 0.109 |

On this fixed 43-cell cohort, the Ridge hybrid MAE is 15.4% lower than the best tabular baseline, Random Forest. A paired cell bootstrap gives a 95% range of -2.07 to 18.45 cycles for the MAE reduction (relative range -7.45% to 36.36%), which crosses zero. Treat the measured advantage as promising but inconclusive. The hybrid CatBoost is worse than standard CatBoost on this manifest, confirming that the hybrid result is head-specific and not a blanket model-family improvement.

## Stage-feature replication

Extra Trees was rerun with identical fixed fold manifests and three estimator seeds (42, 123, 777). Per-cell OOF predictions and fold results are saved. Mean pooled MAE ± seed SD:

| Landmark | Existing tabular | Tabular + stage | Stage only |
|---:|---:|---:|---:|
| 50 | 41.07 ± 0.47 | 40.27 ± 0.75 | 42.44 ± 0.24 |
| 100 | 38.88 ± 0.30 | 40.23 ± 0.31 | 38.87 ± 0.29 |
| 150 | 36.65 ± 0.58 | 35.44 ± 0.16 | 33.33 ± 0.20 |
| 200 | 37.52 ± 0.34 | 32.40 ± 0.31 | 27.95 ± 0.12 |
| 400 | 14.92 ± 0.26 | 15.04 ± 0.18 | 16.86 ± 0.08 |

These seed spreads measure optimization randomness only, not cell-sampling uncertainty. The stage-only 200-cycle result is promising but requires nested model selection and independent-domain validation. It is not promoted as the default.

## Survival metric independent validation

`scikit-survival==0.28.0` independently cross-checked the local IPCW implementations using fold-training censoring distributions and the same held-out cells. The mean/max absolute differences were: Uno C-index 1.57e-17 / 2.22e-16 (225 comparisons), Brier score 1.03e-17 / 2.22e-16 (1,350 comparisons), and integrated Brier score 9.41e-18 / 2.22e-16 (225 comparisons). Dynamic Brier horizons were restricted to each test fold’s follow-up support. Full rows are in `results/metrics/ojas_benchmark/v1/sksurv_crosscheck_v2/`.

DeepSurv remains ranking-only because saved fold-specific risk scores/checkpoints needed to estimate an unbiased baseline hazard were not present. Its scalar output is not shown as cycle RUL or a calibrated event probability.

## OOD stress test

The versioned cell-disjoint screen is in `results/metrics/ojas_benchmark/v1/ood_stress_v2/`. Across five landmarks, the 95th-percentile score flagged a mean 4.2% of untouched test cells. Synthetic 20% missingness was always raised by an explicit input-quality rule; protocol-only shifts averaged 7.4% detection, while subtle 0.5-SD Gaussian noise and a single stuck feature were near the in-cohort flag rate. This detector is not a confirmed sensor-fault classifier. All stress labels are artificial. The API loads `ood_cell_disjoint_v2_1.joblib` when available and retains earlier artifacts as fallback.

## Reproduction

```powershell
.\.venv\Scripts\python.exe scripts\build_ojas_benchmark_registry.py
.\.venv\Scripts\python.exe scripts\validate_survival_metrics_sksurv.py
.\.venv\Scripts\python.exe scripts\evaluate_ojas_ood_stress.py
.\.venv\Scripts\python.exe scripts\revalidate_ojas_stage_ablation.py
```

Each versioned output directory refuses overwrites. Choose a new output version for subsequent runs.
