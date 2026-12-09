# OJAS Canonical MATR Model Benchmark

## Scope

This versioned comparison is calculated from already-saved out-of-fold (OOF) predictions. It does not retrain or overwrite models. The cohort is the canonical MATR published-124 set: 124 cells, 43 observed EOL events, 81 right-censored cells, and the published analysis EOL threshold of 0.88 Ah. Cycle-1 zero-capacity placeholders are excluded from valid target construction. The raw 140-row extraction is separate. All 43 events are from batch 2017-06-30; ordinary cell-wise CV therefore does not test event generalisation to another batch.

Point RUL metrics use event cells only. Censored cells remain in OOF cohort accounting and survival analyses, but have no fabricated exact RUL. Every model uses the same five-fold GroupKFold cell manifest (`d7d12c4a2cb60356`); the script checks the cell labels, events, and folds agree. See `results/metrics/ojas_benchmark/final_v1/benchmark_manifest.json`.

## Tabular point-RUL results

Pooled OOF metrics, cycles. Fold spread is descriptive variation among five folds, not a confidence interval.

| Landmark | Best tabular model | Events | MAE | RMSE | R² | Fold MAE mean ± SD |
|---:|---|---:|---:|---:|---:|---:|
| 50 | Extra Trees | 43 | 41.29 | 67.39 | 0.212 | 41.25 ± 16.43 |
| 100 | Random Forest | 43 | 38.89 | 69.48 | 0.162 | 38.97 ± 18.95 |
| 150 | CatBoost | 42 | 35.77 | 58.24 | -0.021 | 35.82 ± 11.90 |
| 200 | CatBoost | 42 | 33.95 | 57.23 | 0.014 | 33.89 ± 18.57 |
| 400 | Extra Trees | 40 | 14.97 | 33.19 | 0.468 | 14.97 ± 10.26 |

At L150–200, R² is near or below zero despite lower MAE. These errors are large relative to the variance in remaining life, so they are not high-accuracy results. Full scores for Ridge, Random Forest, Extra Trees, CatBoost, and XGBoost are in `canonical_model_comparison.csv`.

## CPDT-RUL, multi-view, and hybrid comparison

| Landmark | Best tabular MAE | CPDT-RUL MAE (R²) | Multi-view 3-seed MAE mean | CPDT vs tabular paired 95% MAE-reduction interval |
|---:|---:|---:|---:|---:|
| 50 | 41.29 | 77.05 (-0.934) | 64.80 | [-54.73, -17.16] cycles |
| 100 | 38.89 | 59.18 (-0.282) | 50.46 | [-45.40, 3.31] cycles |
| 150 | 35.77 | 46.97 (-0.570) | 45.71 | [-25.59, 3.30] cycles |
| 200 | 33.95 | 47.67 (-2.011) | 56.40 | [-44.54, 8.04] cycles |
| 400 | 14.97 | 14.11 (0.668) | 33.45 | [-3.98, 6.04] cycles |

“Reduction” means baseline absolute error minus candidate absolute error; negative favors the baseline. CPDT only edges the tabular winner by 0.86 cycles at L400 and the paired cell bootstrap interval crosses zero. CPDT’s earlier-landmark point errors are materially worse. Multi-view has stronger survival ranking than point accuracy; it does not improve point MAE over the best tabular baseline.

At L100, matched physics/protocol Ridge has MAE 32.88, RMSE 51.71, and R² 0.536, compared with the matched Random Forest winner at MAE 38.89. The paired 10,000-resample cell bootstrap reduction is 6.01 cycles (95% interval -2.05 to 18.08; relative interval -5.26% to 46.50%). This is promising but inconclusive, and not a verified 12.2% improvement. The matched physics/protocol CatBoost head has MAE 42.45 and is worse than the tabular CatBoost and best baseline. Results are in `paired_cell_bootstrap.csv` and `canonical_oof_predictions.csv`.

## Three-seed stage experiment and trajectory alternatives

The stage-feature replication is a separate ExtraTrees experiment/configuration with seeds 42, 123 and 777. The `base_plus_stage` mean MAEs were 40.27, 40.23, 35.44, 32.40 and 15.04 at landmarks 50/100/150/200/400. Improvements vary by landmark and are not consistently retained at 400; stage-only estimates at L200 are promising but exploratory. This is not substituted for the registered single-seed tabular baselines.

Six one-seed continuous-trajectory/observation-likelihood alternatives were screened. None beats the best tabular point MAE at any landmark. Power-law Gaussian improves some long-horizon observed-capacity trajectory errors, but this did not translate into better RUL. Details and limitations are in `CPDT_TRAJECTORY_ALTERNATIVES.md`.

## Reproduction and source files

```powershell
.\.venv\Scripts\python.exe scripts\build_ojas_final_benchmark.py
# If final_v1 already exists, choose a new versioned directory:
.\.venv\Scripts\python.exe scripts\build_ojas_final_benchmark.py --output-dir results/metrics/ojas_benchmark/final_v2
```

The script reads existing OOF files, verifies cell/fold/target agreement, and writes an append-only `final_v1` directory. It refuses to overwrite an existing version. Main outputs: `canonical_oof_predictions.csv`, `canonical_model_comparison.csv`, `paired_cell_bootstrap.csv`, `cpdt_point_diagnostics.csv`, and `benchmark_manifest.json`.

Other experiment reproduction commands and provenance are kept in `OJAS_FINAL_VALIDATION.md`, `CPDT_RUL_ABLATIONS.md`, `CPDT_SURVIVAL_EVALUATION.md`, and `CPDT_CALIBRATION_AND_OOD.md`.
