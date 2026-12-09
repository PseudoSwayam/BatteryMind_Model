# Landmark-only degradation-stage feature ablation

## Method

For each MATR cell and prediction landmark, features are computed only from valid discharge-capacity observations with cycle index at or before the landmark. A one-break piecewise linear model is fit over historical capacity; minimum segment length is ten cycles. The module records global, early and recent slopes, selected break position, relative piecewise-fit SSE gain, and a soft recent-acceleration descriptor. The break is a statistical summary, not an electrochemical phase label.

The study uses the existing five-fold cell GroupKFold manifest. Extra Trees is trained under the same feature-wise preprocessing and fold assignments in three configurations: existing tabular features, tabular plus stage features, and stage features alone. The RUL regressors use observed-event cells only, matching the existing point-RUL baseline convention; censored cells are not assigned exact RUL.

## Results

| Landmark | Existing tabular MAE | Tabular + stage MAE | Change | Stage-only MAE |
|---:|---:|---:|---:|---:|
| 50 | 41.71 | 41.00 | -0.72 | 43.17 |
| 100 | 38.87 | 40.63 | +1.76 | 39.31 |
| 150 | 37.13 | 35.26 | -1.88 | 33.14 |
| 200 | 37.50 | 32.68 | -4.82 | 27.99 |
| 400 | 14.92 | 14.64 | -0.28 | 16.97 |

These are one fixed estimator configuration and fold seed, so the improvements at 150/200 are exploratory rather than a reliable performance claim. Stage features were not selected using the held-out folds, but hyperparameters were not nested. Repeated seed runs and event-batch validation are not available. Stage features are therefore not promoted to the deployed model.

## Reproduction

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_cpdt_stage_features.py
```

Saved results are in `results/metrics/cpdt_rul/stage_features/stage_feature_ablation.csv`.
