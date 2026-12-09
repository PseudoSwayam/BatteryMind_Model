# OJAS CPDT-RUL Validation

## Method and cohort

The canonical cohort contains 124 MATR cells, 43 observed EOL events and 81 right-censored cells at 0.88 Ah. Inputs are truncated at 50, 100, 150, 200 or 400 cycles. Five-fold GroupKFold keeps every cell in one partition. Point metrics are event-only; censored cells contribute the model's right-censor survival term and are never assigned exact point RUL labels. Predictions are from saved fold-held-out outputs on manifest `d7d12c4a2cb60356`.

## Point results

| Landmark | Event cells | MAE cycles | RMSE cycles | R² | Mean bias (predicted - actual) | Predicted/actual RUL SD | Best tabular MAE |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 43 | 77.05 | 105.57 | -0.934 | -24.47 | 1.08 | 41.29 ExtraTrees |
| 100 | 43 | 59.18 | 85.93 | -0.282 | -41.87 | 1.13 | 38.89 RandomForest |
| 150 | 42 | 46.97 | 72.21 | -0.570 | -32.21 | 0.97 | 35.77 CatBoost |
| 200 | 42 | 47.67 | 100.00 | -2.011 | -0.21 | 1.74 | 33.95 CatBoost |
| 400 | 40 | 14.11 | 26.19 | 0.668 | -4.65 | 0.74 | 14.97 ExtraTrees |

The point model is not consistently accurate at early landmarks; negative R² means the held-out pooled predictions do worse than predicting the event-cell mean for those landmarks. At L200, R² is especially poor despite a small mean bias, consistent with large cell-level errors cancelling in aggregate. At L400 CPDT narrowly leads ExtraTrees, but a paired cell bootstrap on 40 events gives a MAE-reduction interval of -3.98 to 6.04 cycles, so superiority is not established.

Residual diagnostics are saved in `results/metrics/ojas_benchmark/final_v1/cpdt_point_diagnostics.csv`. These are descriptive diagnostics, not proof of a single failure mechanism. The 400-cycle candidate's predicted RUL spread is smaller than actual spread; earlier landmarks show substantial negative bias at 100 and 150 cycles.

## Trajectory checks and interpretation

The model uses a nonnegative degradation-rate parameterization for latent health, robust observed-capacity fit and an event/right-censor likelihood. Monotonicity applies to the learned latent trajectory, not noisy observations. Saved trajectory alternatives were checked on the same cell folds. Their latent curves are monotone by construction; this verifies implementation behavior only, not electrochemical correctness. Power-law Gaussian has better observed capacity forecast errors than the tested alternatives at longer observed horizons, yet none of the trajectory alternatives beats the selected tabular model on point RUL MAE.

The full multi-view objective's point MAE averages over three seeds: 64.80/50.46/45.71/56.40/33.45 cycles at 50/100/150/200/400. Removing auxiliary losses gives similar scores with direction-changing differences. The ablation does not support promoting the auxiliary objectives as a consistent gain. C-index and point RUL error answer different questions; stronger ranking does not imply accurate remaining-cycle estimates.

## Reproduction

No CPDT model was retrained for this validation report. Rebuild the matched benchmark and diagnostics:

```powershell
.\.venv\Scripts\python.exe scripts\build_ojas_final_benchmark.py
```

Original training, ablation and trajectory scripts are listed in `CPDT_RUL_ABLATIONS.md` and `CPDT_TRAJECTORY_ALTERNATIVES.md`. Do not run the append-only benchmark builder over an existing output directory; choose a new output version for another snapshot.
