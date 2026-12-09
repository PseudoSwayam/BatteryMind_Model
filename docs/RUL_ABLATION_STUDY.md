# CPDT-RUL ablation study

Full values are in `results/metrics/cpdt_rul/cpdt_rul_ablation_metrics.csv`. All ablations use the same five cell-level folds, seed 42, 75 training epochs, and canonical MATR-124 data. Event-only regression metrics score only observed EOL cells; C-index scores all eligible events and censored cells.

| Variant | MAE @ 100 | C-index @ 100 | MAE @ 400 | C-index @ 400 |
|---|---:|---:|---:|---:|
| Trajectory-only (survival weight 0) | 947.89 | 0.808 | 27.72 | 0.957 |
| Survival-only (trajectory weight 0) | 80.77 | 0.328 | 17.71 | 0.343 |
| Without curve features | 67.13 | 0.655 | 21.12 | 0.409 |
| Without protocol features | 70.09 | 0.549 | 15.24 | 0.499 |
| Without continuous stage proxy | 64.93 | 0.395 | 16.78 | 0.375 |
| Full joint model, 150-epoch OOF run | 59.18 | 0.865 | 14.11 | 0.950 |

The trajectory-only variant can fit partial capacity observations but has poor threshold-extrapolation accuracy, especially early in life. Survival-only lacks a useful curve reconstruction signal in this setup. Removing curve, protocol, or stage inputs generally worsens these held-out values, but this does **not** establish that those inputs are intrinsically beneficial: the ablation runs use 75 epochs while the comparison full model uses 150, only one seed is evaluated, and the small event subset makes scores unstable. At 400 cycles, trajectory-only has a slightly higher C-index than the joint fit while substantially worse point MAE, illustrating why ranking and point error must be separated.

This is an exploratory component check, not a complete factorial study. Not yet evaluated: monotonicity disabled, robust Huber versus Gaussian observation noise, censoring likelihood alternatives, loss-weight sweeps, learned curve encoders, auxiliary tasks, bootstrap intervals, repeated seeds, and cell-level confidence intervals. The file also does not report a calibrated interval; the MC-dropout range remains uncalibrated.
