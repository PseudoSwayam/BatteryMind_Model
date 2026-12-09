# RUL upgrade limitations and incomplete work

## Data and validation limits

- The canonical MATR cohort has only 43 observed EOL events. All 43 are in one batch; the May 2017 and April 2018 groups are censored. Cell-wise CV cannot establish out-of-batch event generalization.
- The final all-cell model exists for demonstration/inference. It is not a held-out performance result. Evaluation must use the stored OOF predictions.
- Event-only MAE/RMSE/R² exclude censored cells because their exact RUL is unknown. Censored samples are included in the trajectory loss and right-tail likelihood, and in C-index.
- NASA has four cells and only three complete EOL events; CPDT-RUL is not trained or claimed validated on NASA.

## Model limits

- The current architecture is a small MLP over landmark-truncated, hand-engineered summaries. It does not yet contain the requested GRU/TCN raw-history encoder or a learned multi-view curve/operating-condition fusion module.
- Curve derivatives are estimated from nine Q(V) points at 0.2 V spacing, not from raw high-resolution dQ/dV. Derivative features are exploratory. No chemistry mechanism is inferred from those peaks.
- The trajectory form is a two-term square-root-plus-linear curve. It enforces monotone latent mean capacity, but may underfit plateaus, regime changes, and accelerated end-of-life fade.
- The Gaussian AFT event-time approximation is a modeling assumption. Its right-censor term is implemented and unit-tested, but objective-weight and likelihood ablations remain required.
- MC dropout spread is not calibrated. A feature-range exceedance indicator is an OOD screen, not a validated OOD probability.

## Incomplete priorities

1. A compact GRU/Q(V)-CNN/operating multi-view model and masked-reconstruction/next-cycle objectives have been trained for three seeds with cell-wise folds. It performed worse than matched tree baselines on event-only point MAE at every landmark; it is not promoted to inference. The full per-view/objective ablation matrix and nested hyperparameter tuning remain unfinished.
2. Priority 3 now exposes the existing log-normal AFT event-time distribution as model-implied RUL quantiles and a horizon-crossing estimate. These outputs are not empirically calibrated; DeepSurv baseline-hazard conversion, time-dependent C-index, and integrated Brier score remain unfinished. DeepSurv remains relative risk.
3. Priority 4 does not recalibrate conformal uncertainty; existing nominal 90% intervals previously achieved 77.8% coverage with broad widths. Landmark cell-disjoint calibration, uncertainty decomposition, and robust OOD calibration remain unfinished.
4. Priority 5 includes protocol descriptors and a continuous short-versus-long-term slope stage proxy. It does not yet implement change-point detection, a learned soft stage model, or protocol-aware regularization ablations. The initial protocol/stage input ablations are single-seed and not conclusive.
5. SensorTrust's raw intra-cycle archive covers only the first 100 cycles. The API now reports sensor evidence as unavailable after cycle 100 and routes the result to VERIFY rather than reusing an earlier window. Later-landmark quality assessment still lacks matching raw sensor records.
6. Calibration isolation tests, full API schema coverage, frontend component tests, and a full legacy suite remain unfinished. The current suite includes CPDT unit tests and saved-artifact FastAPI integration tests.
7. The multi-view candidate has saved OOF metrics and fold checkpoints for three seeds, but its calibration, per-view ablations, and repeated hyperparameter-selection procedure are incomplete. It is deliberately not exposed as a supported live model.

The application remains a research POC. It is not field-validated and is not a production BMS.
