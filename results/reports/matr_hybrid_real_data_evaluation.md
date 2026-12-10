# MATR CNN-LSTM + DeepSurv: real-data evaluation

## Evaluation

- Dataset: MATR Severson canonical cohort; targets verified cell-by-cell against
  `dataset\processed\ssl_deepsurv\matr_survival_targets.csv`.
- Predictions: saved five-fold cell-wise out-of-fold risk scores from
  `results\metrics\self_supervised_deepsurv\oof_survival_predictions.csv`.
- Cells: **124** (43 observed EOL events,
  81 right-censored).
- EOL label: first measured discharge capacity below 0.88 Ah; censored cells
  use their maximum observed cycle.
- Primary survival metric: Harrell C-index **0.7350** over
  **4,362** comparable cell pairs.
- Cell-bootstrap 95% interval for OOF C-index:
  **[0.6626, 0.8042]** (5,000 resamples). This reflects sampling
  uncertainty conditional on saved predictions, not model-refitting variability.
- R²: **not applicable**. DeepSurv outputs relative log-hazard scores, not
  predicted cycles-to-EOL, and 81 outcomes are censored. Applying R² to risk
  scores would be misleading. MAE/RMSE/MAPE for cycle-life predictions are
  likewise unavailable from this model output.

## Interpretation and limits

This is an evaluation on real MATR labels with held-out-cell predictions, not a
training-set fit. C-index measures ranking, not the accuracy of a cycle-life
point estimate or a calibrated survival probability. The 43 observed EOL
events all come from the June 2017 batch; the May and April batches are
censored. Therefore this cell-wise cross-validation does not establish
generalization to a held-out batch or charging domain.

The bootstrap interval resamples cells from pooled OOF predictions and does not
account for model-refitting uncertainty. Per-fold C-index and comparable-pair
counts are in `results\metrics\matr_hybrid_real_data_evaluation.csv`.
