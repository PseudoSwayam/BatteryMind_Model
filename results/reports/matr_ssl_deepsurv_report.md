# Self-Supervised CNN-LSTM + DeepSurv (MATR)

## Run summary

- Device: `cuda:0` / `NVIDIA GeForce RTX 5060`.
- Input shape: `[124, 100, 256, 4]` = batteries × cycles × time steps
  × features.
- Features: voltage, current, temperature, and discharge incremental capacity
  (`discharge_dQdV`).
- Population: 124 canonical cells; 43 observed EOL
  events and 81 right-censored cells.
- EOL target: first measured discharge capacity below 0.88 Ah after the cycle-1
  placeholder; event time is that cycle. Censored time is the maximum observed
  cycle.
- OOF cell-grouped 5-fold C-index: **0.7350**.
- Synthetic +15 °C spike detector: precision
  0.2039, recall 0.0169,
  F1 0.0313; confusion matrix
  `[[4878, 82], [1219, 21]]`.
- Autoencoder calibrated the anomaly threshold at the
  99% training Mahalanobis quantile; final model
  threshold 46.704718.
- Final full-cohort model: `C:\Users\SWAYAM\Downloads\BatteryMind Model\models\matr\self_supervised_deepsurv\matr_cnn_lstm_deepsurv_rtx5060.pt`.

## Method and safeguards

The parser uses the author-defined selection and continuation mapping to
reconstruct the 124-cell population. Raw voltage, current, temperature, and
incremental-capacity curves are linearly interpolated over normalized
within-cycle sample position to 256 steps. The raw tensor and observation mask
are saved under `dataset/processed/ssl_deepsurv/`; missing source measurements
remain missing there. Fold-specific scaling is learned from training-cell early
cycles. Mean-imputed normalized zeros are excluded from reconstruction loss by
the observed-value mask.

Each CV fold pretrains its own CNN-LSTM autoencoder on only the training cells'
first 50 cycles, calibrates its Mahalanobis threshold on training reconstruction
errors, freezes the encoder, and trains a DeepSurv head using training-fold event
and censored records. Test cells do not enter feature scaling, autoencoder
fitting, or threshold calibration. A final refit uses all 124 cells only after
cross-validation.

The 15 °C fault injection is synthetic: one random temperature impulse per
selected held-out early cycle, affecting 20% of cycles. These scores do not
establish real sensor-fault performance. The first 50 cycles are a nominal
early-life window, not a verified fault-free interval. Cox risk scores are
relative rankings and are not calibrated survival probabilities or
cycle-specific RUL estimates.

All 43 complete-life cells are from the June 2017 batch; May and April cells
are censored. Therefore the survival experiment cannot validate transfer of
event prediction across MATR batches. C-index is also uncertain with only 43
observed events.

## Artifacts

- Fold survival metrics: `results/metrics/self_supervised_deepsurv/c_index_by_fold.csv`.
- Fold and pooled synthetic anomaly metrics:
  `results/metrics/self_supervised_deepsurv/anomaly_metrics.csv`.
- OOF cell risk scores:
  `results/metrics/self_supervised_deepsurv/oof_survival_predictions.csv`.
- Training curves/logs: `results/metrics/self_supervised_deepsurv/training_log.csv`.
- Prepared tensor, feature mask, cycle mask, target table, and source validation:
  `dataset/processed/ssl_deepsurv/`.

## Reproduction

Install `requirements.txt`, place the three raw MATR batches in
`dataset/raw/MATR_Severson_2019_LFP/`, then run:

```powershell
.\.venv\Scripts\python.exe scripts\train_matr_ssl_deepsurv.py
```
