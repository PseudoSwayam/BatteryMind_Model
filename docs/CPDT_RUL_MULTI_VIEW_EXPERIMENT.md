# Multi-view CPDT candidate: implementation and results

## Method

This exploratory model extends the baseline CPDT with three separated views:

- **Temporal history:** a compact GRU over ten available per-cycle capacity, voltage, current, temperature, duration, and resistance summaries. Each history is truncated at its prediction landmark.
- **Curve view:** a small 1D CNN per cycle over the available nine-point Q(V) vector (2.0–3.6 V at 0.2 V spacing). A validity mask accompanies values; this sparse interpolated curve is not high-resolution dQ/dV.
- **Operating view:** an MLP over five parsed fast-charge descriptors. Batch ID is not an input.

A learned gated fusion predicts positive square-root and linear degradation-rate coefficients plus an AFT spread. The latent trajectory remains monotone. Two auxiliary losses are trained within each training fold: masked Q(V) reconstruction and next-cycle capacity prediction. The objective used in this run was `trajectory + 0.15 × survival + 0.05 × masked + 0.05 × next-cycle`; no loss-weight tuning was done.

The split is five-fold GroupKFold by cell. Imputers/scalers are fit only on training-fold histories and operating features. The evaluation uses exact same fold assignments and eligible cells as the stored matched baseline comparison. All 124 cells (43 events, 81 censored) participate in trajectory and censor likelihood training; point MAE/RMSE/R² are event-only.

## Reproduction

```powershell
.\.venv\Scripts\python.exe scripts\train_cpdt_multiview.py --epochs 30 --seed 42
.\.venv\Scripts\python.exe scripts\train_cpdt_multiview.py --epochs 30 --seed 123
.\.venv\Scripts\python.exe scripts\train_cpdt_multiview.py --epochs 30 --seed 777
.\.venv\Scripts\python.exe scripts\summarize_cpdt_multiview.py
```

Runs used the NVIDIA GeForce RTX 5060 via `cuda:0`. OOF predictions, metrics, split manifests, logs, and fold checkpoints are stored under `results/metrics/cpdt_rul/multiview/seed_<seed>/` and `models/matr/cpdt_rul_multiview/seed_<seed>/`. Three seeds use the same GroupKFold cell partitions.

## Three-seed results

| Landmark | Events | Mean MAE ± SD | Mean RMSE ± SD | Mean R² ± SD | Mean C-index ± SD | Best matched baseline | Baseline MAE |
|---:|---:|---:|---:|---:|---:|---|---:|
| 50 | 43 | 64.80 ± 4.49 | 94.33 ± 3.62 | -0.546 ± 0.119 | 0.884 ± 0.011 | Extra Trees | 41.29 |
| 100 | 43 | 50.46 ± 2.79 | 77.56 ± 4.41 | -0.046 ± 0.121 | 0.886 ± 0.009 | Random Forest | 38.89 |
| 150 | 42 | 45.71 ± 6.44 | 70.77 ± 4.22 | -0.511 ± 0.177 | 0.901 ± 0.012 | CatBoost | 35.77 |
| 200 | 42 | 56.40 ± 5.95 | 74.25 ± 4.17 | -0.663 ± 0.186 | 0.910 ± 0.009 | CatBoost | 33.95 |
| 400 | 40 | 33.45 ± 4.31 | 45.05 ± 3.06 | 0.016 ± 0.132 | 0.948 ± 0.008 | Extra Trees | 14.97 |

### Interpretation

The multi-view candidate **does not improve point RUL accuracy** over the matched tabular baseline at any evaluated landmark. It has higher mean C-index at 50–200 cycles than the best matched point baseline in the saved comparison, but C-index measures risk ordering and cannot be substituted for cycle-error accuracy. At 400 cycles it is slightly below Extra Trees on C-index and substantially worse on MAE. Do not promote this candidate as the preferred RUL model.

This is a three-seed, fixed-architecture research experiment, not a tuned final comparison. A matched per-view and objective ablation matrix is now documented in [`CPDT_RUL_ABLATIONS.md`](CPDT_RUL_ABLATIONS.md). The 43 observed events all occur in June 2017, so these results do not establish out-of-batch event generalisation. The multi-view checkpoint is experimental and is not registered as a supported live model.

## Limitations

- The curve encoder sees nine sparse Q(V) values, not raw electrochemical traces.
- Temporal input uses engineered cycle summaries, not the raw intra-cycle CNN-LSTM archive.
- The 30-epoch setting and loss weights were not tuned within nested cell-grouped validation.
- The per-view matrix is a single-seed screening experiment; it does not robustly establish the separate value of each encoder.
- A three-seed objective comparison found only small and inconsistent differences between the full objective and trajectory-plus-survival without auxiliary losses. This does not support promoting the auxiliary losses as a reliable improvement.
- The quantile/dropout spread is not calibrated; no uncertainty claim is made from this model.
