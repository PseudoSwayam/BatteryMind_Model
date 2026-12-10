# CPDT trajectory and observation-model screen

## Aim and audit context

This controlled screen tests whether the baseline square-root-plus-linear degradation law is the main source of the multi-view model's prediction-range compression. It uses the canonical MATR-124 cohort, EOL threshold 0.88 Ah, and the saved five-fold cell-wise GroupKFold membership. The screen is a single-seed research experiment (seed 42, 30 epochs), not a final tuned estimate. Preprocessing, noise-scale fitting, and model weights are fit within each training fold. The held-out fold is used only for OOF prediction and forecast evaluation. No completed baseline or multi-view artifact was overwritten.

The reference multi-view ablations were audited first: seeds 42, 123 and 777 each have 615 OOF rows, 124 cells, five split-manifest folds and five fold checkpoints. All 15 saved fold checkpoints were successfully loaded. The Python test inventory had 15 tests in two files; `dashboard/package.json` has TypeScript/build scripts but no frontend test framework or component-test command. The earlier 15-test run and frontend build had passed. SensorTrust coverage is exact-cycle only for cycles 1–100; later landmarks return unavailable sensor evidence and route to `VERIFY`.

## Method

Two compact positive-rate trajectory families were compared:

1. **Square-root plus linear:** `loss(d) = a sqrt(d/100) + b(d/100)`, matching the existing latent trajectory form.
2. **Power law:** `loss(d) = a(d/100)^p`, with `a > 0` and learned `p` constrained to `[0.5, 2.0]`.

Both produce non-increasing latent capacity and allow observed capacities to fluctuate around the trajectory through an explicit observation likelihood. Three observation likelihoods were screened: fold-fitted homoscedastic Gaussian, Student-t with four degrees of freedom, and feature-conditioned heteroscedastic Gaussian. The objective combines observed future-capacity trajectory likelihood with the existing Gaussian AFT event/right-censor likelihood. Censored cells contribute their partial future trajectory and survival lower-bound term; they are not assigned exact EOL labels.

The power-law crossing is capped at 2,000 cycles after the landmark to avoid unsupported, far-horizon point estimates. This cap is a modelling guardrail, not an observed-life claim. Features are the existing landmark-level tabular feature set, truncated at that landmark. All compared folds were asserted equal to the saved CPDT baseline fold manifest.

## Event-only point RUL results

Each row lists MAE cycles for landmarks 50 / 100 / 150 / 200 / 400. R² and C-index are also reported for the alternative candidates. Tree values are the best saved same-fold tree per landmark; CPDT and multi-view are saved reference evaluations.

| Model | MAE by landmark | R² by landmark | C-index by landmark |
|---|---|---|---|
| Best matched tree | 41.29 / 38.89 / 35.77 / 33.95 / 14.97 | See matched baseline CSV | See matched baseline CSV |
| Existing tabular CPDT | 77.05 / 59.18 / 46.97 / 47.67 / 14.11 | -0.934 / -0.282 / -0.570 / -2.011 / 0.669 | 0.819 / 0.865 / 0.871 / 0.887 / 0.950 |
| Existing multi-view CPDT, 3-seed mean | 64.80 / 50.46 / 45.71 / 56.40 / 33.45 | -0.546 / -0.046 / -0.511 / -0.663 / 0.016 | 0.884 / 0.886 / 0.901 / 0.910 / 0.948 |
| Square-root + linear, Gaussian | 98.78 / 98.24 / 76.12 / 70.60 / 21.27 | -2.180 / -2.069 / -1.521 / -1.784 / 0.561 | 0.860 / 0.888 / 0.885 / 0.883 / 0.952 |
| Square-root + linear, Student-t | 83.88 / 87.39 / 64.78 / 64.73 / 20.31 | -2.447 / -1.737 / -1.062 / -1.523 / 0.522 | 0.369 / 0.347 / 0.453 / 0.379 / 0.487 |
| Square-root + linear, heteroscedastic Gaussian | 81.52 / 81.58 / 68.87 / 58.91 / 26.01 | -1.491 / -1.155 / -1.597 / -1.162 / 0.233 | 0.545 / 0.528 / 0.662 / 0.615 / 0.708 |
| Power law, Gaussian | 89.73 / 80.45 / 63.39 / 55.55 / 15.52 | -2.046 / -1.559 / -0.934 / -0.757 / 0.607 | 0.864 / 0.882 / 0.885 / 0.869 / 0.966 |
| Power law, Student-t | 69.61 / 60.58 / 57.06 / 49.60 / 15.15 | -1.149 / -0.392 / -0.841 / -0.525 / 0.578 | 0.782 / 0.823 / 0.846 / 0.823 / 0.936 |
| Power law, heteroscedastic Gaussian | 68.06 / 59.30 / 57.70 / 50.43 / 17.58 | -0.705 / -0.133 / -0.798 / -0.546 / 0.506 | 0.820 / 0.831 / 0.833 / 0.817 / 0.942 |

None of the six alternatives beats the best matched tree MAE at any landmark. At 400 cycles, power-law Student-t is the nearest alternative (15.15 vs 14.97 cycles); the existing tabular CPDT is 14.11 cycles. This small single-seed difference does not justify a repeated-seed compute run or model promotion. At earlier landmarks, point errors remain substantially larger and R² is mostly negative. The prediction-vs-actual slopes and bias are available in `trajectory_comparison.csv`; prediction-range compression remains visible, so changing the trajectory family alone did not resolve it.

## Observed-capacity trajectory evaluation

The saved artifact evaluator recomputed held-out predictions from fold checkpoints and scored only observed post-landmark capacity targets before each cell's event or censor endpoint. Across landmark/cell observations, power-law Gaussian had the lowest average errors of the tested alternatives:

| Future horizon after landmark | Observations | Capacity MAE |
|---:|---:|---:|
| 0–100 cycles | 3,825 | 0.0063 Ah |
| 100–300 cycles | 4,939 | 0.0268 Ah |
| 300–600 cycles | 3,921 | 0.0508 Ah |
| 600–1,000 cycles | 1,595 | 0.0708 Ah |
| 1,000–2,000 cycles | 470 | 0.0896 Ah |

These are observed-trajectory errors on available follow-up, not simulated full-life trajectories. The number of observations decreases with horizon; there are only ten rows beyond 2,000 cycles, so those horizons are not used for a performance claim. All six candidate trajectories had zero increases in the predicted latent capacity across their evaluated grids. This physical monotonicity check does not establish a correct degradation mechanism. RUL threshold-crossing error on observed-event cells equals the event-only RUL error in the preceding table.

## Interpretation

- The power law improves later observed-trajectory error in this screen but does not improve point RUL enough to displace tree models.
- Heteroscedastic noise and Student-t likelihoods did not consistently improve trajectory or RUL outcomes; some fits were substantially worse. A flexible noise head is therefore not retained as a default.
- C-index varies by family and likelihood. A higher ranking score cannot compensate for worse cycle MAE.
- No candidate was shortlisted for repeated seeds because none reached the matched tree baseline on point RUL and all remained single-seed exploratory fits.
- The experiment cannot demonstrate cross-batch event generalisation: all 43 EOL events belong to the June 2017 batch.
- The learned likelihood scales are not calibrated prediction intervals. Uncertainty calibration remains a separate open task.

## Reproduction and outputs

```powershell
.\.venv\Scripts\python.exe scripts\run_cpdt_trajectory_alternatives.py --epochs 30 --seed 42
.\.venv\Scripts\python.exe scripts\evaluate_cpdt_trajectory_artifacts.py
.\.venv\Scripts\python.exe scripts\summarize_cpdt_trajectory_alternatives.py
```

Training ran on the NVIDIA GeForce RTX 5060 (`cuda:0`). OOF predictions, fold metrics, training logs, split manifests, configs and trajectory forecasts are stored under `results/metrics/cpdt_rul/trajectory_alternatives/`; fold checkpoints are under `models/matr/cpdt_rul_trajectory_alternatives/`. Key summaries are `trajectory_comparison.csv` and each model's `trajectory_forecast_metrics.csv`.
