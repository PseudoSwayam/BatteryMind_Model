# Censor-aware survival evaluation

## Scope and experimental data

This evaluation adds censor-aware ranking and absolute-survival scores for models with saved held-out event-time distributions. The MATR cohort is the canonical 124 cells (43 observed EOL, 81 right-censored), with 0.88 Ah EOL threshold. Landmark-specific outcomes are remaining cycles from the landmark to event/censor time. All predictions are cell-wise OOF. For every fold and landmark, the censoring distribution is fit only on the other training cells at that landmark.

The multi-view CPDT's fold models and fold-local normalizers were used to recover predicted AFT location and scale. Recomputed OOF point predictions match the saved OOF RUL values to maximum absolute error `1.14e-13` for each of seeds 42, 123 and 777. Alternative trajectory candidates retain their fold OOF locations and scales from training. DeepSurv's saved outputs contain OOF relative-risk scores only; its fold-training risk predictions and fold checkpoints were not saved, so no valid training-fold baseline hazard was available. DeepSurv therefore remains a ranking-only model in this report.

The original tabular CPDT has only an all-cell final checkpoint and OOF point RUL values; its fold AFT scales are not saved. Its absolute survival metrics are left `N/A` rather than reconstructed from the all-cell fit.

## Metrics and implementation

The project uses a small internal NumPy implementation, validated against hand-calculated fixtures in `tests/test_survival_metrics.py`:

- **Harrell C-index:** event/censor-aware concordance of risk ranking; it does not assess calibrated probability or cycle error.
- **Uno IPCW C-index:** concordance weighted by inverse square of the training-fold censoring survival immediately before event time, `G(T-)^-2`. Unsupported event-time weights are excluded when `G < 0.05`.
- **Time-dependent Brier score:** for each horizon, squared survival-probability error weighted by training-fold `1/G(T-)` for observed events by the horizon and `1/G(t)` for known alive observations after it. Censored observations before the horizon are omitted. The standard divisor is full test-cohort size.
- **Integrated Brier Score:** trapezoid integral of the supported time-dependent Brier scores, normalized by the supported horizon range.
- **Cumulative/dynamic AUC:** cases are observed events by the horizon; controls have follow-up beyond it. IPCW uses the training-fold censoring curve. It is `N/A` if a fold has no cases or controls.
- **Survival calibration diagnostic:** compares the mean predicted survival with the Hájek IPCW observed-survival estimate. This is descriptive, with small test folds; it is not a calibration fit.

Survival functions for Gaussian AFT heads use `S(t|x) = 1 - Φ((t - μ(x))/σ(x))`, where μ is predicted remaining life in cycles and σ is the model's AFT scale. These probabilities are evaluated as produced; they are not post-hoc calibrated. Fixed horizons were 25, 50, 100, 150, 200, 300, and 400 remaining cycles. All seven were supported by the training censor KM in the reported fits, but that does not guarantee support under other cohorts.

## Results

Fold averages are shown below. Multi-view rows pool 15 fold-seed runs (five identical folds × three random initializations); their SD is run/fold variability, not a confidence interval. Power-law Gaussian results are a one-seed screen over five folds.

| Model / landmark | Test cells per fold (mean) | Events per fold (mean) | Uno C (mean ± SD) | IBS (mean ± SD) | Mean supported Brier | Mean supported time-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Multi-view / 50 | 24.8 | 8.6 | 0.878 ± 0.056 | 0.040 ± 0.024 | 0.0366 | 0.896 |
| Multi-view / 100 | 24.8 | 8.6 | 0.886 ± 0.055 | 0.031 ± 0.022 | 0.0273 | 0.936 |
| Multi-view / 150 | 24.6 | 8.4 | 0.902 ± 0.037 | 0.037 ± 0.022 | 0.0269 | 0.934 |
| Multi-view / 200 | 24.6 | 8.4 | 0.911 ± 0.038 | 0.054 ± 0.031 | 0.0342 | 0.970 |
| Multi-view / 400 | 24.2 | 8.0 | 0.947 ± 0.022 | 0.035 ± 0.014 | 0.0347 | 0.984 |
| Power-law Gaussian / 50 | 24.8 | 8.6 | 0.869 ± 0.037 | 0.047 ± 0.019 | 0.0427 | 0.806 |
| Power-law Gaussian / 100 | 24.8 | 8.6 | 0.890 ± 0.030 | 0.032 ± 0.008 | 0.0289 | 0.922 |
| Power-law Gaussian / 150 | 24.6 | 8.4 | 0.896 ± 0.022 | 0.045 ± 0.013 | 0.0306 | 0.926 |
| Power-law Gaussian / 200 | 24.6 | 8.4 | 0.882 ± 0.044 | 0.058 ± 0.024 | 0.0367 | 0.948 |
| Power-law Gaussian / 400 | 24.2 | 8.0 | 0.975 ± 0.008 | 0.019 ± 0.011 | 0.0167 | 0.993 |

DeepSurv has only one global event-time prediction per cell rather than landmark-conditioned outputs. Using fold-specific training censor KM, its Uno C-index by test fold was 0.704, 0.710, 0.800, 0.762 and 0.769 (test events 9, 9, 9, 8, 8); fold mean 0.749 ± 0.041. It remains a relative-risk output. Absolute survival conversion was not attempted because the saved risk values for the training cells under each fold model do not exist; using the final all-cell model or test outcomes to build the baseline hazard would leak information.

At the 400-cycle landmark and 400-cycle horizon, mean predicted survival differed from IPCW observed survival by approximately -0.073 for the multi-view model and -0.096 for power-law Gaussian. The fold-level gaps and all horizons are in `survival_metrics_by_fold_horizon.csv`. This demonstrates that AFT probabilities need calibration/coverage work; favorable C-index or Brier values alone do not establish calibrated probabilities.

## Interpretation and limitations

- Uno C closely tracks Harrell C on these folds, but its IPCW estimate explicitly uses training-fold censoring information.
- Multi-view survival ranking and average Brier are generally better than the one-seed power-law Gaussian screen, although point RUL MAE remains worse than the best matched tree model. Survival quality and point RUL accuracy are separate objectives.
- Mean AUC averages only finite fold-horizon values. Early horizons with no test events are `N/A`; they are not filled with zero.
- The test folds contain only about eight or nine events per landmark on average. Fold SD is descriptive, not inferential.
- Every observed EOL event is from June 2017. This does not validate cross-batch EOL survival.
- These estimates assume independent censoring conditional on available modelling information. They do not establish that assumption empirically.
- DeepSurv remains risk-only; the training-fold baseline-hazard inputs required for an absolute survival curve were not saved. The existing all-cell DeepSurv checkpoint is not used to claim absolute survival.
- No survival probability is described as calibrated. No new calibration set has been applied.

## Reproduction

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_survival_metrics -v
.\.venv\Scripts\python.exe scripts\recover_multiview_aft_oof.py
.\.venv\Scripts\python.exe scripts\evaluate_cpdt_survival_metrics.py
.\.venv\Scripts\python.exe scripts\evaluate_deepsurv_ipcw.py
```

Artifacts are saved in `results/metrics/cpdt_rul/trajectory_alternatives/` and `results/metrics/self_supervised_deepsurv/`. The estimator details are in `survival_metrics_by_fold_horizon.csv`; fold aggregates are in `survival_metrics_by_fold.csv` and `survival_metrics_summary.csv`.
