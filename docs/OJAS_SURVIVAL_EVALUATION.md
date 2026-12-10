# OJAS Survival Evaluation

## Cohort and metrics

Canonical MATR published124: 124 cells, 43 observed events, 81 right-censored, 0.88 Ah EOL threshold. Event time is the cycle where the dataset-defined EOL is observed; censor time is the last observed follow-up. Models and censoring distributions are evaluated within five cell-grouped folds. Survival scores include censoring information and must not be conflated with point RUL MAE.

The internal implementations of Uno IPCW C-index, time-dependent Brier score and integrated Brier score were independently checked against scikit-survival 0.28.0 on identical saved fold predictions and training-fold censoring distributions. Mean/max absolute differences were: Uno C 1.57e-17/2.22e-16 across 225 comparisons; Brier 1.03e-17/2.22e-16 across 1,350 comparisons; integrated Brier 9.41e-18/2.22e-16 across 225 comparisons. These establish numerical agreement of the metric implementations, not model calibration.

## Results and model semantics

The three-seed multi-view trajectory model has landmark Uno C-index 0.878, 0.886, 0.902, 0.911 and 0.947 at 50/100/150/200/400 cycles; mean IBS is 0.040, 0.031, 0.037, 0.054 and 0.035. A one-seed power-law Gaussian screen has Uno C 0.869/0.890/0.896/0.882/0.975 and IBS 0.047/0.032/0.045/0.058/0.019. These are descriptive fold averages with only about 8–9 events per test fold. Multi-view point MAE remains worse than the tabular winner at all five landmarks.

DeepSurv's saved result is a relative-risk ranking, with five-fold mean Uno C 0.749 ± 0.041. Fold-specific training-cell risk outputs/checkpoints needed to estimate baseline hazard were not saved. Thus no absolute survival curve or remaining-cycle output is derived from DeepSurv. AFT outputs have model-implied event-time distributions, but their probabilities have not been calibrated; API labels disclose this.

## Limits and reproduction

Every observed MATR EOL event is from June 2017. Cell-grouped CV is not a held-out batch event test. Censoring independence is assumed conditional on model inputs and is not established by this dataset. Fold spread is not a population confidence interval.

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_survival_metrics -v
.\.venv\Scripts\python.exe scripts\recover_multiview_aft_oof.py
.\.venv\Scripts\python.exe scripts\evaluate_cpdt_survival_metrics.py
.\.venv\Scripts\python.exe scripts\evaluate_deepsurv_ipcw.py
.\.venv\Scripts\python.exe scripts\validate_survival_metrics_sksurv.py
```

Detailed outputs are in `results/metrics/ojas_benchmark/v1/sksurv_crosscheck_v2/`, `results/metrics/cpdt_rul/trajectory_alternatives/`, and `results/metrics/self_supervised_deepsurv/`.
