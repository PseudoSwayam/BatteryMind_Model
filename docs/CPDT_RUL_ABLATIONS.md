# CPDT multi-view ablations and weight search

## Scope and protocol

This report records the completed component ablations for the experimental multi-view CPDT candidate. These experiments use the canonical MATR cohort (124 cells: 43 observed EOL events and 81 right-censored cells), the existing five-fold `GroupKFold` cell partitions, and the same eligible cells as the matched point-model comparison. Each outer test cell is excluded from preprocessing and fitting. Point MAE/RMSE/R² are computed on observed-event cells; Harrell's C-index also uses censoring information.

The ablation matrix is a **screening experiment**: 30 epochs, one seed (42), and the same split manifests. It is not a nested model-selection estimate and should not be treated as a final generalisation result. The curve CNN consumes the available sparse nine-point Q(V) representation, not high-resolution raw electrochemical curves. `views_all_v2` includes a correction that excludes cycles without observed Q(V) from curve pooling; older checkpoints and reports are preserved.

## Per-view screening results

Numbers below are pooled out-of-fold metrics. The best matched tree baseline MAE is shown for context; it is a reference, not a deep-model tuning target.

| View configuration | MAE cycles, L50 / L100 / L150 / L200 / L400 | C-index, L50 / L100 / L150 / L200 / L400 |
|---|---|---|
| None (intercept-only views) | 257.46 / 206.15 / 171.16 / 133.72 / 35.40 | .592 / .592 / .603 / .627 / .879 |
| Temporal | 83.08 / 58.58 / 47.04 / 52.98 / 50.15 | .652 / .682 / .697 / .755 / .912 |
| Curve | 246.75 / 192.76 / 158.97 / 118.66 / 34.40 | .604 / .594 / .594 / .623 / .846 |
| Operating | 187.12 / 135.59 / 106.71 / 73.61 / 38.04 | .564 / .571 / .600 / .633 / .904 |
| Temporal + curve | 67.32 / 51.06 / 53.15 / 56.44 / 41.03 | .719 / .757 / .794 / .851 / .935 |
| Temporal + operating | 67.73 / 52.82 / 48.10 / 58.66 / 34.75 | .767 / .788 / .816 / .855 / .943 |
| Curve + operating | 154.96 / 106.03 / 76.08 / 54.40 / 42.44 | .590 / .585 / .604 / .637 / .894 |
| All views, corrected curve mask | 68.74 / 53.53 / 44.82 / 54.77 / 28.60 | .888 / .885 / .901 / .908 / .944 |

The combined views scored better than most individual views in this one-seed screening. Temporal history appears valuable; the curve-only and operating-only configurations are weak for point RUL. These are associations within this experiment, not evidence that any feature view causally improves prognostics. Even the all-view result remains worse than the matched tree MAE at all five landmarks (41.29, 38.89, 35.77, 33.95, 14.97 cycles).

## Objective ablation

At seed 42, removing the survival term while retaining the trajectory loss caused implausibly large RUL point errors (roughly 2,400–3,900 cycles MAE, depending on landmark). Trajectory-only, masked-reconstruction-only, next-cycle-only, and both-auxiliary-only variants also failed to produce competitive scalar RUL. The trajectory-plus-survival variant without auxiliary losses produced MAE 68.92 / 53.25 / 44.51 / 54.26 / 29.13 and C-index .888 / .885 / .902 / .909 / .943. Full objective produced MAE 68.74 / 53.53 / 44.82 / 54.77 / 28.60 and C-index .888 / .885 / .901 / .908 / .944.

This suggests that the survival term stabilises the current parameterisation. The auxiliary losses' incremental value was checked across three seeds:

| Landmark | Full objective MAE, mean ± SD | Trajectory + survival MAE, mean ± SD | Full-objective C-index, mean ± SD | Trajectory + survival C-index, mean ± SD |
|---:|---:|---:|---:|---:|
| 50 | 64.80 ± 4.49 | 65.11 ± 4.77 | .884 ± .011 | .883 ± .006 |
| 100 | 50.46 ± 2.79 | 49.80 ± 3.01 | .886 ± .009 | .887 ± .006 |
| 150 | 45.71 ± 6.44 | 44.93 ± 6.46 | .901 ± .012 | .903 ± .010 |
| 200 | 56.40 ± 5.95 | 55.77 ± 5.61 | .910 ± .009 | .911 ± .006 |
| 400 | 33.45 ± 4.31 | 33.78 ± 4.12 | .948 ± .008 | .948 ± .008 |

The difference is small and changes direction by landmark. This comparison does not support a meaningful or consistent gain from the auxiliary losses. Both objectives remain worse in point MAE than the matched tree baseline at every landmark.

## Nested loss-weight search

Loss weights were selected inside each outer fold using a `GroupShuffleSplit` of that fold's training cells. The inner fits used 10 epochs; selected weights were then refit on outer training cells for 30 epochs. The grid varied survival weight (.05, .15, .30) and auxiliary weights (.025 or .05), while the trajectory coefficient remained 1. Folds 1–3 selected `.05` survival / `.025` masked / `.025` next-cycle; folds 4–5 selected `.15` / `.05` / `.05`.

Nested outer OOF MAE was 71.98 / 54.47 / 46.58 / 54.27 / 29.01 cycles at L50/L100/L150/L200/L400. The same-fold tree baselines remain better in point MAE. The small inner validation groups and three-candidate grid make this search exploratory, and its negative result is retained rather than used to claim improvement.

## Prediction and input diagnostics

Three-seed OOF predictions were averaged by event cell and landmark for diagnosis (not as an additional independent evaluation set). The mean absolute error of those seed-averaged predictions was 62.22, 45.65, 41.78, 54.79, and 32.97 cycles at landmarks 50/100/150/200/400. The seed-averaged predicted-versus-actual slopes were 0.138, 0.410, 0.326, 0.437, and 0.514, all below one. This is consistent with strong prediction-range compression toward the center of the event-life distribution, especially at 50 cycles, and helps explain why ranking can be better than absolute cycle estimation. Bias changes sign across landmarks: the candidate underpredicts mean RUL at 50 and 100, then overpredicts at 150–400. The per-cell residual file preserves cell-level values.

At 30 epochs, the full model has 13,181 trainable parameters and each five-fold seed run took about 90 seconds. The masked-view ablations retain the same instantiated architecture and parameter count; a disabled branch is masked from fusion, so reported parameter count is the full model count rather than active-branch count. OOF histories contain 49, 99, 149, 199, and 399 valid cycle records at landmarks 50/100/150/200/400 because cycle 1 is excluded. The average finite Q(V) value fraction is about 98.3–98.5%; every included history has at least one finite Q(V) point per cycle. Parsed protocol endpoint descriptors are missing in about 0.8% of cell-landmark inputs.

Across the 15 seed-fold runs, mean training survival NLL fell from about 5,588 to 26.2, while masked reconstruction loss decreased from 0.282 to 0.207. These are training diagnostics only; there is no held-out auxiliary-loss selection in this report. The survival term has a much larger raw scale than the trajectory or auxiliary terms, so the explicit weights materially shape optimization and should not be interpreted as tuned or universal.

Generated diagnostics: `results/metrics/cpdt_rul/experiments/prediction_diagnostics.csv`, `per_cell_prediction_diagnostics.csv`, `input_coverage_by_cell.csv`, `input_coverage_summary.csv`, `training_loss_diagnostics.csv`, and `training_loss_fold_summary.csv`.

## Reproducible artifacts

- Per-view and single-seed objective results: `results/metrics/cpdt_rul/experiments/ablation_summary.csv` and `per_fold_metrics.csv`.
- Per-experiment OOF predictions, fold metrics, configs, logs, and manifests: `results/metrics/cpdt_rul/experiments/<experiment>/seed_<seed>/`.
- Fold checkpoints: `models/matr/cpdt_rul_multiview/experiments/<experiment>/seed_<seed>/`.
- Nested weight search: `results/metrics/cpdt_rul/experiments/nested_weight_tuning/seed_42/`.
- Matching original baseline runs and model checkpoints are preserved under their original paths.

Re-run commands (PowerShell):

```powershell
.\.venv\Scripts\python.exe scripts\run_cpdt_multiview_ablations.py
.\.venv\Scripts\python.exe scripts\summarize_cpdt_multiview_ablations.py
.\.venv\Scripts\python.exe scripts\tune_cpdt_multiview_weights.py
.\.venv\Scripts\python.exe scripts\diagnose_cpdt_multiview.py
```

The full screening suite was run using the NVIDIA GeForce RTX 5060 (`cuda:0`). The experiment is research-only and is not registered as a supported production inference model.

## Interpretation and limitations

- The candidate does not beat the existing point-RUL tree models in matched-fold MAE at the evaluated landmarks.
- Better C-index indicates improved ordering, not accurate cycle counts or calibrated failure probabilities.
- All 43 MATR event cells are from the June 2017 batch; cell-wise cross-validation therefore does not demonstrate cross-batch event generalisation.
- Landmark event counts are 43, 43, 42, 42, and 40; this limits statistical power, particularly for per-fold conclusions.
- The observed per-fold spread is variability over five groups, not a confidence interval.
- No calibrated uncertainty result is established by this ablation. The earlier conformal coverage result remains separate and under-covered its nominal 90% target.
- A learned monotone latent curve is not itself evidence that the predicted degradation mechanism is physically correct.
- Do not promote the candidate on the basis of architecture complexity or a C-index alone.
