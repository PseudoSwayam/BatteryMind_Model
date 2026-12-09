# BatteryMind RUL upgrade status report

## Executive summary

The canonical MATR cohort and saved CPDT baseline were audited and reproduced. A compact multi-view candidate (GRU temporal view + nine-point Q(V) CNN + protocol view) was trained with three-seed five-fold cell-wise evaluation and a matched per-view/objective screening matrix. A nested cell-grouped loss-weight search also completed. None of these experiments improved point RUL MAE over matched tree baselines at any landmark, so the candidate was not added to live inference. SensorTrust now reports later-landmark raw sensor coverage as unavailable instead of reusing an earlier curve. The API integration tests, frontend production build, OOF audit, and 15 Python tests pass.

Continuation work has now screened trajectory/likelihood alternatives, added fold-specific IPCW survival metrics, evaluated a cell-disjoint conformal split, implemented a landmark-specific OOD reference and an initial historical change-point feature ablation, and exposed saved research tables through FastAPI and the Results panel. These components remain exploratory. The system is still not complete against the full request: DeepSurv remains ranking-only, OOD sensitivity is inconsistent, calibration is based on very few events, stage gains need replication, trajectory candidate RUL errors are inferior to trees, and the research dashboard has not yet received a complete browser-level end-to-end review.

Continuation update: two constrained trajectory families (square-root/linear and power law) and three observation likelihoods were screened on the matched five cell folds using seed 42. The power-law Gaussian candidate reduced the average held-out capacity-trajectory error, but no alternative beat the matched tree point-RUL model at any landmark. Cell-disjoint conformal intervals and landmark-specific OOD references are implemented, but are not reliable enough for calibrated user-facing claims. A change-point/stage feature screen was run on matched folds; results are mixed. See `CPDT_TRAJECTORY_ALTERNATIVES.md`, `CPDT_SURVIVAL_EVALUATION.md`, `CPDT_CALIBRATION_AND_OOD.md`, and `CPDT_STAGE_FEATURE_ABLATION.md`.

## Priority matrix

| Priority | Component | Status | Evidence / remaining work |
|---|---|---|---|
| 1 audit | Canonical data and baseline reproduction | Partial | `CPDT_RUL_AUDIT.md`; metrics reproduced from saved OOF. Original baseline training was not rerun in this continuation. |
| 2 | Temporal, curve and operating encoders | Partial | `src/cpdt_multiview.py`, trained 3 seeds; only compact GRU, sparse Q(V) CNN, parsed policy descriptors. |
| 2 | Masked reconstruction and next-cycle tasks | Partial | Implemented and compared with trajectory-only, survival-only, and combined objectives. Three-seed comparison shows small, inconsistent effects; no reliable improvement. |
| 2 | Per-view and objective ablation screening | Completed for current candidate | 14 single-seed (42) configurations, 30 epochs, same five GroupKFold splits; three-seed full-vs-no-aux comparison. See `CPDT_RUL_ABLATIONS.md` and `results/metrics/cpdt_rul/experiments/`. Screening is not a final tuned estimate. |
| 2 | Nested loss-weight search | Completed, exploratory | Three candidate weight vectors chosen in inner grouped splits (10 epochs) then evaluated in outer folds (30 epochs). Point MAE did not beat tree baselines. |
| 2 | Multi-view performance diagnosis | Completed for current candidate | Seed-averaged cell residuals show compressed prediction range (slope 0.14–0.51 by landmark); finite Q(V) coverage is 98.3–98.5%; protocol descriptors are missing in about 0.8%; 13,181 parameters and roughly 90 seconds per five-fold seed run. See diagnostics CSVs and `CPDT_RUL_ABLATIONS.md`. |
| 3 | Alternative monotone trajectory and observation models | Screen completed; no promotion | Two trajectory forms × three likelihoods, 30 epochs, seed 42, same five cell folds. Power-law Gaussian had best aggregate observed trajectory error; no candidate beat matched tree point-RUL MAE. No repeated-seed follow-up because none was competitive. See `CPDT_TRAJECTORY_ALTERNATIVES.md`. |
| 3 | Alternative trajectory families / observation likelihoods | Partial | Two monotone trajectory families × three observation likelihoods screened on matched folds; no point-RUL improvement. Monotone splines, statistical change-point, decoder alternatives and further replicated validation remain untested. |
| 4 | IPCW survival evaluation | Implemented for saved multi-view/AFT outputs | Fold-specific censoring Kaplan–Meier estimates feed Uno C, time-dependent AUC/Brier, IBS and a descriptive calibration diagnostic. DeepSurv has fold Uno C only; no valid absolute conversion because fold-training scores were not saved. See `CPDT_SURVIVAL_EVALUATION.md`. |
| 3 | AFT conversion | Partial | Model-implied quantiles and crossing horizon are served; no empirical quantile calibration. |
| 3 | DeepSurv baseline hazard | Not complete | DeepSurv remains a relative-risk score; not converted to absolute survival/RUL. |
| 3 | IPCW survival metrics (Uno C, time-dependent AUC/Brier, IBS) | Implemented for available prediction distributions | Metric tests cover hand-calculated fixtures and unsupported censoring tails; AFT fold predictive-scale output was not saved for original baseline, and DeepSurv remains rank-only. |
| 3 | Trajectory forecasting metrics | Partial | Saved alternative checkpoints were evaluated on observed future-capacity horizons and latent monotonicity; probabilistic trajectory calibration and the original baseline's full horizon diagnostics remain limited. |
| 4 | Cell-disjoint conformal calibration | Exploratory screen completed | 74/25/25 train/cal/test cell split. Nine calibration event cells per landmark; held-out coverage ranges 88.9–100% but intervals are broad and test event samples only eight or nine. Not promoted to the final all-cell inference refit. |
| 4 | OOD evaluation | Implemented, weak evidence | Landmark-specific Ledoit-Wolf Mahalanobis references with disjoint calibration cells. Severe all-feature perturbation sensitivity varies 5.3–100%; test false-alert rate 0–10.5%. Advisory only. |
| 4 | Evidence abstention | Partial | Existing decision engine receives OOD status; uncalibrated RUL interval and missing sensor evidence still route to VERIFY. OOD not a validated fault signal. |
| 5 | Change-point / learned soft-stage modelling | Initial ablation completed | Historical piecewise-slope descriptors tested on same cell folds. Results mixed; no promotion. |
| 5 | Protocol conditioning | Partial | Existing descriptors and multi-view branch used; no robust protocol ablation or causal claim. |
| Integration | SensorTrust later-landmark correctness | Improved, partial | Exact sensor archive cycles 1–100 only; cycle 150+ returns unavailable evidence and VERIFY. |
| Integration | FastAPI | Research result API implemented | `/api/research/evaluation` exposes saved allow-listed trajectory, survival, calibration, OOD and stage tables; missing artifacts return explicit unavailable status. Existing CPDT/AFT prediction routes preserved. |
| Integration | React | Research results panel implemented | Results section loads saved research tables through configured FastAPI base URL and plots matched RUL MAE, Uno C, calibration coverage, OOD rates, and stage-feature MAE. Browser visual automation could not initialize; HTTP smoke, TypeScript and build checks passed. |
| Testing | Model/API/frontend | Passed configured checks | 35 Python tests passed including FastAPI research endpoint/missing artifact, OOD, calibration, stage and survival fixtures. TypeScript check and production build passed. No frontend component-test framework is configured. |

## Event-only point RUL comparison

Numbers are cycles. Baseline numbers are same-fold best point baselines from the existing comparison; multi-view numbers are mean ± standard deviation across three training seeds using the same cell folds. Each landmark uses the same eligible event cells.

| Landmark | Events | Best matched baseline MAE | Baseline model | Multi-view MAE | Multi-view RMSE | Multi-view R² |
|---:|---:|---:|---|---:|---:|---:|
| 50 | 43 | 41.29 | Extra Trees | 64.80 ± 4.49 | 94.33 ± 3.62 | -0.546 ± 0.119 |
| 100 | 43 | 38.89 | Random Forest | 50.46 ± 2.79 | 77.56 ± 4.41 | -0.046 ± 0.121 |
| 150 | 42 | 35.77 | CatBoost | 45.71 ± 6.44 | 70.77 ± 4.22 | -0.511 ± 0.177 |
| 200 | 42 | 33.95 | CatBoost | 56.40 ± 5.95 | 74.25 ± 4.17 | -0.663 ± 0.186 |
| 400 | 40 | 14.97 | Extra Trees | 33.45 ± 4.31 | 45.05 ± 3.06 | 0.016 ± 0.132 |

The multi-view candidate is worse by MAE at all five landmarks. Its mean Harrell C-index is 0.884, 0.886, 0.901, 0.910, and 0.948, respectively. C-index assesses event ordering and does not replace point error. An IBS is now available from fold-specific IPCW survival evaluation (see `CPDT_SURVIVAL_EVALUATION.md`); calibrated RUL intervals for this three-seed OOF evaluation remain unavailable.

The original CPDT baseline OOF MAE was 77.05, 59.18, 46.97, 47.67, and 14.11 cycles at the same landmarks. The multi-view candidate improves over that model at landmarks 50–150, is worse at 200, and degrades at 400; matched trees remain better across all landmarks. Full metrics and seed-level outputs are in `results/metrics/cpdt_rul/` and its `multiview/seed_*` subfolders (ignored by Git).

The three-seed full-objective versus trajectory-plus-survival-only comparison found small, inconsistent MAE differences: 64.80 vs 65.11 at 50, 50.46 vs 49.80 at 100, 45.71 vs 44.93 at 150, 56.40 vs 55.77 at 200, and 33.45 vs 33.78 at 400 cycles. The nested weight-search outer MAEs were 71.98, 54.47, 46.58, 54.27, and 29.01 cycles; all remain above the matched tree MAEs.

## Batch and censoring scope

The audited canonical cohort contains 124 cells: 43 June-2017 observed EOL cells, 41 May-2017 censored cells, and 40 April-2018 censored cells. A cell-wise test split can include censored cells from all three batches but cannot test event prediction on an unseen event-bearing batch. No out-of-batch EOL generalisation claim is made. NASA CPDT validation is not included.

## Verification performed

- `python scripts/audit_cpdt_rul.py`: recomputes saved baseline OOF metrics and verifies no train/test cell overlap.
- `python scripts/train_cpdt_multiview.py --epochs 30 --seed {42,123,777}`: three completed RTX 5060 (`cuda:0`) training runs, five GroupKFold folds each.
- `python scripts/run_cpdt_multiview_ablations.py` and `python scripts/summarize_cpdt_multiview_ablations.py`: completed 14-configuration per-view/objective screening, same five folds.
- `python scripts/tune_cpdt_multiview_weights.py`: nested grouped loss-weight search and outer-fold evaluation.
- `python scripts/summarize_cpdt_multiview.py`: produced seed mean/SD and same-fold baseline comparison.
- `scripts/run_cpdt_trajectory_alternatives.py`: six alternatives × five matched cell folds, seed 42; completed on RTX 5060. No model beat the matched tree point-RUL baseline.
- `scripts/evaluate_cpdt_trajectory_artifacts.py`: fold checkpoint trajectory and latent monotonicity evaluation completed.
- `scripts/recover_multiview_aft_oof.py`: reproduces saved point predictions to 1.14e-13 max absolute numerical difference; stores held-out AFT scale for survival evaluation.
- `scripts/evaluate_cpdt_survival_metrics.py` and `scripts/evaluate_deepsurv_ipcw.py`: fold-specific IPCW survival metrics completed for supported outputs; DeepSurv absolute conversion remains unavailable.
- `scripts/evaluate_cpdt_cell_disjoint_calibration.py --epochs 60 --seed 42`: completed on RTX 5060; 9 calibration and 8–9 held-out event cells per landmark.
- `scripts/calibrate_cpdt_ood.py`: completed cell-disjoint calibration and held-out/synthetic shift screen.
- `scripts/evaluate_cpdt_stage_features.py`: completed initial matched-fold feature ablation; gains are mixed.
- `.venv\Scripts\python.exe -m compileall -q api src scripts tests`: passed.
- `.venv\Scripts\python.exe -m unittest discover -s tests -v`: 35 passed, including six FastAPI integration tests, censoring-aware metric fixtures, alternative trajectory tests, stage truncation tests, conformal tests, and OOD tests.
- `npm run typecheck` in `dashboard/`: passed.
- `npm run build` in `dashboard/`: passed; Vite warns that generated JS bundles exceed 500 kB.
- Live HTTP smoke: `/api/research/evaluation` returned all five result sets (30 trajectory, 35 survival, 10 calibration, 5 OOD, and 15 stage rows); Vite returned HTTP 200. Browser UI automation could not initialize because the Windows helper failed to locate its kernel-assets path.
- `git diff --check`: passed; only Git line-ending conversion warnings were emitted.

## Research interpretation

The multi-view architecture and the new power-law models are candidates, not demonstrated point-RUL improvements. Their errors argue against replacing the existing tabular baselines. Fold-level IPCW survival metrics are available for saved multi-view and trajectory candidate distributions; DeepSurv remains ranking-only. Cell-disjoint calibration and stage/OOD studies have been implemented but remain small, exploratory screens. No held-out event-batch generalisation is possible within this cohort because its events come from one batch. The entire upgrade is not scientifically complete or field validated.
