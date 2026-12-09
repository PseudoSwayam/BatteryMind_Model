# CPDT-RUL continuation audit

## Baseline and data audit

- Cohort file: `dataset/processed/matr_cycle_features_published_124.csv` and matching published-124 target table.
- Recomputed cohort: 124 cells, 99,198 valid non-placeholder cycle rows, 43 observed EOL cells, and 81 right-censored cells.
- Batch composition: May 2017 has 41 censored cells; June 2017 has 43 observed events; April 2018 has 40 censored cells.
- Saved five-fold GroupKFold manifest has no cell ID shared between each fold's train and test sets.
- `scripts/audit_cpdt_rul.py` recomputes point metrics from the stored OOF predictions and asserts agreement with the reported metrics.
- The final all-cell checkpoint remains an inference/demo artifact; grouped OOF predictions remain the evaluation source.

## Existing components reviewed

| Area | Existing implementation | Current gap |
|---|---|---|
| CPDT trajectory | Square-root plus linear monotone latent-capacity law; Huber trajectory loss; Gaussian AFT event/censor term | Alternative trajectory families and repeated-seed comparisons have not been trained |
| Inputs | Landmark-truncated tabular cycle summaries, sparse 9-point Q(V) curve summaries, protocol descriptors | No evaluated learned temporal/curve/operating multi-view model |
| Survival | Gaussian AFT-like CPDT likelihood; separate AFT and DeepSurv artifacts | CPDT likelihood is a parametric approximation; DeepSurv remains relative risk; IPCW Brier/Uno metrics and baseline hazard validation remain absent |
| Uncertainty | CPDT MC-dropout spread; prior conformal experiment | Dropout output is not calibrated; no cell-disjoint calibration/test evaluation in this upgrade |
| Stage/protocol | Short/long slope ratio and parsed fast-charge policy descriptors | No tested change-point or learned soft-stage model; event status is batch-confounded |
| SensorTrust | Heuristic checks on raw intra-cycle curves archived for cycles 1–100 | Later landmarks now report unavailable rather than reusing cycle 100; no equivalent raw archive exists after cycle 100 |
| Backend | FastAPI model registry, prediction and evaluation routes, CPDT and AFT paths | Full schemas, complete research result endpoints, and comprehensive API contract coverage remain incomplete |
| Frontend | React Model Playground and trajectory chart | No complete evaluation/research dashboard or all requested plots |

## Continuation changes in this revision

- Added `src/cpdt_multiview.py` and `scripts/train_cpdt_multiview.py` with compact GRU history encoding, per-cycle Q(V) CNN, operating-condition MLP, masked view fusion, and auxiliary reconstruction/next-cycle losses. Trained three 30-epoch seeds with the same five cell-wise folds. This candidate had worse point MAE than the matched tree baselines at every landmark and is not listed as an available model. See `docs/CPDT_RUL_MULTI_VIEW_EXPERIMENT.md`.
- Fixed SensorTrust coverage semantics. The API only assesses a raw intra-cycle window when it has measurements for the exact requested landmark (currently cycles 1–100). At later landmarks it returns `sensor_quality: null`, a coverage status, and `VERIFY` rather than silently using stale cycle-100 measurements.
- Missing sensor-quality evidence is handled by the decision engine as `VERIFY`; a measured score below the configured severe threshold still yields `ABSTAIN`.
- Added `tests/test_api_cpdt.py` for health/model loading, stale-window prevention, unsupported landmarks, and unknown cells.

## Not completed by this continuation

The multi-view module has a fold-local sequence builder, training loop, auxiliary objectives, and three-seed evaluation, but the full per-view/objective ablation matrix was not run. The alternative trajectories, observation-likelihood comparison, censor-aware IPCW survival metrics, DeepSurv baseline-hazard estimation, cell-disjoint calibration, OOD validation, change-point/soft-stage experiments, complete evaluation API/dashboard, and full frontend test framework remain outstanding. See `docs/RUL_LIMITATIONS.md`.

## Verification evidence

- `scripts/audit_cpdt_rul.py`: passed; saved metrics reproduced to numerical tolerance and fold cell assignments verified disjoint.
- `python -m compileall -q api src scripts tests`: passed.
- `python -m unittest discover -s tests -v`: 14 tests pass, including four API integration checks using actual saved artifacts and actual MATR cells.
- `npm run build` in `dashboard/`: passed; Vite still warns that generated JS chunks exceed 500 kB.
- `git diff --check`: passed.
