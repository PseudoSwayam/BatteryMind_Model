# CPDT-RUL continuation audit

Audit performed before this continuation's model changes.

## Repository and reference work

- Existing code includes the baseline CPDT (`src/cpdt_rul.py`, `scripts/train_cpdt_rul.py`), multi-view candidate (`src/cpdt_multiview.py`, `scripts/train_cpdt_multiview.py`), experiment runners, grouped-fold manifests, API inference, Model Playground, and the evidence-gated decision engine.
- The full-objective reference is present for seeds 42, 123, and 777. Each seed has 615 OOF landmark rows for 124 cells, five fold assignments, metrics, training logs, and five fold checkpoints.
- I loaded all 15 seed/fold checkpoints successfully. I did not rerun the completed multi-view reference runs or ablations.
- The canonical cohort and its event/censor definition are documented in `CPDT_RUL_AUDIT.md`: 124 cells, 43 observed events and 81 censored; all observed events are in the June 2017 batch. The separate raw 140-row extraction remains outside this evaluation.
- Git already had changes in `.gitignore`, `README.md`, API, Model Playground and decision-engine files, along with research scripts/docs. I preserved these existing edits. Generated checkpoints and result tables are ignored by Git.

## Inference and sensor evidence

- The saved CPDT final artifact is loaded once by FastAPI at startup; API routes currently serve model inference, cell/sample data, sensor tests and per-cell evaluation.
- `sensor_archive_cycle` only returns a sensor cycle when the requested landmark is in the available 1–100-cycle tensor. Later landmarks yield unavailable sensor evidence and the decision engine routes that case to `VERIFY`.
- There is no dedicated read-only research-results API or research evaluation page yet. The existing Model Playground contains the CPDT demonstration.

## Test inventory

- The repository contains two Python test files: 15 tests total, including four FastAPI integration tests. There is no separate discovered legacy Python test suite.
- `dashboard/package.json` provides `typecheck` and `build` scripts but no frontend unit/component test command or test framework.
- The recorded Python tests and Vite production build had passed in the previous continuation. They will be rerun after implementation; this continuation adds automated test coverage as needed.

## Next work

The next experiment is a small, matched-fold comparison of alternative monotone degradation trajectories and robust observation likelihoods. Existing tree models remain the point-RUL reference; the multi-view CPDT remains experimental unless new held-out evidence justifies promotion.
