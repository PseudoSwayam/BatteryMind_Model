# OJAS implementation audit

Audit checkpoint: 2026-12-09. No new model training was started before this audit. Existing uncommitted user-workspace changes and saved experiment outputs are being preserved.

Continuation status: completed audit, versioned matched-fold benchmark export, independent scikit-survival validation, three-seed stage-feature replication, expanded synthetic OOD stress screen, OJAS frontend/API branding and live research/dataset integration, and browser/API verification. See `OJAS_FINAL_VALIDATION.md` and `OJAS_MODEL_BENCHMARK.md` for measured results and limitations.

## Existing implementation verified

- The repository already contains the canonical MATR-124 cohort pipeline and CPDT trajectory, multi-view, ablation, alternative-trajectory, survival, calibration, OOD, and historical-stage experiments.
- The canonical cohort metadata are 124 cells, 99,198 valid cycle records, 43 observed events, 81 right-censored cells, and a 0.88 Ah EOL threshold. All observed events are in the June 2017 batch; the raw 140-row extraction remains a separate cohort.
- Saved CPDT OOF data have 615 cell-landmark rows across five landmarks and a five-fold manifest. The all-cell CPDT checkpoint and OOD reference are present. Existing multi-view seed/fold checkpoints and prediction outputs are present.
- FastAPI already exposes model/data/sample/predict/evaluate/SensorTrust routes and read-only research evaluation routes. The React/Vite application has Overview, Model approach, Model Playground, Results, and Research details sections, an API-backed CPDT results panel, and the live CPDT demonstration.
- SensorTrust raw tensor coverage is limited to cycles 1–100. The CPDT API returns unavailable sensor evidence after cycle 100 rather than reusing a stale cycle.
- The project test inventory is seven Python test modules (35 tests at the prior checkpoint). The frontend has TypeScript/build scripts but no component or browser-test setup.
- The prior Vite build warning is caused by large GL and app bundles. There is no PWA manifest; `dashboard/index.html` is the active browser metadata source.

## Artifact verification

Verified files include the canonical CPDT OOF metrics/predictions and split manifest; same-fold tree baseline summary; alternative trajectory OOF artifacts; fold-wise survival metric tables; cell-disjoint calibration and OOD outputs; stage-ablation results; final CPDT checkpoint; and cell-disjoint OOD artifact. The previously reported 35 Python tests and frontend build were rerun at the prior checkpoint; this continuation will rerun them after changes.

## Benchmark inconsistencies to resolve

1. At 400 cycles, the report calls Extra Trees (MAE 14.97) the best tree, while baseline CPDT has MAE 14.11 on the same nominal event count. CPDT is therefore lower MAE than that tree at this landmark; “best model” and “best tree model” must be distinguished.
2. The stage-ablation table's Extra Trees baseline (14.919 at 400 cycles) is not exactly the comparison report's 14.97. The stage script used a different fold-specific estimator seed, so it is not a direct reproduction of the canonical tree run.
3. Multi-view results include both pooled OOF values and averages over three training seeds. These answer different summaries and must not be interchanged.
4. Baseline tree reports preserve pooled metrics but do not currently preserve an OOF prediction table from the CPDT-matched baseline runner. This prevents independent reconstruction of every tree summary from row-level predictions and requires a versioned rerun/export before the benchmark can be called fully reproducible.
5. Earlier narrative claims that CPDT is worse than trees “at all landmarks” conflict with the 400-cycle MAE above. Model ranking should be stated per landmark and metric.

The registry work will write new versioned result files and leave the existing CSVs, manifests, OOF predictions, and checkpoints unchanged. Any unresolved model comparison will be marked as summary-only or unresolved rather than made comparable by assumption.

## Current platform gaps

- User-facing branding remains BatteryMind in the browser title, sidebar, landing copy, footer, playground copy, and static project snapshot. The API title is also BatteryMind.
- `dashboard/src/data/projectData.json` contains a local Windows model path. The dashboard should not ship machine-specific paths.
- Dataset Explorer content is currently based primarily on a static snapshot; the backend already has dataset metadata/cell routes, so the product should consume actual API metadata.
- Research results are grouped into five categories but do not yet include one complete benchmark registry, model capability metadata, or row-level evaluation provenance for every plot.
- Live CPDT output identifies its dropout spread as uncalibrated, but should expose calibration applicability/status explicitly and consistently in its schema and UI.
- DeepSurv has held-out relative-risk predictions and fold Uno-C metrics, but fold-training risk scores/checkpoints needed for a non-leaking Breslow baseline hazard were not found in the existing saved artifact inventory. It remains ranking-only unless a valid fold model can be recovered.
- OOD screening covers limited synthetic perturbations; it is not a field fault detector. Stage ablation is single-configuration and must not be promoted.
- No browser automation dependency exists. A local Edge executable is installed, so Playwright with that executable is a feasible browser-test option; no Playwright browser binaries need to be downloaded if system Edge can be launched.
- The Vite production bundle contains a large GL chunk and application chunk; the research Results view is not yet split as a lazy-loaded page/component.

## Planned implementation files

| Area | Files to create or update |
|---|---|
| Benchmark | `scripts/build_ojas_benchmark_registry.py`; versioned OOF/registry outputs under `results/metrics/ojas_benchmark/`; `docs/OJAS_MODEL_BENCHMARK.md` |
| Research | `src/survival_metrics.py`, `src/conformal_rul.py`, `src/ood_detection.py`, `src/degradation_stage.py`, and matching evaluation scripts/tests only where audit identifies a defect or a missing experiment |
| API | `api/main.py`; API integration tests for metadata, registry, error states and calibration/OOD semantics |
| Frontend | `dashboard/src/App.tsx`, `dashboard/src/components/ModelPlayground.tsx`, `dashboard/src/data/projectData.json`, styles and `dashboard/index.html`; add an API-backed Dataset Explorer and preserve existing nav/routes |
| Browser/performance | Dashboard Playwright config/test and package scripts; lazy-load the large research panel if bundle analysis confirms a clean split |
| Documentation | `README.md`, `docs/CPDT_RUL_UPGRADE_STATUS.md`, `docs/CPDT_RESEARCH_DASHBOARD.md`, plus `docs/OJAS_ARCHITECTURE.md`, `docs/OJAS_DEPLOYMENT.md`, and `docs/OJAS_FINAL_VALIDATION.md` |

No model checkpoints, processed datasets, existing fold manifests, or original experiment tables will be renamed or overwritten for the OJAS display-name change.
