# OJAS final validation status

Validation checkpoint: 2026-12-09.

## Completed in this continuation

- Audited the existing canonical MATR-124 data, model outputs, API, frontend, and prior reports before new comparisons.
- Created an append-only benchmark v1 with fresh row-level OOF predictions for Ridge, Random Forest, Extra Trees, CatBoost, and XGBoost on the CPDT cell split manifest, then registered existing CPDT, multiview, and trajectory-alternative outputs.
- Re-audited the 100-cycle hybrid headline. The older 12.2% figure used a different fold assignment; both hybrid heads are now retrained on the shared registry manifest and compared to the same-fold baselines with a paired cell bootstrap.
- Independently compared Uno C-index, Brier score, and integrated Brier score to scikit-survival 0.28.0 using the same train-fold censor distribution.
- Replicated the stage feature comparison across three model seeds and saved row-level and fold-level results.
- Added cell-disjoint synthetic noise, drift, stuck-value, protocol-shift, outlier, combined, and missingness OOD screens. Saved a v2 detector artifact and configured API loading to prefer it.
- Added benchmark and stress/replication report categories to the FastAPI research endpoint; dataset API exposes actual loaded cycle counts and EOL definitions.
- Consolidated 11,201 existing OOF predictions into a fresh canonical benchmark package. The build script verifies cell, label, and fold agreement and generates per-cell paired bootstrap comparisons without retraining.
- Audited CPDT point residuals by landmark and corrected the previous narrative: CatBoost, not Extra Trees, is the best tabular baseline at 150 and 200 cycles in the canonical OOF table.
- Added stable machine-readable evidence-gate reason codes to CPDT/AFT and SensorTrust API responses, retaining prior decision states and explanatory strings.
- Added direct decision-priority and API reason-code regression tests and published final research, CPDT, survival, calibration, OOD/SensorTrust, and limitations reports.
- Rebranded the visible application/API to OJAS and removed absolute local checkpoint paths from the browser evidence snapshot.
- Added Playwright browser tests using the installed Edge browser and attempted a production frontend build successfully.

## Results and limits

See `OJAS_MODEL_BENCHMARK.md` and `OJAS_FINAL_RESEARCH_REPORT.md` for scores. Results are matched cell-wise, with point metrics evaluated on 40–43 observed-event cells depending on landmark. CPDT underperforms selected tabular baselines at cycles 50–200; its 400-cycle MAE is 14.11 vs Extra Trees 14.97, a 0.86-cycle difference with a paired bootstrap interval that crosses zero. The matched 100-cycle physics/protocol Ridge head has 32.88-cycle MAE versus the best baseline at 38.89, but its paired cell bootstrap interval crosses zero. The hybrid CatBoost head has higher MAE than standard CatBoost. These are small-cohort results, not evidence of external generalisation. The stage-feature result varies by landmark and remains experimental.

Survival metric implementations match scikit-survival to numerical precision on the saved fold outputs. Calibration remains exploratory: the live final-refit model does not serve the cell-disjoint conformal interval as a calibrated live interval. DeepSurv has no suitable saved fold risk/checkpoint data for baseline-hazard conversion, so remains a risk-ranking model. OOD results use synthetic transformations and are not field fault validation. All MATR observed EOL events arise from the June 2017 batch; a held-out-batch event evaluation is not available.

## Verification completed

- `python -m compileall -q api scripts src`: passed.
- `python -m pytest -q`: 38 passed; two non-failing dependency deprecation warnings (includes reason-code/API regression coverage).
- `npm run build`: passed in the latest documentation refresh. Vite warns that the GL and main JavaScript chunks exceed 500 kB (about 923 kB and 1,118 kB respectively); chunk-splitting remains an optimization item.
- `npm run test:e2e`: 2 passed in installed Microsoft Edge. Browser coverage includes OJAS branding, API-backed benchmark rendering, selecting an observed MATR event cell, executing live CPDT-RUL inference and evaluation, executing a +15 °C SensorTrust check, and verifying the canonical MATR API counts and hidden artifact paths.
- The browser workflow used a real observed-EOL cell and recorded HTTP 200 for `/api/predict`, `/api/evaluate`, and `/api/sensor-test`.
- The new API service starts with saved model artifacts; CPDT and sequence checkpoints load on CUDA ordinal `cuda:0` when available. No retraining was performed for the audit and OOD thresholding work.

The API can be started with the exact command in `OJAS_DEPLOYMENT.md`. For this workspace session it is also left running locally on port 8000 alongside Vite on port 5173. A static Vercel deploy still requires a separately hosted Python service and artifacts; that cloud setup is not included.
