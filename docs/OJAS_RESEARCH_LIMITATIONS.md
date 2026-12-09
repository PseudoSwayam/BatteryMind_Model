# OJAS Research Limitations and Completion Boundaries

## Data and evaluation

- Canonical MATR is 124 cells, 43 observed EOL events and 81 right-censored cells; raw extraction has 140 rows and is not the same cohort.
- All canonical observed EOL events are in the June 2017 batch. A genuine leave-batch-out event prediction test cannot be estimated from these batches.
- Only 40–43 event cells support landmark point RUL metrics. Uncertainty intervals and per-fold event counts are correspondingly imprecise.
- NASA has only three completed EOL cells in the project and supports exploratory analysis, not a robust independent RUL validation.
- Mendeley remains supplementary and has no demonstrated comparable canonical RUL benchmark in this completion.
- No real-world deployment/streaming BMS validation or labeled field-fault validation exists.

## Model evidence

- CPDT's monotone latent health is a modelling constraint, not proof of a validated electrochemical mechanism.
- CPDT point RUL substantially trails tabular baselines at 50–200 cycles; its 0.86-cycle edge at 400 cycles is uncertain under paired cell bootstrap.
- The multi-view model ranks risk reasonably but has weaker point MAE than the tabular winner at every evaluated landmark.
- Protocol/stage effects vary by landmark; the observed association is not causal and all event labels share one batch.
- The matched 100-cycle Ridge hybrid improvement is not statistically resolved by a cell-level bootstrap; the old 12.2% headline was from unmatched folds.
- DeepSurv remains relative risk; a calibrated conversion to remaining cycles is unavailable.
- Cell-disjoint conformal intervals are broad, based on nine calibration events per landmark, and not wired to the final all-cell inference fit. Live CPDT dropout spread is uncalibrated.
- OOD thresholds and synthetic SensorTrust perturbations are not validated against field anomalies.

## Suitable claims

OJAS is an integrated battery prognostics research POC with leakage-aware cell-wise evaluation, event/censor-aware analysis, actual dataset inference, sensor-quality checks and an evidence-gated UI. The results support investigating protocol-aware features, survival ranking and late-landmark trajectory estimation. They do not yet support high-accuracy early-life RUL, cross-batch generalisation, calibrated individual risk, field fault detection, or production BMS/maintenance claims. Further work should improve the current evidence with the existing data through nested model selection, not present a novel model family as validated before matched gains are shown.
