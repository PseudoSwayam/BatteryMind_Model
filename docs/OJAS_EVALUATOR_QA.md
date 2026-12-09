# OJAS Evaluator Questions and Answers

## 1. What is OJAS?

OJAS is a battery prognostics research platform. It estimates State of Health and remaining cycles using research battery records, compares several models, and checks whether data quality or model evidence calls for verification.

## 2. What is actually novel about it?

We do not claim a first-of-its-kind architecture. Our strongest defensible contribution is integration: canonical cohort handling, cell-wise model comparisons, survival analysis for censored cells, trajectory-threshold inference and an evidence-aware live demonstration are all made inspectable in one workflow. The CPDT trajectory and hybrid improvements remain experimental, not proven wins.

## 3. Why is battery RUL hard to predict?

Cells age at different rates, measurements are noisy, and early in life there may be little evidence of later degradation. A small error in estimated degradation rate can become a large error when projected hundreds of cycles forward.

## 4. What is the difference between SoH and RUL?

SoH describes the battery's present condition relative to a reference capacity. RUL is the remaining number of cycles from a selected observation point to a stated end-of-life threshold. Total cycle life and remaining life are not interchangeable.

## 5. What does “right-censored” mean?

The experiment ended while a cell was still above the EOL threshold. Its life is known to be longer than its recorded follow-up, but the exact failure cycle is unknown. MATR has 81 such cells in the canonical 124-cell cohort.

## 6. Why include survival analysis?

It lets those censored cells contribute their partial histories and known minimum lifetime without inventing an exact EOL label. Survival ranking metrics are kept separate from cycle-level RUL error.

## 7. Why use CPDT-RUL?

Direct regression predicts one RUL number. CPDT also represents a future latent capacity path and derives candidate RUL from its crossing of the dataset's threshold. This makes the assumption visible and lets the model include censoring, but CPDT's current point accuracy does not beat tree baselines at 50–200 cycles.

## 8. Why are tree models better at some landmarks?

They fit the available tabular signals efficiently with few independent cells. In this canonical evaluation, ExtraTrees leads at 50 and 400 cycles, RandomForest at 100, and CatBoost at 150 and 200. The best model changes by landmark; added architecture complexity has not consistently helped.

## 9. What does PhysicsProtocol contribute?

It adds parsed charging-protocol descriptors and voltage-capacity curve features to the measured history. Its matched Ridge head has a better point estimate at 100 cycles, but a paired cell bootstrap includes no improvement; its CatBoost head is worse than standard CatBoost. We call this protocol-aware feature engineering, not a validated electrochemical model.

## 10. Does the multi-view model improve RUL accuracy?

Not by point MAE in the current experiments. It combines temporal, Q(V) and operating-condition views and has stronger later survival ranking, but its three-seed point MAE is worse than the best tabular baseline at every tested landmark.

## 11. How do you prevent data leakage?

Cells, not cycle rows, are assigned to folds with GroupKFold. Landmark inputs are truncated at their observation point; feature transforms are fit in training folds; cell-disjoint splits are used for conformal calibration. The canonical benchmark builder also rejects OOF artifacts if the cell's event label or fold differs across compared files. We do not claim a formal audit of every historical pipeline outside those experiments.

## 12. What are the key results?

For MATR SoH, XGBoost has MAE 0.845 percentage points, RMSE 1.321 and R² 0.911. For point RUL, the best matched tabular MAEs at 50/100/150/200/400 cycles are 41.29/38.89/35.77/33.95/14.97 cycles. CPDT is 77.05/59.18/46.97/47.67/14.11; its tiny L400 edge is uncertain. Only 40–43 EOL cells contribute to the point metrics.

## 13. What do survival results establish?

They establish that the censor-aware metric implementations agree with an independent scikit-survival implementation on the stored fold outputs. Multi-view has strong ranking performance (Uno C 0.947 at 400 cycles). This does not mean that its cycle counts are more accurate or that its survival probabilities are calibrated.

## 14. Is the DeepSurv output RUL?

No. It is a relative-risk score. A calibrated baseline hazard was not reconstructed because the needed fold-specific training scores/checkpoints are missing. We do not display its score as remaining cycles or a failure probability.

## 15. What does SensorTrust do?

It checks the archived voltage, current and temperature curve for configured missingness, outlier, drift, stuck and plausibility signals and compares an original trace with a fault-injected copy. Its score is heuristic. The source windows can already contain flags, and archived same-cycle sensor evidence is available only through cycle 100.

## 16. What does OOD mean here?

Out-of-distribution means the measured feature pattern is unusual relative to the cells used to calibrate the screen. It is a statistical shift warning, not proof of a battery fault. Current performance was tested with artificial perturbations, not field-labeled examples.

## 17. How does OJAS handle uncertainty?

It has experimental cell-disjoint conformal intervals, but only nine calibration event cells per landmark; intervals are broad and are not attached to the final live model. The live trajectory spread is uncalibrated. The evidence gate therefore routes unsupported uncertainty to VERIFY instead of showing a confidence percentage.

## 18. Why might the site say VERIFY after giving a prediction?

The number is a model estimate; the decision reports whether the evidence is sufficient to rely on it. Missing matched sensor evidence, a sensor-quality problem, distribution shift or lack of calibrated uncertainty can make verification the responsible output. The API includes a reason code and explanatory text.

## 19. What is the main limitation of the MATR evaluation?

All 43 observed EOL events are in the June 2017 batch. Cell-wise cross-validation does not answer how the model will perform on an entirely new batch with observed failures. The event sample is also small.

## 20. Has OJAS been validated on real EV or grid-storage systems?

No. The website and backend are a local research demonstration using laboratory cycling records. Streaming BMS input, pack-level operation, real deployment decisions and measured maintenance outcomes have not been validated.

## 21. What would you improve next?

Improve early-landmark point accuracy under nested cell-wise model selection, obtain meaningful live calibration from the existing held-out data without leakage, and establish an event-bearing external validation. Also assess how the SensorTrust policy behaves on a larger set of clean and corrupted source windows. Until evidence supports it, keep the model choice and threshold decisions cautious.

## 22. What is the safest one-sentence claim?

“OJAS is a tested research prototype that compares battery-health and lifetime models, retains incomplete lifetimes for survival analysis, and exposes evidence limitations; it does not yet demonstrate high-accuracy early RUL or cross-batch deployment readiness.”

## Metric/source references

`docs/OJAS_MODEL_BENCHMARK.md`, `docs/OJAS_COMPLETE_VALIDATION_REPORT.md`, `docs/OJAS_RESEARCH_AND_NOVELTY.md`, `docs/OJAS_RESEARCH_LIMITATIONS.md`.
