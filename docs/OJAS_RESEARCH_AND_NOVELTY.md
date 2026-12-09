# OJAS Research Contributions and Novelty Assessment

## Assessment in brief

OJAS combines battery health prediction, censor-aware survival analysis, a monotone latent degradation trajectory, protocol and curve features, sensor-quality checks, uncertainty experiments, an API and an interactive demonstration. The **system integration and evaluation discipline are distinctive engineering work**. The model ingredients are established techniques in battery prognostics and machine learning; the repository does not support calling the current architecture first-of-its-kind, nor claiming that CPDT-RUL improves point-RUL accuracy overall.

## What problem the research addresses

SoH measures current battery capacity relative to its reference; RUL estimates the number of cycles from an observation point until a chosen EOL definition. Early-life RUL is hard because it requires extrapolating a long, variable trajectory from little history. Observed capacity contains noise and occasional rebounds. Different datasets use different capacity references, chemistries and protocols. Some tests stop while a cell is still usable. Those are right-censored lives: we know the battery survived at least through the last recorded cycle, but do not know its exact EOL cycle. Ignoring that evidence or labelling the last observed cycle as failure biases lifetime modelling.

For EVs, storage, BMS monitoring, maintenance and lifecycle planning, a useful estimate should identify its observation window and EOL definition and disclose when sensor quality, domain compatibility or uncertainty weakens the evidence. OJAS targets those workflows as a research platform; none of those live operational applications has been field-validated here.

## Actual methodological components

### CPDT-RUL trajectory model

CPDT models a latent capacity/health trajectory with a non-negative rate parameterization. It fits noisy observed capacity robustly, includes an event-time contribution for complete lives and a survival contribution for censored lives, and derives a candidate RUL from the predicted trajectory's crossing of the dataset-specific EOL threshold. The monotonic constraint applies to latent health, not each noisy measurement.

This is more interpretable as a future degradation curve than direct scalar regression. It exposes the assumed curve and crossing point and can use censoring. However, the current benchmark falsifies any claim that this formulation is generally more accurate: pooled cell-held-out point MAE is 77.05/59.18/46.97/47.67 cycles at landmarks 50/100/150/200, all worse than the best matched tabular baseline. At 400 it achieves 14.11 vs ExtraTrees 14.97, a 0.86-cycle point edge with a paired interval crossing zero. Monotone latent shape is a modelling constraint, not a verified electrochemical mechanism.

### Censor-aware survival

MATR's 81 right-censored cells contribute their measured histories and a survival lower-bound likelihood to survival/trajectory fits. Observed-event labels are not invented for them in point regression. Uno C-index and IPCW Brier/IBS calculations use the training-fold censor distribution; an independent scikit-survival implementation matches the local metrics to numerical precision on the stored folds. That verifies the metric code, not the calibration of model probabilities or the statistical assumption that censoring is independent conditional on inputs.

DeepSurv's scalar is relative risk. Without saved fold-specific training risk scores/checkpoints to estimate an honest baseline hazard, it is not converted to absolute survival or RUL. AFT and multi-view scores are model-implied survival estimates, not empirically calibrated event probabilities.

### Multi-view representation

The experimental encoder combines temporal degradation history, a sparse nine-point Q(V) representation and operating/protocol features. Fusion is compact, with masking for unavailable views; auxiliary objectives tested masked reconstruction and next-cycle prediction. It is an implemented experiment, not a validated improvement. At three-seed mean point MAE 64.80/50.46/45.71/56.40/33.45 cycles across 50/100/150/200/400, it trails the best tabular baseline at every landmark. It has better multi-view survival ranking at later landmarks (Uno C 0.947 at 400), but ranking is not accurate cycle prediction.

### PhysicsProtocol hybrid

This hybrid supplies early measured history, Q(V)-shape information and parsed fast-charge descriptors to Ridge or CatBoost point heads and AFT heads. Calling it “physics-inspired/protocol-aware features” is more accurate than claiming an electrochemical physics model. On matched 100-cycle folds, Ridge MAE is 32.88 cycles versus best baseline RandomForest 38.89, a 6.01-cycle (15.45%) observed reduction. The cell-paired bootstrap 95% interval for reduction is -2.05 to 18.08 cycles, including zero. The matched hybrid CatBoost MAE is 42.45, worse than standard CatBoost at 40.80. The historical 12.2% comparison used a different fold assignment and is retired as a supported claim.

### Evidence-aware decision layer

The API and frontend combine prediction outputs with SensorTrust checks, missingness and cell-disjoint OOD flags where present. The configurable decision engine uses PREDICT, FLAG, VERIFY, ABSTAIN and RECOMMEND DIAGNOSTIC. Machine-readable reason codes make the leading reason explicit. Missing same-cycle sensor evidence after the archived 100th cycle, or lack of a validated interval, can cause VERIFY. This differs from returning a bare scalar, but it is an integration and decision-transparency contribution; not a new statistically validated battery prognosis method. SensorTrust quality scores are heuristic and anomalies are not confirmed faults.

## Contribution classification

| Candidate contribution | Classification | Evidence and boundary |
|---|---|---|
| Nonnegative latent degradation and threshold-crossing RUL with censor-aware likelihood | Implemented technical contribution; experimental | Code and cohort-aware loss exist. Early point accuracy does not beat baselines; no validated mechanistic law. |
| Survival metrics that retain right-censored cells and are independently cross-checked | Demonstrated experimental/engineering contribution | Internal metric implementations match scikit-survival at numerical precision. Does not validate censoring assumptions or calibrated probabilities. |
| PhysicsProtocol feature and point-head comparison | Implemented and experimentally evaluated hypothesis | Matched Ridge point estimate is better at 100 cycles but paired uncertainty crosses zero; CatBoost hybrid is worse. |
| Multi-view temporal, curve and operating-condition representation | Implemented experimental contribution | Ablations and three seeds saved. No point-MAE win over matched tree baselines. |
| OOD + SensorTrust + evidence gate in a live inference workflow | Implemented application/integration contribution | Real API is connected; controlled synthetic stress only, natural source-window issues present, no field-fault labels. |
| A novel, superior CPDT architecture or proven cross-batch lifetime method | Not demonstrated | Current data and OOF scores do not support this claim. |
| Calibrated live individual RUL interval | Future extension | Cell-disjoint calibration has 9 calibration events per landmark, broad intervals; it is not applied to the all-cell live refit. |

## Architecture, integration, application and hypothesis

- **Novel architecture:** a methodologically distinct model structure or objective versus prior art. OJAS has not established this level of novelty.
- **Novel integration:** known models and checks assembled into a coherent pipeline with explicit censoring, cell-wise evaluation and evidence-gated API behavior. This is OJAS's strongest defensible distinction.
- **Novel application:** applying established approaches to a specific problem or user workflow. OJAS provides a battery research showcase and live measured-cell demo, but not a field deployment.
- **Engineering contribution:** executable loaders, feature schemas, saved artifacts, fold-level OOF analyses, backend, frontend, tests and traceable reports.
- **Research hypothesis:** protocol/stage/curve features and trajectory/survival coupling could help if matched results, uncertainty and independent-domain validation confirm it. Current experiments are mixed or negative.

## Closest-prior-art context

These references show why the ingredients should not be presented as unprecedented:

1. **Severson et al. (2019), “Data-driven prediction of battery cycle life before capacity degradation,” Nature Energy.** Uses early discharge-voltage curve information for LFP/graphite lifetime prediction. DOI: [10.1038/s41560-019-0356-8](https://doi.org/10.1038/s41560-019-0356-8). OJAS uses the related MATR research population, so it is particularly important not to frame early-cycle lifetime prediction itself as new.
2. **Shi, Rivera & Wu (2022), “Battery health management using physics-informed machine learning: Online degradation modeling and remaining useful life prediction,” Mechanical Systems and Signal Processing.** Combines a physics-based degradation model and LSTM while using operating conditions. DOI: [10.1016/j.ymssp.2022.109347](https://doi.org/10.1016/j.ymssp.2022.109347). Thus hybrid physics/data-driven degradation modelling predates OJAS.
3. **“Physics-informed neural network for lithium-ion battery degradation stable modeling and prognosis” (2024), Nature Communications.** The paper explicitly incorporates a monotonicity loss in a battery degradation model. DOI: [10.1038/s41467-024-48779-z](https://doi.org/10.1038/s41467-024-48779-z). A monotone latent curve alone is not a novel claim.
4. **“The challenge and opportunity of battery lifetime prediction from field data” (2021), Joule.** Reviews the opportunity and difficulties of learning from noisy field battery records and combining data-driven/physical approaches. DOI: [10.1016/j.joule.2021.06.005](https://doi.org/10.1016/j.joule.2021.06.005). OJAS lab-cycle evaluation should not be equated to a field-capable monitoring system.
5. **“Robust survival model for the prediction of Li-ion battery lifetime reliability and risk functions” (2024), Energy and AI.** Studies survival models and lifetime/risk functions on public MATR data. DOI: [10.1016/j.egyai.2024.100465](https://doi.org/10.1016/j.egyai.2024.100465). Survival-aware battery life modelling is not itself novel.

These are a focused closest-prior-art check, not a systematic review of every 2021–2026 paper. Search result and article details were checked on publisher/primary pages. No “first” claim is made.

## Three strongest defensible presentation claims

1. **OJAS preserves incomplete lifetime evidence:** its MATR survival pipeline includes 81 cells whose EOL was not observed, without assigning them made-up exact RUL labels.
2. **OJAS evaluates RUL by unseen cells and reports when models do not win:** it uses shared five-fold cell-wise predictions and shows tree baselines outperform the trajectory model at early landmarks; late CPDT's 0.86-cycle edge remains statistically inconclusive.
3. **OJAS connects prediction with evidence checks:** its live API/website can show a saved-model estimate, a held-out OOF record, SensorTrust findings and an explicit evidence decision/reason code, while warning when intervals are uncalibrated or sensor evidence unavailable.

## References and repository evidence

- Canonical result and matched bootstrap: `results/metrics/ojas_benchmark/final_v1/` and `docs/OJAS_MODEL_BENCHMARK.md`.
- CPDT and multi-view evaluations: `docs/OJAS_CPDT_RUL_VALIDATION.md`, `docs/CPDT_RUL_ABLATIONS.md`, `docs/CPDT_TRAJECTORY_ALTERNATIVES.md`.
- Survival: `docs/OJAS_SURVIVAL_EVALUATION.md`.
- Calibration and OOD/SensorTrust: `docs/OJAS_UNCERTAINTY_CALIBRATION.md`, `docs/OJAS_OOD_SENSORTRUST_VALIDATION.md`.
- Code: `src/cpdt_rul.py`, `src/decision_engine.py`, `src/sensortrust.py`, `api/main.py`, `dashboard/src/components/ModelPlayground.tsx`.
