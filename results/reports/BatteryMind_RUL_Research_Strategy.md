# BatteryMind RUL Research Strategy

**Scope:** repository audit and a research-backed improvement plan using only data and compute already present in BatteryMind. This is a strategy, not a claim that proposed changes have been implemented or have improved scores.

**Evidence labels used below**

- **Repository finding** means confirmed in the checked-in project artifacts or source.
- **Published result** means reported by a cited paper or public system source; its score is not directly comparable to BatteryMind unless the data, target, and split match.
- **Hypothesis** means an experiment BatteryMind should run; no gain is claimed before that experiment.

## 1. Executive summary

BatteryMind already has a useful foundation for RUL work: cell-wise baseline comparisons, a paper-aligned MATR cohort with event and right-censoring labels, early-life feature tables, a protocol-aware hybrid, an AFT survival branch, a CNN-LSTM/DeepSurv experiment, evaluation artifacts, and a FastAPI inference service.

The most defensible route to better RUL is **not** simply making the network larger or adding an SOC percentage. It is to improve the RUL learning problem in three places:

1. **Train a health-trajectory model whose predicted degradation is physically coherent, and derive RUL from its first crossing of the dataset-specific EOL threshold.** Use censored batteries as partial trajectory evidence.
2. **Represent whole charge/discharge cycles with curve-shape, rate, thermal, and protocol features, then test which information adds value.** The current cycle table has several high-value raw measurements already; there is room to make better features from them.
3. **Make the point prediction and its uncertainty a single, calibrated decision product.** Keep survival ranking, point RUL error, calibration, and censoring metrics distinct.

An implementable research direction is **Censor-aware, Physics-Consistent Degradation Trajectory (CPDT)**: a compact model predicts latent capacity/health over future cycles, has a monotonic degradation-rate parameterization with a measurement-noise model, and is trained jointly with event/censor likelihood. RUL is the distribution of threshold-crossing cycle, not an unconstrained scalar regression output. A small curve encoder or engineered curve summaries can feed the trajectory model. Split-conformal intervals can be added only after cross-fitted calibration, with limitations clearly stated.

This direction is a **proposed combination and evaluation contribution**, not an established novel architecture. Physics-informed battery RUL, curve features, censored survival, and conformal prediction already exist in the literature. The paper-worthy claim would need to be the specific learning objective, use of all partial-life records, threshold-consistent trajectory-to-RUL prediction, and a rigorous same-data ablation—not just the framework name.

## 2. Existing BatteryMind architecture and RUL pipeline audit

### 2.1 Data and targets

**Repository finding:** the project keeps multiple analyses separate:

| Cohort | Scope | RUL/EOL definition | What it supports |
|---|---|---|---|
| NASA Ames | B0005, B0006, B0007, B0018 | Source/project threshold is 70% of 2 Ah = 1.4 Ah | Small per-cell RUL demonstration; only three uncensored batteries in the current core set |
| MATR raw extraction | 140 source rows across three MATLAB v7.3/HDF5 files | Raw extraction labels and canonical paper cohort are not interchangeable | Extraction/integrity audit; keep separate from published-cohort results |
| MATR published-124 | 124 canonical cells reconstructed by the authors' selection/continuation rules; 99,198 valid measured cycle rows | First valid discharge capacity below 0.88 Ah (80% of 1.1 Ah); cycle-1 zero placeholder ignored | Main MATR comparison; 43 observed events, 81 right-censored cells |
| Mendeley | Supplementary industrial LFP pack | Single pack / derived cycle life | Not independent multi-cell RUL evidence in the final technical report |

The canonical population and label details are recorded in [`matr_integrity_audit.md`](matr_integrity_audit.md). The RUL label is `eol_cycle - cycle_index`; observed EOL is a threshold crossing, and cells with no observed crossing are right-censored at their last observation. NASA's 70% threshold and MATR's 80% threshold must remain separate.

### 2.2 Features and models

The cycle feature tables include cycle index; charge/discharge voltage, current and temperature summaries; source duration/time; charge and discharge capacities; internal resistance; capacity lags and slopes; Q(V) capacity samples at voltage landmarks; and protocol metadata. The RUL baseline feature list is defined in [`phase2_pipeline.py`](../../src/phase2_pipeline.py) and includes current/past cycle index, capacity and capacity trends, voltage/current/temperature summaries, internal resistance and charge time. The physics/protocol hybrid in [`train_matr_physics_hybrid.py`](../../scripts/train_matr_physics_hybrid.py) adds policy descriptors and early-window Q(V) level, variation, slope and curve-change features.

The existing model families include linear/Ridge, Random Forest, Extra Trees, CatBoost, XGBoost, an XGBoost accelerated-failure-time (AFT) survival model, a Ridge/CatBoost point head at fixed landmarks, and CNN-LSTM/DeepSurv. DeepSurv outputs relative log-risk; it does **not** directly output cycle RUL. The API correctly labels this risk output separately in its model metadata and prediction response.

### 2.3 Evaluation and current scores

| Evaluation | Repository score | Interpretation |
|---|---:|---|
| Published-124 standard MATR point RUL, best stored model | Random Forest MAE 11.88 cycles, RMSE 29.94, R² 0.633 | Cycle-wise predictions on completed-life cells; 43 event cells; use the exact cutoff/population from its metric row when comparing |
| Hybrid point RUL at 100 cycles | Ridge MAE 32.23, RMSE 51.60, R² 0.538 | Against the stored 100-cycle CatBoost MAE 36.73, RMSE 63.34, R² 0.304, this same-43-cell OOF comparison is a 12.2% lower MAE; it is not a universal hybrid win |
| Hybrid point RUL at 50 cycles | Ridge MAE 45.77; CatBoost MAE 40.64 | Neither beats the reported stored 50-cycle CatBoost MAE 35.86 |
| Hybrid point RUL at 150 cycles | Ridge MAE 28.04; CatBoost MAE 32.98 | 42 at-risk event cells; different eligible population from 100 cycles |
| Hybrid point RUL at 200 cycles | Ridge MAE 29.85; CatBoost MAE 31.18 | 42 event cells; no stable evidence of a general win |
| Hybrid point RUL at 400 cycles | Ridge MAE 22.23; CatBoost MAE 20.58 | 40 event cells; stored Random Forest reference is MAE 11.88, but compare only after matching cutoffs/population |
| Hybrid AFT, 50–400 landmarks | C-index 0.874–0.957 | Ranking metric uses censored data; it is not point RUL accuracy. AFT event-only median RUL MAE ranges from 34.56 to 194.78 cycles across landmarks and is poor at some early windows |
| CNN-LSTM / DeepSurv | Current model report, run summary and API metadata agree at pooled OOF C-index 0.7350 | Relative survival risk ranking, not RUL regression |

The precise comparisons and their limitations are in [`matr_physics_protocol_hybrid_report.md`](matr_physics_protocol_hybrid_report.md), [`matr_model_results.md`](matr_model_results.md), and [`baseline_comparison_report.md`](baseline_comparison_report.md). Do not copy a good score from one target, cutoff, or cohort into a different row. The current DeepSurv model report, its run summary and API metadata agree at 0.73498 (rounded to 0.7350), while the older [`PHASE2_MATR_PENDING.md`](../../PHASE2_MATR_PENDING.md) says 0.6781. Treat that pending-summary value as stale until reconciled to its source run; do not publish both as the current score.

### 2.4 Verified strengths and gaps

**Strengths:** cell identity is grouped in most MATR cross-validation; preprocessing is generally kept within folds; the published 124-cell population is reconciled against the authors' loader; censored cells enter the AFT objective; the API loads saved artifacts once and uses saved feature ordering; actual dataset samples and OOF evaluation are distinguished in API responses.

**Gaps confirmed in the current design:**

1. **Only 43 complete event outcomes drive point regression.** The 81 censored cells contribute to AFT, but not to ordinary point-regression MAE/RMSE training. Event-only scores can be selection-biased if failure propensity is related to the recorded conditions.
2. **No MATR batch-held-out event evaluation is possible within this cohort.** All 43 observed EOL cells come from the June 2017 batch; the May and April batches contribute censored cells. Cell GroupKFold tests unseen cells within the event-bearing batch, not transfer to a new batch.
3. **Ranking and cycle-error are not aligned yet.** AFT C-index is strong in-fold OOF ranking, but its fixed-time median remaining-cycle estimate is poorly calibrated at several landmarks. DeepSurv risk is also a ranking output. The POC needs a point-RUL distribution and threshold-crossing calibration.
4. **Some reported tables have different cohort scope.** The older 140-row extraction, canonical 124-cell cohort, and `MATR` baseline records must not be blended without checking their manifest, split, and target definition.
5. **The live demo is an all-cell final refit.** API responses appropriately warn that selecting a cell for live inference is not held-out evaluation; use stored OOF predictions for honest validation.
6. **Model version/metric provenance needs tightening.** At least the DeepSurv API metric differs from the final filtered report. Add cohort hash, target version, feature version and split manifest to model metadata.

**Not confirmed as a universal flaw:** current RUL predictors do not use the explicit target field `rul_cycles`, `cycle_life`, or future capacity in their listed feature schemas. The main obvious validation risk is not random row leakage in the canonical grouped CV, but the small cell/event count, censored-label handling across model families, and inability to establish transfer to held-out batches. Continue checking each training script's feature list and split manifest when models are changed.

## 3. RUL research landscape, 2021–2026

The field includes recurrent/attention models, Transformers and temporal fusion, temporal convolution, CNN–RNN hybrids, Gaussian-process and Bayesian approaches, semi-empirical/physics-based models, physics-informed neural networks, and survival analysis. The meaningful differences are often the input representation, target, censoring treatment, calibration, and split—not whether the backbone says Transformer or LSTM. Recent reviews emphasize the whole chain from test protocol and signals through degradation mechanism and deployment; they also note that dataset and validation choices complicate headline-score comparisons. [2026 review by Li et al.](https://doi.org/10.1016/j.jechem.2025.08.056), [2026 systematic mapping](https://www.sciencedirect.com/science/article/pii/S2095495626003426)

| Paper / publication | Verified content and method | Dataset / reported evidence | Limitations and BatteryMind relevance |
|---|---|---|---|
| **Severson et al., “Data-driven prediction of battery cycle life before capacity degradation,” Nature Energy, 2019.** [DOI](https://doi.org/10.1038/s41560-019-0356-8) | Foundational early-life prediction using fast-charge policy and early capacity/voltage curve variation features. | 124 LFP/graphite cells in the canonical study; source protocol and 80% EOL basis. | Supports Q(V) and protocol representations already used in BatteryMind. Scores from the study are not directly comparable to this repo's GroupKFold RUL-at-landmark task. |
| **Gasper et al., “Machine-Learning Assisted Identification of Accurate Battery Lifetime Models with Uncertainty,” Journal of The Electrochemical Society, 2022.** [DOI](https://doi.org/10.1149/1945-7111/ac86a8) | ML-assisted selection of reduced-order algebraic lifetime models; bootstrap uncertainty carried to system lifetime. | LFP/graphite aging data. Authors report about half the MAE of a human-expert model and reduce modeled 10-year relative-capacity uncertainty from 86% ± 5% to 88.5% ± 1.5% (their scenario, not BatteryMind's task). | Supports low-complexity interpretable degradation trajectories and uncertainty. It addresses capacity/lifetime-model identification rather than this exact fixed-landmark RUL target. |
| **Li et al., “Predicting Battery Lifetime Under Varying Usage Conditions from Early Aging Data,” Cell Reports Physical Science, 2024.** [DOI](https://doi.org/10.1016/j.xcrp.2024.101891) | Uses dV/dQ and dQ/dV early-life features and hierarchical Bayesian regression to model condition-level and cell-level effects. | 225 NMC/graphite cells with different use conditions; first 15% of observed aging gives 15.1% MAPE in-distribution; HBM gives 21.8% MAPE on OOD conditions. | Important evidence for curve-derived features and hierarchical effects, but it uses periodic full-depth reference tests and additional cells/conditions unlike the fixed MATR records. Its numerical scores cannot be ported to BatteryMind. |
| **Ma et al., “Accurate and efficient remaining useful life prediction of batteries enabled by physics-informed machine learning,” Journal of Energy Chemistry, 2024.** [DOI](https://doi.org/10.1016/j.jechem.2023.12.043) | Fits an ageing-correlated model to constant-current charge curves, then uses extracted parameters with a DNN; supports partial charging and multiple conditions. | NCA, NCM, and mixed NCA/NCM data; paper reports average RMSE 21.45 and 20.95 cycles for two comparison methods and MARE 5.71%, while the method is reported superior. | Shows that physics-informed curve parametrization can be more useful than stacking deep layers. The chemistry/protocol and split differ; values are not comparable to MATR. |
| **Chen, Wu & Li, “A cycle-aware and physics-informed framework for battery remaining useful life prediction,” Scientific Reports, 2025.** [DOI](https://doi.org/10.1038/s41598-025-28505-5) | Bat-T-GNN uses cycle-aware patches, a temporal graph/Transformer backbone, and a physics consistency loss. | NASA and CALCE benchmarks; authors report RMSE 0.024, MAE 0.011 in their table and a cycle-aware T-PATCHGNN RMSE improvement from 0.031 to 0.027 on CALCE. These scales/target details must be inspected before direct comparison. | Very large 48.3M parameter model; claims need careful scrutiny on small benchmark cell counts and split setup. Its central lesson—preserve full cycle semantics and constrain trajectory consistency—is relevant; reproducing its backbone is not the right first move for 43 events. |
| **Najera-Flores et al., “A physics-constrained Bayesian neural network for battery remaining useful life prediction,” Applied Mathematical Modelling, 2023.** [DOI](https://doi.org/10.1016/j.apm.2023.05.031) | Physics-constrained Bayesian neural RUL approach, combining physical constraints with predictive uncertainty. | Paper-specific battery benchmark; do not treat metrics as comparable without matching its exact splits and EOL. | Relevant conceptually for constrained uncertainty. A small-sample Bayesian or bootstrap trajectory model is a more appropriate scale for BatteryMind than a high-capacity BNN. |
| **“The challenge and opportunity of battery lifetime prediction from field data,” Joule, 2021.** [DOI](https://doi.org/10.1016/j.joule.2021.06.005) | Research perspective on field-data lifetime prediction and gaps between accelerated lab cycling and deployed use. | Review/perspective rather than a BatteryMind benchmark. | Supports careful claims: controlled-cycle data do not prove performance on field duty cycles. |
| **NASA PCoE Li-ion Battery Aging Data, public dataset page.** [NASA source](https://data.nasa.gov/dataset/li-ion-battery-aging-datasets) | Run-to-failure data includes current, voltage, temperature, cycle time, capacity and impedance diagnostics under varying loads/temperatures. NASA records use dataset-specific EOL definitions. | BatteryMind has B0005/B0006/B0007/B0018; only three uncensored RUL batteries in the current core subset. | More channels than MATR, but too few independent cells to train a high-capacity cross-domain RUL model. Use as external stress/domain evaluation or carefully normalized transfer experiment, not as interchangeable pooled labels. |

**State of methods:** LSTM/GRU, attention, TFT, Transformers, TCNs, CNN-LSTM and graph/patch models have all been published for battery forecasting. On 124 cells with 43 EOL events, they are candidate baselines, not automatic upgrades. The current CNN-LSTM autoencoder's self-supervised reconstruction objective does not automatically transfer to the RUL head; test frozen versus fine-tuned representations against small tabular/curve baselines. Neural ODEs are possible for irregular continuous-time inputs, but the processed MATR sequence is largely cycle-indexed and a Neural ODE adds complexity without a clear irregular-time target. Gaussian processes, Bayesian regression, and ensembles are attractive mainly because they express uncertainty and regularize small-sample prediction.

## 4. Existing real-world systems: public evidence only

| System/source | Publicly documented approach | BatteryMind adaptation | What is not publicly established |
|---|---|---|---|
| **NREL BLAST-Lite / battery lifetime tools** | Reduced-order degradation models use chemistry and application inputs such as cycles/year, DoD and operating conditions; models can be tuned to measured health. NREL documents degradation model selection/uncertainty work and commercial-cell adaptations. [NREL 2024 report](https://www.nrel.gov/docs/fy25osti/91880.pdf), [Gasper et al.](https://doi.org/10.1149/1945-7111/ac86a8) | Add a compact rate-law/trajectory baseline beside ML; expose chemistry/protocol applicability and scenario assumptions. | This is not a claim that NREL uses BatteryMind-like cell-level cycle RUL inference. |
| **Bosch Battery in the Cloud aging prediction** | Bosch publicly states it uses connected-vehicle usage data and hybrid AI plus electrochemical battery models for condition/lifetime prediction, continuously updated in its cloud. [Bosch aging prediction](https://www.bosch-mobility.com/en/solutions/software/battery-in-the-cloud/aging-prediction/), [lifetime monitoring](https://www.bosch-mobility.com/en/solutions/software-and-services/battery-in-the-cloud/lifetime-monitoring-and-anomaly-detection/) | Mirror the operational pattern: update health from new cycle evidence, identify stressors, communicate uncertainty and actionability. | Bosch does not publicly disclose the exact proprietary estimator, features, calibration, or model architecture. Product performance claims are not independent benchmark evidence. |
| **Siemens Senseye** | Public product material describes industrial asset health, AI/domain expertise, risk and RUL workflows, plus condition/context data and enterprise maintenance workflows. [Siemens Senseye](https://www.siemens.com/en-us/products/industrial-digitalization-services/senseye-predictive-maintenance/), [developer data model](https://developer.siemens.com/senseye/machine/index.html) | Adopt workflow discipline: asset/cell identity, data quality, trends, risk, maintenance context, monitoring and human review. | It is a general industrial maintenance platform; no public proof of battery electrochemical model or its battery-specific scoring. |
| **Tesla / OEM BMSs** | Public user/service interfaces expose battery state and diagnostic/service information, but OEM-specific lifetime estimators and algorithms are not publicly documented enough to attribute a particular model. | Keep BatteryMind claims at the level of measurable input/output and validation; do not claim parity with OEM BMS algorithms. | Tesla's internal cell-level RUL algorithm, predictors and uncertainty calibration are proprietary/not established by sources used here. |
| **NASA Ames PCoE** | Public run-to-failure experimental data and prognostics benchmarks provide cycle measurements and EOL tasks. [NASA dataset](https://data.nasa.gov/dataset/li-ion-battery-aging-datasets) | Use it to assess domain shift separately and benchmark remaining-life evaluation with explicit NASA EOL. | A lab benchmark is not fleet/vehicle field validation. |

Across these examples, public evidence points toward repeated health updates, degradation trajectory models, explicit use-context, uncertainty/risk communication, and integration into maintenance workflows. It does not support assertions about undisclosed Tesla, Bosch, or Siemens internal algorithms.

## 5. Three most important bottlenecks

1. **Event scarcity and censoring mismatch.** 43 event cells are too few for ambitious supervised deep nets; point regression discards the 81 censored outcomes, while survival models retain them but currently produce weak point-RUL calibration.
2. **Validation scope and target comparability.** All canonical MATR events come from one batch; the model cannot be validated on a separate event-bearing MATR batch using present labels. Reported scores span different cohorts, cutoffs, and landmarks. C-index alone does not certify cycle-error accuracy.
3. **Representation and prediction mechanism.** Current engineered statistics and Q(V) values are useful but aggregate rich curves and stage-dependent changes. Direct RUL heads can be non-smooth or physically implausible; a health trajectory with threshold crossing is a better match to how the label is defined.

## 6. Eight improvement proposals

Expected benefits below are **hypotheses**, not promised gains. Every experiment should use nested cell grouping and compare to current scores on identical held-out cells.

| # / proposal | Problem, prior work and gap | Method and available data | Complexity / compute | Expected benefit, limitation, research value |
|---|---|---|---|---|
| **1. Cohort- and target-locked RUL evaluation** | Current artifacts include 140-row and canonical 124-cell analyses; cutoff/landmark metrics differ. Reviews note weak comparability across splits. | Build one manifest-driven evaluation registry: cohort hash, target/EOL rule, feature version, landmark, eligible cells, fold IDs; recompute baselines on identical rows and paired predictions. | Low; CPU; no new model. | Eliminates false gains and catches leakage/scope mismatch. No direct accuracy gain; essential science and publishability. |
| **2. Cycle-curve morphology and stress features** | Scalar statistics discard curve signatures. Severson and later early-life work use Q(V), dQ/dV, dV/dQ and charge behavior. | From existing raw waveforms/Q(V): robustly smooth/align complete cycle traces; extract IC/DV peak position/height/area, selected voltage-window curve differences, time/coulombs in protocol/SOC bands, temperature-at-band, charge/discharge efficiency and IR growth. Compute only for cycles observed by the landmark. | Medium; CPU feature generation; modest inference. | Hypothesis: more degradation signal at early landmarks than an SOC scalar. Peak extraction can be noise-sensitive; feature selection must be nested in cell folds. Novelty only if a new interpretable representation/objective is validated. |
| **3. Monotone latent health trajectory to threshold crossing** | Direct scalar RUL can violate physical direction; present AFT point medians are weak at early landmarks. | Predict latent capacity/health trajectory with positive degradation rate and an observation-noise model; convert each posterior/ensemble trajectory to first crossing of 0.88 Ah (MATR) or 1.4 Ah (NASA). Use all observed cycle histories, including censored prefixes. | Medium; compact spline/state-space or small MLP, CPU/GPU trivial. | Hypothesis: smoother, threshold-consistent extrapolations and use of censored trajectories. Monotonicity is a prior; real measured capacity can rebound/noise. Avoid forcing observed capacity monotonically downward; constrain latent trend and model noise. |
| **4. Joint trajectory + discrete-time survival objective** | Point losses omit censored cells; AFT uses them but point output is miscalibrated. | Shared cycle representation predicts health mean and discrete hazard `h_k`; loss combines robust capacity likelihood with `-δ log h_T -(1−δ) log S_T`, plus a weak latent monotonicity penalty. Train with 124 cells and cell-grouped folds. | Medium; 1D TCN/GRU or tabular trajectory model. | Hypothesis: transfer information from censored data to both trajectory and event risk. Small events make hazard flexible models unstable; use few knots/bins and shrinkage. Strong methodological contribution if ablation proves joint loss helps. |
| **5. Hierarchical condition/cell effects and partial pooling** | Cells share protocols; protocol-specific effects can masquerade as cell effects, and ordinary pooled regression extrapolates poorly. | Hierarchical regression/state-space: global degradation function plus shrinkage random intercept/slope for charging policy or policy cluster; at inference, estimate cell-specific state from early cycles and integrate policy effects. Use existing policy metadata and batch IDs. | Medium; Bayesian linear/Gaussian or mixed effects, low compute. | Hypothesis: better within-protocol holdout and calibrated uncertainty. With 43 events, do not fit many random effects; validate leave-policy-group-out and holdout policies are sufficiently represented. |
| **6. Self-supervised curve representation with prognostic auxiliary tasks** | Existing autoencoder reconstructs curves; reconstruction can learn nuisance variance instead of lifetime signal. | Pretrain using masked cycle-segment reconstruction/contrastive same-cell neighboring cycles on available waveform tensors; fine-tune with censor-aware health trajectory and auxiliary next-cycle Q(V)/capacity trend tasks. Compare frozen vs fine-tuned encoders to engineered curve baseline. | High; GPU used but 124 cells only; tightly regularize. | Hypothesis: regularized low-dimensional curve features; no guaranteed generalization. Unsupervised pretraining cannot create independent cell diversity; leakage-free folds require pretraining inside each training fold for supervised comparison. |
| **7. Cross-domain transfer with feature/target alignment** | NASA/MATR transfer presently degrades severely; domains differ in chemistry, EOL, protocol, units and sample size. | First normalize target semantics (health fraction and threshold-conditioned life), select genuinely shared features, fit transformations on source train only; then compare source-only, target-only, linear calibration on training cells, CORAL/feature alignment, and leave-domain-out evaluation. Do not tune on external test labels. | Medium; CPU. | Hypothesis: some shared degradation representation may transfer; severe chemistry/protocol shift may defeat it. Limited independent NASA events prevent reliable RUL adaptation; treat as exploratory and never claim chemistry causality. |
| **8. Cross-fitted conformal intervals and abstention** | Point estimates hide large cell uncertainty; current conformal experiment has small calibration groups. | Generate out-of-fold predictions by cell; calibrate absolute residual quantiles or locally scaled residuals by landmark (and maybe stage); report coverage/width on held-out cells; widen/abstain when feature shift or extrapolation diagnostics are high. | Low–medium; inference negligible. | Hypothesis: safer user-facing decisions, not lower MAE. 43 events mean coarse intervals; exchangeability fails under batch/protocol shift, so conformal coverage is not guaranteed OOD. |

## 7. Ranking of proposals

Scores are engineering judgment (1–5), not empirical results; weighted for feasibility and performance relevance under the no-new-data constraint.

| Rank | Direction | Novelty potential | Feasibility | Expected RUL value | Reliability | Recommendation |
|---:|---|---:|---:|---:|---:|---|
| 1 | Joint censor-aware monotone health trajectory and threshold-crossing RUL | 4 | 4 | 5 | 5 | Build first after metric/target lock |
| 2 | Better cycle-curve representation and stage-aware stress features | 3 | 5 | 4 | 4 | Run nested feature ablations against Q(V) baseline |
| 3 | Cross-fitted uncertainty and selective prediction | 3 | 4 | 2 (accuracy) / 5 (trust) | 5 | Deliver alongside any model with honest limits |
| 4 | Hierarchical protocol/cell partial pooling | 4 | 3 | 4 | 4 | Test leave-policy-group-out |
| 5 | SSL curve encoder with prognostic auxiliary losses | 3 | 2 | 3 | 3 | Only after compact baselines; fold-local pretraining |
| 6 | Domain adaptation | 3 | 2 | 2 | 2 | Research only; domains poorly matched |
| 7 | Standalone SOC-derived scalar | 1 | 5 | 1 | 2 | Do not prioritize; prior ablation worsened score |
| 8 | Bigger Transformer/graph/Neural ODE backbone | 1 | 2 | 1 | 1 | Do not pursue without evidence and event count |

## 8. Top three technical approaches

### Approach A — Censor-aware monotone health-trajectory model

**Input:** per-cell observed cycle sequence through landmark `L`, each cycle represented by capacity/SoH, Q(V)/curve features, voltage/current/temperature summaries, duration, resistance, and policy descriptors. Exclude all values after `L`; do not include `cycle_life`, `eol_cycle`, future capacity, `rul_cycles`, or any feature computed using a complete life.

**Output:** distribution over future health/capacity and threshold-crossing cycle; RUL is `T_EOL − L` in cycles. For a right-censored battery, use its last measured cycle as a survival lower bound.

Define a latent degradation state `z_i` and positive per-cycle fade rate `r_i = softplus(g_θ(z_i, x_i, p_cell))`. A simple monotone latent health trajectory is:

```text
H_i = H_0 − Σ[j=1..i] r_j
Q_i^latent = Q_nominal × H_i
Q_i^observed ~ StudentT(ν, Q_i^latent, σ_i)
T_EOL = min{i : Q_i^latent < Q_EOL}
```

Here `p_cell` is a low-dimensional protocol effect with shrinkage. Capacity observations may fluctuate, so monotonicity applies to latent health, not to raw measurements. Fit a spline/low-rank rate curve or small recurrent model; avoid a high-capacity transformer at this sample size.

One objective is:

```text
L = λ_Q Σ_i m_i · ρ((Q_i − Q̂_i)/σ_i)
  + λ_surv [−δ log f(T_obs) − (1−δ) log S(T_obs)]
  + λ_smooth Σ_i (r[i+1] − r[i])²
  + λ_policy ||u_policy||²
```

`m_i` masks valid measurements, `ρ` is Huber or Student-t negative log likelihood, `δ=1` marks observed EOL and `δ=0` censoring. Prefer the survival likelihood induced by threshold-crossing trajectories rather than independently fitting an arbitrary survival head. Evaluate whether the model can optimize with censored observed sequences; if the exact likelihood is numerically difficult, discretize future cycles and use a piecewise hazard with a monotone health head.

**Training:** use all 124 cells for observed prefix/censor trajectory likelihood. Use only training fold cells to fit normalization, policy coding, feature selection and hyperparameters. For observed-event point MAE, score only held-out event cells and state the complete-case selection limitation. For all-cell metrics use survival scoring (C-index, time-dependent Brier, calibration) with correct censoring treatment.

**Inference:** predict future health distribution; sample or approximate trajectories; find the first threshold crossing for each draw; report median and interval. If threshold is not crossed in the forecast horizon or the cell is outside training support, return a bounded “insufficient evidence” result rather than a large arbitrary RUL.

**Integration:** retain existing point models as benchmarks and fallback. Add a model ID/metadata version and an API response carrying point estimate, interval, trajectory, EOL threshold, landmark, cohort/target definition, and evidence status. Do not relabel DeepSurv risk as RUL.

**Compute:** small CPU/GPU model; fits on current hardware. The hard problem is inference/statistics, not GPU capacity.

### Approach B — Cycle-aware degradation signature encoder

Use a physically complete cycle as the token, not arbitrary equal-length time chunks. Construct two views for each cycle:

1. **Curve view:** aligned voltage-capacity curve samples and smoothed dQ/dV or dV/dQ summaries, with a missingness mask and the original sampling/time-density descriptors.
2. **Operating view:** charge/discharge rates and durations, temperature, resistance, capacity, protocol and estimated stress summaries.

Encode curve view with a compact 1D CNN or functional PCA basis; encode cycle-to-cycle sequence with a small TCN/GRU or a regularized spline. A stage-aware gate can weight signals by latent degradation stage:

```text
α[k,s] = softmax_s(a_sᵀ h_k + b_s)
u_k = Σ_s α[k,s] · φ_s(x_k)
```

The gate is interpretable as model weighting, not proof of electrochemical mechanism. Auxiliary targets available from the current data can include next-cycle capacity (one-step), Q(V) curve reconstruction, and change in capacity/IR over the next short horizon. These targets must be built within each training fold and stop at landmark `L`; next-cycle auxiliary training is permitted only on training histories.

**Loss:** prognostic survival/trajectory loss from Approach A plus fold-local auxiliary losses:

```text
L_total = L_RUL/trajectory + λ_next L_next-capacity + λ_curve L_curve + λ_reg ||θ||²
```

**Validation:** compare engineered features only, curve encoder only, sequence model only, and combination. Run 50/100/150/200/400-cycle landmarks. Keep equal cells and OOF fold assignments for paired comparisons. A representation is useful only if it improves held-out cell error or reliability—not merely training reconstruction loss.

**Limit:** 124 batteries means the encoder can memorize curve/sample-specific patterns. Pretraining on all cells before CV leaks held-out-cell distribution into the representation; for honest OOF estimates, pretrain inside each fold or label an all-data pretraining result as transductive/unseen-cell-unlabeled exposure.

### Approach C — Hierarchical uncertainty + cross-fitted conformal prediction

BatteryMind must not only provide a RUL point estimate; it should communicate whether its estimate is precise enough for a decision. For each cell-grouped outer fold, fit the model on training cells and save predictions on held-out cells. Use a separate calibration fold/group or cross-conformal approach to compute residual quantiles at a given observation landmark:

```text
e_i = |RUL_i − RUL̂_i|
q_{1−α} = empirical_quantile(e_i, ceil((n_cal+1)(1−α))/n_cal)
interval = [max(0, RUL̂ − q), RUL̂ + q]
```

Use locally scaled intervals only if scale is trained on training-fold cells. Report empirical coverage, median width, interval score, and calibration-set cell count. Calibration must be grouped by cell; cycle rows are not independent calibration samples. Given only 43 events, 90/95% quantiles will be coarse. OOD protocol/batch shift breaks ordinary exchangeability guarantees. Couple intervals to a transparent action gate: `predict` only when data quality and support checks pass; otherwise flag/verify/abstain.

**Integration:** leave API inference output non-calibrated until the artifact has calibration metadata and tests; require same target and landmark. The current API correctly warns that its final model refit is not a held-out evaluation; keep that warning.

## 9. Distinctive proposed framework: CPDT-RUL

**Name:** **CPDT-RUL — Censor-aware Physics-consistent Degradation Trajectories for RUL**.

**Central hypothesis (to test):** a compact model that learns an uncertainty-aware latent capacity trajectory, uses event/censor information directly, and derives RUL from the correct EOL crossing will generalize better and be more physically coherent than a separate direct point regressor, especially at early landmarks.

**Core contributions proposed:**

1. A threshold-aligned trajectory-to-RUL objective: RUL is induced by when predicted latent capacity reaches the source EOL threshold.
2. Joint use of complete and censored cells via trajectory likelihood and survival terms.
3. Cycle-level protocol/curve representations with stage-aware weighting, with every input constrained to the observation landmark.
4. Cross-fitted uncertainty and an explicit low-evidence abstention state.
5. A leakage-audited comparison on canonical MATR, NASA and supplementary datasets kept as distinct domains.

```mermaid
flowchart LR
  A[Observed cycles up to landmark L] --> B[Cycle curve and operating feature views]
  B --> C[Compact shared temporal encoder]
  C --> D[Latent health and positive fade-rate trajectory]
  D --> E[Threshold crossing distribution at dataset EOL]
  E --> F[Median RUL and calibrated interval]
  C --> G[Event/censor survival likelihood]
  D --> H[Health-curve measurement likelihood]
  F --> I{Data support and quality}
  I -->|adequate| J[PREDICT with range]
  I -->|weak or shifted| K[VERIFY / ABSTAIN]
```

**Mathematical core:** for observed capacity curve `Q_{c,t}`, nominal capacity `Q_nom`, threshold ratio `η_d` and cell `c`, define `Q_EOL=η_d Q_nom` (MATR 0.8, NASA 0.7 under the current project definitions). Let latent capacity be `μ_{c,t}` and observation model be robust `p(Q_{c,t}|μ_{c,t},σ_{c,t})`. A monotone latent degradation process can be `μ_{c,t+1}=μ_{c,t}−softplus(f_θ(h_{c,t},p_c))`; allow change-points with a small regime mixture or piecewise rate. Define `T_c=min{t:μ_{c,t}<Q_EOL}`. For an event use `−log p(T_c)`; for censoring at `C_c`, use `−log P(T_c>C_c)`. Jointly optimize observed capacity likelihood and event/censor likelihood. Add a modest smoothness prior but do not force a single degradation rate or guarantee shape that contradicts actual capacity knees.

**Data flow:** existing validated MATR loader → canonical 124 manifest → per-cycle Q(V)/sensor/protocol features → grouped train-only preprocessing → trajectory/survival training → first threshold crossing distribution → group-wise calibration → API and dashboard response.

**Difference from prior art:** individual elements are established. The potential research contribution is the explicit end-to-end alignment of censored health-trajectory learning with source-specific EOL threshold crossing, combined with a small-sample cell-wise validation protocol and calibrated selective output. The name itself is not novelty. A publishable result requires positive, repeated, paired OOF gains or materially better calibrated trajectory/interval behavior on existing held-out cells; no such improvement is established yet.

## 10. Experimental design

### 10.1 Leakage-safe protocol

1. Freeze cohort manifests: `matr_published124`, original 140-row extraction, NASA, Mendeley. Store SHA-256 of input tables, label specification and feature schema.
2. Use nested `GroupKFold` by canonical cell ID for all supervised feature selection, imputation, normalization, calibration and hyperparameter selection. Ensure continuation segments are already merged before group creation.
3. Outer test cell histories are only used up to each prediction landmark. Never use full-life capacity, terminal cycle count, future EOL, post-landmark measurements, or scaler statistics from test cells.
4. Keep same outer folds and exact test cells for every baseline and ablation. Save per-cell predictions and fold IDs.
5. Use early landmarks 50/100/150/200 and later 400 only where adequate cycles are available. Compare target-at-landmark RUL `T_EOL-L`, not total lifetime `T_EOL`, unless explicitly evaluating early-life total-life prediction.
6. Since no observed MATR event exists outside June 2017, report that current data cannot support held-out MATR batch event validation. Use leave-policy-group-out within June as a tougher stress test if policy support permits, but do not call it cross-batch validation. NASA-to-MATR is a separate cross-domain study with different chemistry, threshold and sensor/test domain; never imply causal chemistry isolation.

### 10.2 Baselines and metrics

Compare: constant/median remaining life; cycle-index/last-capacity linear trend extrapolation; current Ridge/RF/ExtraTrees/CatBoost/XGBoost; current AFT; DeepSurv ranking only; trajectory-only; survival-only; joint trajectory+survival; curve features and SSL variants.

For observed-event point prediction: MAE, RMSE, R², and MAPE only with a declared small-target safeguard. Report n cells and event count at each landmark. Do not treat cycle rows as independent sample count. For censored population: Harrell C-index, time-dependent Brier/integrated Brier if censoring assumptions permit, calibration by risk/time, and observed-versus-predicted survival. For intervals: coverage, width, interval score, calibration count and OOD breakdown. For point trajectories: capacity MAE/RMSE over future horizons, monotonicity violations of latent trajectory, crossing-cycle error, and failure-to-cross rate.

NASA's NASA-style asymmetric score can be shown as a supplementary metric only when using the NASA target definition and exact scoring convention; do not apply it as though MATR EOL were 70% capacity.

### 10.3 Ablations and statistics

- Baseline feature set.
- Add protocol metadata only.
- Add Q(V)/IC/DV morphology only.
- Add SOC-normalized bands only (separate feature hypothesis; earlier 100-cycle normalized-Q(V) ablation worsened Ridge MAE 32.23→33.55 and R² 0.538→0.480).
- Add trajectory monotonic prior only.
- Add survival likelihood only.
- Add joint objective.
- Add stage gate/representation only.
- Add conformal calibration only (no expected MAE effect).

Use at least 5 seeds for stochastic models, but not as extra independent cells. Calculate paired per-cell error deltas and bootstrap confidence intervals by cell; small n means intervals will be wide. A permutation/sign test across paired cell errors may be reported as exploratory. Correct for testing many feature/model variants, or reserve an inner grouped validation for selection. Report negative and null results.

### 10.4 Stopping / success criteria

Do not define success as “beats a published metric.” Require at least one of:

- Lower paired OOF MAE/RMSE than the strongest matching baseline with uncertainty around the paired gain not dominated by zero, repeated across seeds; or
- Similar point error but materially better calibration/coverage and fewer severe underestimates; or
- Better early-landmark trajectory/crossing behavior with no degradation at later landmarks.

If no criterion is met, retain the baseline and report the new method as an evaluated negative/neutral result.

## 11. Deployment feasibility and communication

The FastAPI service in [`api/main.py`](../../api/main.py) loads saved models at application startup, exposes health/model/dataset/sample/predict/evaluate/sensor endpoints, and responds with dataset-backed inputs. Tabular models use the saved model feature order; sequence models require selected MATR cells. Keep model loading out of request handlers.

For RUL users, display:

- **Estimated remaining cycles** and **estimated crossing range**, with the interval’s measured calibration coverage and calibration set size.
- **EOL definition:** for example “MATR: first measured discharge below 0.88 Ah (80% of 1.1 Ah nominal).”
- **Observation point:** “based on measurements through cycle 100.”
- **Evidence status:** adequate / verify / abstain, plus missingness and domain-shift checks.
- **Trend plot:** measured capacity through the landmark, predicted median trajectory, interval band, threshold line and crossing point.
- **Known scope:** offline cell cycling; model is not a validated automotive BMS safety controller.

Inference latency for engineered features and a small trajectory model should be low and run comfortably on CPU. The existing GPU is valuable for training experiments, but deploying an RTX-class GPU is not necessary for the current tabular inference API. Monitor input schema/version, missingness, feature-distribution shift, interval coverage against newly adjudicated outcomes when they become available, and prediction drift. With the no-new-data constraint, production adaptation can update per-cell latent state from incoming unlabeled measurements, but it cannot honestly recalibrate supervised RUL accuracy without observed outcomes.

## 12. Implementation roadmap (existing resources only)

### Phase 0 — Lock the evidence (1–2 engineering days)

- Reconcile API/model metrics against canonical cohort artifacts (especially DeepSurv C-index provenance).
- Freeze manifest and compute hashes; state EOL and label semantics per dataset.
- Recompute strongest point baseline at the exact same landmarks and event population used for each proposed model.
- Produce one per-cell OOF table with model version, fold, cutoff and target.

### Phase 1 — Feature value (2–4 days)

- Add deterministic curve extraction from existing raw `V`, `I`, `t`, `Qdlin`, `discharge_dQdV`, `T`, and summary features; preserve raw trace quality/missingness indicators.
- Fit smoothing, voltage windows, peak/feature selection, and any scaling inside grouped training folds.
- Test Q(V), dQ/dV, charge-duration bands, temperature/rate features, protocol interactions; record paired cell deltas.
- Do not prioritize the tested generic SOC-normalized Q(V) feature absent a better ablation.

### Phase 2 — CPDT-RUL prototype (3–7 days)

- Implement a low-rank/spline monotone latent-health baseline and its observation likelihood.
- Add survival threshold-crossing likelihood for censored cells; first establish numerical correctness on synthetic unit examples, then run grouped MATR CV.
- Add a simple capacity trend extrapolator and current AFT as competing baselines.
- Compare point errors, survival calibration, threshold-crossing errors, and trajectory plausibility.

### Phase 3 — Reliability and application integration (2–4 days)

- Cross-fit calibration by cell and landmark; report coverage and width with calibration group counts.
- Add RUL interval, threshold, landmark, support and abstention metadata to FastAPI response schemas.
- Ensure front end charts show trajectory and interval and that event/censored status is explicit.
- Reconcile API metrics to the exact cohort/fold artifact; expose offline-vs-live-refit warning.

### Phase 4 — Optional SSL/transfer only if needed

- If Phase 1/2 leaves a clear representation gap, compare fold-local masked-cycle pretraining versus engineered curves.
- Use NASA/Mendeley for domain stress tests only after aligning physically comparable features and keeping target/EOL domains separate.
- Do not train a large graph/Transformer/Neural ODE unless a specific validation gap and measurable hypothesis justify it.

## 13. Potential paper contribution

**Draft research claim (conditional):** “A censor-aware monotone degradation-trajectory method that converts battery health forecasts into source-threshold-specific RUL distributions, evaluated under cell-grouped and policy-held-out validation.”

Strong paper contents would include: transparent 124-cell canonical reconstruction; benchmarked RUL-at-landmark baselines; full OOF predictions and split manifests; censored likelihood using 81 cells; feature/physics ablations; paired cell-level intervals; prediction-interval coverage; per-protocol stress analysis; and a reproducible inference artifact. A paper should state that event outcomes come from one MATR batch and thus cannot claim held-out-batch transfer. Novelty and publication suitability remain contingent on achieving a nontrivial empirical finding and comparing against the nearest prior methods.

## 14. Risks and limitations

- A small number of observed events means unstable tail estimates and wide uncertainty intervals.
- The right-censoring mechanism may be informative; ordinary survival likelihood assumes censoring is conditionally non-informative. Test sensitivity and document this.
- A monotonic latent health assumption is plausible for degradation but can hide reversible measurement conditions; use observation noise and avoid enforcing raw sensor monotonicity.
- Threshold crossing at 80% (MATR) versus 70% (NASA) creates different RUL tasks.
- Protocol, batch and event status are confounded in MATR; no model can establish cross-batch event generalization from current labels alone.
- NASA/Mendeley chemistry, instrumentation, protocol, and target differences can cause domain shift; unsupervised alignment does not prove generalization.
- Feature engineering can overfit the 43 event cells through repeated model/feature selection; nested evaluation is mandatory.
- Literature metrics reported in cycles, normalized units, percentages, or capacity RMSE cannot be directly compared without matching task and split.
- Conformal guarantees rely on exchangeability; they do not automatically extend to a held-out domain.
- No currently available raw data provides real sensor fault labels. This affects sensor-trust validation, not the fundamental RUL target, but is a boundary on product claims.

## 15. References

1. Severson, K. A. et al. (2019). “Data-driven prediction of battery cycle life before capacity degradation.” *Nature Energy* 4, 383–391. https://doi.org/10.1038/s41560-019-0356-8
2. Gasper, P. et al. (2022). “Machine-Learning Assisted Identification of Accurate Battery Lifetime Models with Uncertainty.” *Journal of The Electrochemical Society* 169, 080518. https://doi.org/10.1149/1945-7111/ac86a8
3. Li, T., Zhou, Z., Thelen, A., Howey, D. & Hu, C. (2024). “Predicting Battery Lifetime Under Varying Usage Conditions from Early Aging Data.” *Cell Reports Physical Science* 5, 101891. https://doi.org/10.1016/j.xcrp.2024.101891
4. Ma, L., Tian, J., Zhang, T., Guo, Q. & Hu, C. (2024). “Accurate and efficient remaining useful life prediction of batteries enabled by physics-informed machine learning.” *Journal of Energy Chemistry* 91, 512–521. https://doi.org/10.1016/j.jechem.2023.12.043
5. Chen, Y., Wu, Y. & Li, C. (2025). “A cycle-aware and physics-informed framework for battery remaining useful life prediction.” *Scientific Reports* 15, 45775. https://doi.org/10.1038/s41598-025-28505-5
6. Najera-Flores, D. A., Hu, Z., Chadha, M. & Todd, M. D. (2023). “A physics-constrained Bayesian neural network for battery remaining useful life prediction.” *Applied Mathematical Modelling* 122, 42–59. https://doi.org/10.1016/j.apm.2023.05.031
7. “The challenge and opportunity of battery lifetime prediction from field data.” (2021). *Joule*. https://doi.org/10.1016/j.joule.2021.06.005
8. Li, Y., Shi, H., Wang, S., Huang, Q., Liu, C., Nie, S., Jia, X. & Luo, T. (2026). “A comprehensive review of remaining useful life prediction methods for lithium-ion batteries: Models, trends, and engineering applications.” *Journal of Energy Chemistry* 112, 384–414. https://doi.org/10.1016/j.jechem.2025.08.056
9. NASA Ames PCoE. “Li-ion Battery Aging Datasets.” https://data.nasa.gov/dataset/li-ion-battery-aging-datasets
10. National Renewable Energy Laboratory. *Battery State of Health Estimator: Cooperative Research and Development Final Report* (2024). https://www.nrel.gov/docs/fy25osti/91880.pdf
11. Bosch Mobility. “Aging prediction / Battery in the Cloud.” https://www.bosch-mobility.com/en/solutions/software/battery-in-the-cloud/aging-prediction/
12. Siemens. “Senseye Predictive Maintenance.” https://www.siemens.com/en-us/products/industrial-digitalization-services/senseye-predictive-maintenance/

