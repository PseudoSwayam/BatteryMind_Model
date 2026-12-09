# CPDT-RUL: prior-art and novelty assessment

## Summary judgment

The current CPDT-RUL implementation is a useful engineering experiment, but **does not establish a novel research contribution**. Monotone degradation curves, threshold-crossing RUL, physics-guided trajectory prediction, early-life curve features, and uncertainty sampling all have substantial precedent. This implementation's distinct practical choice is to train a compact trajectory model jointly with a right-censor-aware event-time likelihood on the published MATR-124 cohort, while retaining noisy observations and generating an API-visible crossing trajectory. That formulation is not sufficiently differentiated or empirically superior to support a novelty claim at this point.

The first cell-wise OOF run is also not an accuracy improvement over the same-fold point baselines at the tested landmarks. Results and ablations must remain visible; architecture complexity is not a substitute for evidence.

## Closest relevant prior art

### Severson et al. (2019)

Kristen A. Severson, Peter M. Attia, Norman Jin, et al., “Data-driven prediction of battery cycle life before capacity degradation,” *Nature Energy* 4, 383–391 (2019), [DOI 10.1038/s41560-019-0356-8](https://doi.org/10.1038/s41560-019-0356-8). The paper introduced the 124-cell LFP/graphite fast-charge cohort and showed that early discharge-voltage curve features support lifetime prediction. BatteryMind uses that same canonical cohort and its existing Q(V) representations; this is not a new dataset or a new early-life lifetime task.

### Nicolae et al. (2025)

Constantin-Daniel Nicolae, Sara Sameer, Nathan Sun, and Karena Yan, “Optimizing Cycle Life Prediction of Lithium-ion Batteries via a Physics-Informed Model,” *Transactions on Machine Learning Research* (2025), [OpenReview publication](https://openreview.net/pdf/49ac868da3b815d078ed532ff9afc4f94eb4131e.pdf), [arXiv preprint](https://arxiv.org/abs/2404.17174). The paper fits a physics-motivated capacity-loss curve and predicts its parameters from early-cycle inputs so that an entire capacity trajectory and threshold-based lifetime can be recovered. It also standardizes discharge curves, uses Q(V) sagging features, and reports cycle-life prediction. Therefore “learn a degradation curve, then cross EOL” and curve-aware features cannot be claimed as BatteryMind's novelty. Their study also evaluates observed lifetimes and has a different evaluation setup; its reported scores are not directly comparable to BatteryMind's censored landmark RUL metrics.

### Wang et al. (2024)

Fujin Wang, Zhi Zhai, Zhibin Zhao, Yi Di, and Xuefeng Chen, “Physics-informed neural network for lithium-ion battery degradation stable modeling and prognosis,” *Nature Communications* 15, 4332 (2024), [DOI 10.1038/s41467-024-48779-z](https://doi.org/10.1038/s41467-024-48779-z). This work combines empirical degradation/state-space formulations with learned dynamics for SOH modelling and prognosis. It makes broad “first physics-informed degradation network” claims unsafe without a much narrower, careful comparison.

### El-Dalahmeh et al. (2023)

Mo'ath El-Dalahmeh, Maher Al-Greer, Ma'd El-Dalahmeh, and Imran Bashir, “Physics-based model informed smooth particle filter for remaining useful life prediction of lithium-ion battery,” *Measurement* 214, 112838 (2023), [DOI 10.1016/j.measurement.2023.112838](https://doi.org/10.1016/j.measurement.2023.112838). It combines a reduced-order electrochemical model with a particle-filter prognosis and threshold crossing. BatteryMind does not reproduce its electrochemical parameter estimation or filtering method.

### Dubarry and Anseán González (2022)

“Best practices for incremental capacity analysis,” *Frontiers in Energy Research* (2022), [DOI 10.3389/fenrg.2022.1023555](https://doi.org/10.3389/fenrg.2022.1023555). This reference emphasizes careful generation and interpretation of IC/DV curves. BatteryMind's current dQ/dV and dV/dQ values are derivatives of nine sparse Q(V) values at 0.2 V increments, not full-resolution electrochemical ICA/DVA diagnostics; claims must reflect that distinction.

## What this implementation changes

1. A compact model predicts a monotone latent capacity curve from a landmark-truncated representation.
2. It includes right-censored batteries in an event-time likelihood and future-trajectory observation loss.
3. It returns threshold-crossing distributions from dropout-sampled trajectories and abstains from presenting an RUL if most samples do not cross in the display horizon.
4. It exposes the results through the existing FastAPI and Model Playground.

These are engineering/formulation choices. A formal novelty contribution would require further differentiation (for example, a statistically justified joint censoring/trajectory objective with identified assumptions), strong ablations, calibration, and robust evaluation; those have not been demonstrated here.

## Empirical evidence currently available

See [`RUL_EXPERIMENTAL_RESULTS.md`](RUL_EXPERIMENTAL_RESULTS.md). The first OOF result under the canonical cohort and grouped-cell split was weaker than established tabular baselines at the early landmarks. It would be misleading to advertise an accuracy gain. The 124-cell cohort contains only 43 EOL events, all in the June 2017 batch; ordinary cell-wise folds do not demonstrate EOL generalization to other batches.

## Claim-safe description

Use: “BatteryMind implements an experimental censor-aware, monotone capacity-trajectory RUL model that complements existing tabular and survival baselines. It produces threshold-crossing estimates and uncalibrated trajectory samples; grouped validation currently does not show consistent gains over point regressors.”

Do not call the model a validated electrochemical digital twin, a field-ready BMS, or a state-of-the-art method based on the current evidence.
