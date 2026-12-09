# CPDT-RUL implementation architecture

## Scope

This implementation adds a censor-aware capacity-trajectory model for the audited MATR published-124 cohort. It preserves existing baseline artifacts and the existing FastAPI/React Model Playground. The current version is a compact landmark-conditioned MLP over measurements and trend summaries available up to a selected cycle. It is not an electrochemical simulator and does not claim a new degradation mechanism.

## Input and latent degradation law

For cell \(i\) at prediction landmark \(t_0\), the input vector \(x_{i,\le t_0}\) contains the valid landmark cycle summaries, sparse Q(V) curve samples and derivative summaries, protocol text parsed to numeric rate descriptors, and history-only capacity trend features. The data loader excludes label columns and constructs every summary after truncating the cell history at \(t_0\).

The encoder predicts positive coefficients using Softplus:

\[
a_i,b_i=\operatorname{softplus}(g_\theta(x_{i,\le t_0})),\qquad
\hat Q_i(t_0+\Delta)=\max\{0,Q_i(t_0)-Q_{nom}[a_i\sqrt{\Delta/100}+b_i\Delta/100]\}.
\]

The curve is monotone by construction. This constraint applies to the estimated latent mean only; measured capacity rows are not sorted, smoothed into a monotone sequence, or otherwise changed.

## Training objective

The observation term is a masked per-landmark Huber loss on future measured capacity (normalized by nominal capacity). Future cycles are labels only and are not input features. Every cell-landmark contributes the mean over its available future points so long cells do not dominate solely by record count.

The threshold-crossing time implied by the trajectory coefficients is treated as a Gaussian accelerated-failure-time location with a positive learned scale. Event cells contribute a Gaussian event density. Right-censored cells contribute the right-tail probability \(P(T>t_c)\); they are never assigned an exact RUL or treated as failures at their last observation.

\[
L=\lambda_Q L_{Huber}+\lambda_S L_{AFT}+\lambda_R\,E[a^2+b^2].
\]

The implementation logs separate trajectory, survival, and rate-regularization losses. The AFT normal approximation and objective weights are research choices requiring ablation; they are not established physical laws.

## Inference and uncertainty

At inference, the model solves the quadratic in \(u=\sqrt{\Delta/100}\) for the first crossing of the dataset threshold. MATR uses 0.88 Ah (80% of 1.1 Ah); NASA's existing models retain their 1.4 Ah EOL definition and are not silently routed to CPDT.

Monte Carlo dropout produces a sample of monotone future curves and crossing cycles. If fewer than 80% of sampled curves cross within the 2,000-cycle display horizon, the result has status `no_reliable_crossing_within_horizon` and no precise RUL is returned. The displayed P10–P90 spread is explicitly **uncalibrated**. The evidence gate uses the existing SensorTrust assessment and empirical training feature ranges; because interval calibration is unavailable, the current decision engine routes valid CPDT predictions to VERIFY rather than PREDICT.

## Pipeline and paths

- Model and loss: `src/cpdt_rul.py`
- MATR-124 dataset builder, grouped training, OOF evaluation and final refit: `scripts/train_cpdt_rul.py`
- Same-cell-fold point baselines: `scripts/compare_cpdt_baselines.py`
- Final inference artifact: `models/matr/cpdt_rul/cpdt_rul_final.pt`
- OOF predictions and metrics: `results/metrics/cpdt_rul/`
- FastAPI endpoint: `POST /api/cpdt/predict`; the model is also exposed through `POST /api/predict` with `model_id=matr_cpdt_rul`.
- Frontend: Model Playground CPDT selection and observed/predicted capacity chart.

## Current boundaries

The input encoder is not a GRU/TCN and does not learn directly from raw curve tensors. Its temporal representation consists of history-only slopes, variation statistics, and sparse Q(V)/dQ/dV/dV/dQ descriptors. The 9-point interpolated Q(V) curve is too sparse for claims about electrochemical peak mechanisms. Auxiliary masked reconstruction and next-cycle tasks have not been implemented. Calibration, time-dependent Brier score, landmark-specific conformal intervals, and NASA CPDT validation remain future work.
