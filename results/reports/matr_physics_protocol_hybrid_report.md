# MATR Physics-Protocol Hybrid Evaluation

## Model contribution

This model fuses early measured history with two explicit domain views:
fast-charge protocol descriptors parsed from source policy metadata and
discharge Q(V) curve changes relative to cycle 10. For online use, each
landmark row contains only measurements at or before that landmark. The SoH
branch deliberately excludes discharge capacity and capacity-derived features.
The lifetime branch uses XGBoost's censor-aware accelerated-failure-time
likelihood. All comparisons use held-out cells in five-fold GroupKFold.

## SoH result

- Population: 124 cells, 99,198 measured cycles.
- OOF MAE: **0.9076 percentage points**.
- OOF RMSE: **1.3847 percentage points**.
- OOF R²: **0.9022**.

## Censor-aware lifetime / dynamic RUL results

All observed EOL and censored cells that remain at risk at a landmark are used
in AFT training. C-index is the primary metric and includes both events and
censored records. MAE/RMSE/R² are additionally shown on the held-out observed
EOL cells only; these complete-case numbers are descriptive and selection
biased by censoring.

|   landmark_cycle |   n_cells_at_risk |   n_events_after_landmark |   n_censored_at_landmark |   harrell_c_index |   event_only_remaining_mae_cycles |   event_only_remaining_rmse_cycles |   event_only_remaining_r2 |   event_only_total_life_mae_cycles |   event_only_total_life_r2 |
|-----------------:|------------------:|--------------------------:|-------------------------:|------------------:|----------------------------------:|-----------------------------------:|--------------------------:|-----------------------------------:|---------------------------:|
|               50 |               124 |                        43 |                       81 |          0.88652  |                          100.566  |                           208.394  |                  -6.53651 |                           100.566  |                   -6.53651 |
|              100 |               124 |                        43 |                       81 |          0.873682 |                          194.775  |                           845.479  |                -123.052   |                           194.775  |                 -123.052   |
|              150 |               123 |                        42 |                       81 |          0.898089 |                           61.1022 |                            90.7428 |                  -1.4791  |                            61.1022 |                   -1.4791  |
|              200 |               123 |                        42 |                       81 |          0.898561 |                           73.933  |                           109.575  |                  -2.61484 |                            73.933  |                   -2.61484 |
|              400 |               121 |                        40 |                       81 |          0.957207 |                           34.5568 |                           117.782  |                  -5.70297 |                            34.5568 |                   -5.70297 |

## Comparison with previous baselines

| task                             |   landmark_cycle | baseline_model   |   baseline_mae |   baseline_rmse |   baseline_r2 | hybrid_model                       |   hybrid_mae |   hybrid_rmse |   hybrid_r2 |   mae_improvement_percent |   baseline_n_records |   hybrid_n_records | comparison_note                                                        |
|:---------------------------------|-----------------:|:-----------------|---------------:|----------------:|--------------:|:-----------------------------------|-------------:|--------------:|------------:|--------------------------:|---------------------:|-------------------:|:-----------------------------------------------------------------------|
| soh                              |              nan | XGBoost          |       0.844725 |         1.32121 |     0.910931  | PhysicsProtocolHistory_XGBoost     |     0.907555 |        1.3847 |  0.902166   |                  -7.43794 |                  nan |                nan | nan                                                                    |
| rul_event_only_point_metrics     |               50 | CatBoost         |      35.8572   |        58.9859  |     0.396195  | PhysicsProtocol_Ridge_PointHead    |    45.773    |       71.5594 |  0.111344   |                 -27.6536  |                   43 |                 43 | baseline and hybrid may have different at-risk counts at later cutoffs |
| rul_event_only_point_metrics     |               50 | CatBoost         |      35.8572   |        58.9859  |     0.396195  | PhysicsProtocol_Catboost_PointHead |    40.6414   |       76.0575 | -0.00388534 |                 -13.3425  |                   43 |                 43 | baseline and hybrid may have different at-risk counts at later cutoffs |
| rul_event_only_point_metrics     |              100 | CatBoost         |      36.7286   |        63.344   |     0.303676  | PhysicsProtocol_Ridge_PointHead    |    32.2342   |       51.5973 |  0.537986   |                  12.2368  |                   43 |                 43 | baseline and hybrid may have different at-risk counts at later cutoffs |
| rul_event_only_point_metrics     |              100 | CatBoost         |      36.7286   |        63.344   |     0.303676  | PhysicsProtocol_Catboost_PointHead |    41.6459   |       70.2857 |  0.142697   |                 -13.3884  |                   43 |                 43 | baseline and hybrid may have different at-risk counts at later cutoffs |
| rul_event_only_point_metrics     |              200 | CatBoost         |      32.5029   |        54.0147  |     0.420795  | PhysicsProtocol_Ridge_PointHead    |    29.8523   |       51.039  |  0.215716   |                   8.15492 |                   43 |                 42 | baseline and hybrid may have different at-risk counts at later cutoffs |
| rul_event_only_point_metrics     |              200 | CatBoost         |      32.5029   |        54.0147  |     0.420795  | PhysicsProtocol_Catboost_PointHead |    31.1777   |       52.0115 |  0.185542   |                   4.07731 |                   43 |                 42 | baseline and hybrid may have different at-risk counts at later cutoffs |
| rul_event_only_point_metrics     |              400 | RandomForest     |      11.8837   |        29.9438  |     0.632639  | PhysicsProtocol_Ridge_PointHead    |    22.2257   |       38.9593 |  0.266613   |                 -87.0266  |                   43 |                 40 | baseline and hybrid may have different at-risk counts at later cutoffs |
| rul_event_only_point_metrics     |              400 | RandomForest     |      11.8837   |        29.9438  |     0.632639  | PhysicsProtocol_Catboost_PointHead |    20.5821   |       40.2712 |  0.216387   |                 -73.1959  |                   43 |                 40 | baseline and hybrid may have different at-risk counts at later cutoffs |
| early_life_total_life_event_only |               50 | CatBoost         |      40.1405   |        72.9467  |     0.0765528 | PhysicsProtocol_Ridge_PointHead    |    45.773    |       71.5594 |  0.111344   |                 -14.0319  |                  nan |                 43 | same complete-event population; grouped cell CV                        |
| early_life_total_life_event_only |               50 | CatBoost         |      40.1405   |        72.9467  |     0.0765528 | PhysicsProtocol_Catboost_PointHead |    40.6414   |       76.0575 | -0.00388534 |                  -1.24786 |                  nan |                 43 | same complete-event population; grouped cell CV                        |
| early_life_total_life_event_only |              100 | Ridge            |      30.052    |        50.09    |     0.564586  | PhysicsProtocol_Ridge_PointHead    |    32.2342   |       51.5973 |  0.537986   |                  -7.26141 |                  nan |                 43 | same complete-event population; grouped cell CV                        |
| early_life_total_life_event_only |              100 | Ridge            |      30.052    |        50.09    |     0.564586  | PhysicsProtocol_Catboost_PointHead |    41.6288   |       70.2739 |  0.142986   |                 -38.5227  |                  nan |                 43 | same complete-event population; grouped cell CV                        |
| early_life_total_life_event_only |              150 | Ridge            |      25.4605   |        47.1979  |     0.329322  | PhysicsProtocol_Ridge_PointHead    |    28.0366   |       48.0523 |  0.304819   |                 -10.1181  |                  nan |                 42 | same complete-event population; grouped cell CV                        |
| early_life_total_life_event_only |              150 | Ridge            |      25.4605   |        47.1979  |     0.329322  | PhysicsProtocol_Catboost_PointHead |    32.985    |       54.8219 |  0.0951472  |                 -29.5536  |                  nan |                 42 | same complete-event population; grouped cell CV                        |

## Outcome and deployment interpretation

The current hybrid is a **promising censor-aware ranking model**, not a
replacement for the point-RUL baselines. Its held-out-cell C-index ranges from
0.8737 to 0.9572 across the five landmarks, compared with 0.7350 for the
previous all-cell CNN-LSTM/DeepSurv OOF run. This is a useful within-cohort
ranking signal, but it may exploit batch/protocol associations because every
observed EOL event is from the June 2017 batch. It needs held-out-batch or
prospective validation before its ranking gain can be treated as transferable.

The AFT median-cycle predictions are poorly calibrated at early landmarks
(event-only remaining-life MAE: 100.6 cycles at 50, 194.8 at 100, and 61.1 at
150). Do not use these values as point RUL estimates. The existing point models
remain preferable except at the 100-cycle point-RUL landmark: the physics/protocol
Ridge head reduced OOF MAE from 36.73 to 32.23 cycles (12.2%) and RMSE from
63.34 to 51.60 (18.5%), while R² rose from 0.304 to 0.538. This comparison uses
the same 43 held-out EOL cells. It is a within-cohort gain; the point head uses
complete EOL cells, while censored cells contribute to the separate AFT loss.
The new SoH model trails the stored XGBoost baseline (MAE 0.9076 vs 0.8447
percentage points; R² 0.9022 vs 0.9109), and early-life total-life predictions
do not beat the best stored baselines. Later RUL landmarks also have different
eligible populations and do not show a clear point-error improvement.

The landmark inputs now include early-window Q(V) mean, variability, latest
value and slope, plus changes from cycle 10 and parsed fast-charge policy
descriptors. These additions are the physics/protocol hypothesis tested here;
the measurements remain restricted to the selected prediction landmark.

## Scientific limits

The 43 EOL events are all from the June 2017 batch; the other MATR batches are
right-censored. Cell-wise cross-validation therefore does not test transfer to
a held-out batch or protocol family. This result is a within-cohort research
evaluation, not production validation. A positive MAE-improvement value means
the new model's complete-event MAE is lower than the listed baseline; negative
values mean the baseline performed better. Improvements are not claimed unless
the recorded out-of-fold metrics support them.

The AFT model produces a conditional lifetime distribution under its fitted
parametric error distribution; the point estimate above is its predicted
median. Its uncertainty calibration has not yet been validated. The anomaly
detector is not retrained in this experiment.

## Artifacts

- OOF metrics: `results/metrics/physics_protocol_hybrid/hybrid_model_metrics.csv`
- Baseline comparison: `results/metrics/physics_protocol_hybrid/hybrid_vs_baseline.csv`
- SoH OOF predictions: `results/predictions/matr_hybrid_soh_oof.csv`
- Landmark predictions: `results/predictions/matr_hybrid_aft_landmark_oof.csv`
- Models: `models/matr/physics_protocol_hybrid/`
- Elapsed training/evaluation: 39.4 seconds.
