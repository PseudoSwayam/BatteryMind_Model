# BatteryMind Baseline and Novel Hybrid Model Evaluation

**Evaluation source:** saved out-of-fold metrics from the MATR published 124-cell cohort. Regression splits are 5-fold GroupKFold by cell ID. Results are measured on held-out cells; scores are not training-set fit scores. All reported point-error units are percentage points for SoH and cycles for lifetime/RUL.

## Executive summary

- **One clear point-RUL gain:** at the 100-cycle landmark, the physics/protocol Ridge head achieved MAE **32.23**, RMSE **51.60**, R² **0.538**, versus the strongest stored point-RUL baseline, CatBoost, at MAE **36.73**, RMSE **63.34**, R² **0.304**. The comparison is paired on the same **43 cells**: MAE decreased 12.2% and RMSE decreased 18.5%.
- This gain is specific to the 100-cycle RUL task. At 50 and 400 cycles the stored baseline is better. At 200 cycles hybrid MAE is marginally lower on the 42 matched cells, but RMSE/R² are worse; no overall improvement is claimed there.
- The hybrid does **not** beat the strongest stored SoH baseline or the strongest early-life total-life baseline. Retain the existing champion for those tasks.
- The censor-aware AFT hybrid has high held-out-cell ranking scores (C-index 0.874–0.957), but its median-cycle point estimates have large errors early in life. Use its ranking output only as a research result; do not treat it as calibrated point RUL.
- All **43 observed EOL events** occur in the June 2017 batch; the other **81 cells are right-censored**. Thus cell-wise folds do not establish transfer to a new batch or protocol.

## 1. SoH regression

Target: measured SoH percentage; predictors exclude discharge capacity and direct capacity transforms in both the listed baseline feature set and the new hybrid. Population: 124 cells, 99,198 cycle records.

| Model                          |   n cells |   n records |   MAE (pp) |   RMSE (pp) |    R² |
|:-------------------------------|----------:|------------:|-----------:|------------:|------:|
| LinearRegression               |       124 |       99198 |      1.607 |       2.339 | 0.721 |
| Ridge                          |       124 |       99198 |      1.607 |       2.339 | 0.721 |
| RandomForest                   |       124 |       99198 |      0.897 |       1.467 | 0.890 |
| ExtraTrees                     |       124 |       99198 |      0.874 |       1.402 | 0.900 |
| CatBoost                       |       124 |       99198 |      0.964 |       1.464 | 0.891 |
| XGBoost                        |       124 |       99198 |      0.845 |       1.321 | 0.911 |
| PhysicsProtocolHistory_XGBoost |       124 |       99198 |      0.908 |       1.385 | 0.902 |

**Best stored baseline:** XGBoost, MAE 0.845 pp / RMSE 1.321 pp / R² 0.911. The new physics/protocol-history XGBoost scored 0.908 / 1.385 / 0.902, so it did not improve SoH.

## 2. Point RUL regression at a cycle landmark

Target: remaining cycles using the project’s MATR EOL label. Baseline rows include the six trained regression baselines; hybrid rows are the new Ridge and CatBoost point heads. For each cutoff the `n` field is the evaluated complete-event cell count. The hybrid eligibility rule removes cells that have already reached EOL by the landmark, so later cutoffs do not always share the baseline population.

|   Window/cutoff | Model              |   n |   MAE (cycles) |   RMSE (cycles) |     R² | Source                  |
|----------------:|:-------------------|----:|---------------:|----------------:|-------:|:------------------------|
|              50 | CatBoost           |  43 |         35.857 |          58.986 |  0.396 | Baseline                |
|              50 | XGBoost            |  43 |         39.907 |          66.619 |  0.230 | Baseline                |
|              50 | ExtraTrees         |  43 |         42.919 |          70.290 |  0.143 | Baseline                |
|              50 | RandomForest       |  43 |         43.080 |          70.078 |  0.148 | Baseline                |
|              50 | Ridge              |  43 |         49.826 |          80.280 | -0.118 | Baseline                |
|              50 | LinearRegression   |  43 |         49.827 |          80.271 | -0.118 | Baseline                |
|              50 | Catboost_PointHead |  43 |         40.641 |          76.057 | -0.004 | Physics/protocol hybrid |
|              50 | Ridge_PointHead    |  43 |         45.773 |          71.559 |  0.111 | Physics/protocol hybrid |
|             100 | CatBoost           |  43 |         36.729 |          63.344 |  0.304 | Baseline                |
|             100 | XGBoost            |  43 |         40.160 |          65.560 |  0.254 | Baseline                |
|             100 | RandomForest       |  43 |         41.834 |          66.796 |  0.226 | Baseline                |
|             100 | ExtraTrees         |  43 |         42.566 |          68.365 |  0.189 | Baseline                |
|             100 | Ridge              |  43 |         43.580 |          76.553 | -0.017 | Baseline                |
|             100 | LinearRegression   |  43 |         43.595 |          76.540 | -0.017 | Baseline                |
|             100 | Ridge_PointHead    |  43 |         32.234 |          51.597 |  0.538 | Physics/protocol hybrid |
|             100 | Catboost_PointHead |  43 |         41.646 |          70.286 |  0.143 | Physics/protocol hybrid |
|             150 | Ridge_PointHead    |  42 |         28.037 |          48.052 |  0.305 | Physics/protocol hybrid |
|             150 | Catboost_PointHead |  42 |         32.978 |          54.815 |  0.095 | Physics/protocol hybrid |
|             200 | CatBoost           |  43 |         32.503 |          54.015 |  0.421 | Baseline                |
|             200 | ExtraTrees         |  43 |         33.376 |          52.720 |  0.448 | Baseline                |
|             200 | XGBoost            |  43 |         35.238 |          55.557 |  0.387 | Baseline                |
|             200 | RandomForest       |  43 |         35.684 |          55.174 |  0.396 | Baseline                |
|             200 | Ridge              |  43 |         41.044 |          76.783 | -0.170 | Baseline                |
|             200 | LinearRegression   |  43 |         41.070 |          76.855 | -0.173 | Baseline                |
|             200 | Ridge_PointHead    |  42 |         29.852 |          51.039 |  0.216 | Physics/protocol hybrid |
|             200 | Catboost_PointHead |  42 |         31.178 |          52.012 |  0.186 | Physics/protocol hybrid |
|             400 | RandomForest       |  43 |         11.884 |          29.944 |  0.633 | Baseline                |
|             400 | ExtraTrees         |  43 |         13.374 |          31.210 |  0.601 | Baseline                |
|             400 | XGBoost            |  43 |         13.586 |          30.099 |  0.629 | Baseline                |
|             400 | CatBoost           |  43 |         14.564 |          29.973 |  0.632 | Baseline                |
|             400 | Ridge              |  43 |         39.921 |          68.429 | -0.918 | Baseline                |
|             400 | LinearRegression   |  43 |         39.952 |          68.518 | -0.924 | Baseline                |
|             400 | Catboost_PointHead |  40 |         20.582 |          40.271 |  0.216 | Physics/protocol hybrid |
|             400 | Ridge_PointHead    |  40 |         22.226 |          38.959 |  0.267 | Physics/protocol hybrid |

Paired comparison against the strongest stored baseline, recalculated on exactly the cells with both baseline and hybrid OOF predictions:

|   Landmark | Compared baseline   |   n matched |   Baseline MAE | Hybrid model   |   Hybrid MAE |   Hybrid RMSE |   Hybrid R² | Result                            |
|-----------:|:--------------------|------------:|---------------:|:---------------|-------------:|--------------:|------------:|:----------------------------------|
|         50 | CatBoost            |          43 |         35.857 | Ridge          |       45.773 |        71.559 |       0.111 | Baseline better                   |
|        100 | CatBoost            |          43 |         36.729 | Ridge          |       32.234 |        51.597 |       0.538 | Hybrid better; 12.2% lower MAE    |
|        200 | CatBoost            |          42 |         30.049 | Ridge          |       29.852 |        51.039 |       0.216 | MAE slightly lower; RMSE/R² worse |
|        400 | RandomForest        |          40 |         10.870 | CatBoost       |       20.582 |        40.271 |       0.216 | Baseline better                   |

At 100 cycles, all 43 event cells are eligible and match. This is the strongest evidence of practical value in this experiment. At later cutoffs, refer to the matched comparison above rather than comparing scores from different cell counts.

## 3. Early-life total cycle-life prediction

Target: eventual measured cycle life, predicted from only the first 50, 100, or 150 valid measured cycles. Rows are complete EOL cells only; censored cells do not have an observed total-life target and are therefore not used in point-error evaluation.

|   First cycles | Model              |   n cells |   MAE (cycles) |   RMSE (cycles) |     R² | Source                  |
|---------------:|:-------------------|----------:|---------------:|----------------:|-------:|:------------------------|
|             50 | CatBoost           |        43 |         40.141 |          72.947 |  0.077 | Baseline                |
|             50 | RandomForest       |        43 |         40.411 |          78.295 | -0.064 | Baseline                |
|             50 | ExtraTrees         |        43 |         47.194 |          79.133 | -0.087 | Baseline                |
|             50 | Ridge              |        43 |         54.278 |          86.615 | -0.302 | Baseline                |
|             50 | XGBoost            |        43 |         55.837 |         112.639 | -1.202 | Baseline                |
|             50 | Catboost_PointHead |        43 |         40.641 |          76.057 | -0.004 | Physics/protocol hybrid |
|             50 | Ridge_PointHead    |        43 |         45.773 |          71.559 |  0.111 | Physics/protocol hybrid |
|            100 | Ridge              |        43 |         30.052 |          50.090 |  0.565 | Baseline                |
|            100 | ExtraTrees         |        43 |         36.678 |          62.141 |  0.330 | Baseline                |
|            100 | RandomForest       |        43 |         38.492 |          66.424 |  0.234 | Baseline                |
|            100 | CatBoost           |        43 |         39.627 |          67.968 |  0.198 | Baseline                |
|            100 | XGBoost            |        43 |         40.369 |          67.486 |  0.210 | Baseline                |
|            100 | Ridge_PointHead    |        43 |         32.234 |          51.597 |  0.538 | Physics/protocol hybrid |
|            100 | Catboost_PointHead |        43 |         41.629 |          70.274 |  0.143 | Physics/protocol hybrid |
|            150 | Ridge              |        42 |         25.461 |          47.198 |  0.329 | Baseline                |
|            150 | CatBoost           |        42 |         29.327 |          53.751 |  0.130 | Baseline                |
|            150 | RandomForest       |        42 |         30.899 |          56.047 |  0.054 | Baseline                |
|            150 | ExtraTrees         |        42 |         33.092 |          55.457 |  0.074 | Baseline                |
|            150 | XGBoost            |        42 |         35.217 |          58.111 | -0.017 | Baseline                |
|            150 | Ridge_PointHead    |        42 |         28.037 |          48.052 |  0.305 | Physics/protocol hybrid |
|            150 | Catboost_PointHead |        42 |         32.985 |          54.822 |  0.095 | Physics/protocol hybrid |

The best stored early-life models remain CatBoost at 50 cycles (MAE 40.14), Ridge at 100 (30.05), and Ridge at 150 (25.46). The new physics/protocol heads score 40.64, 32.23, and 28.04 MAE respectively, so none improves the best stored score at its window. The 100-cycle hybrid result is a RUL gain against the RUL baseline task above, but not a gain over the separately evaluated best early-life total-life model.

## 4. Censor-aware survival ranking

The AFT model uses right-censored likelihood training with all cells still at risk at each landmark. C-index includes observed events and censored cells. Cycle MAE/RMSE/R² below are descriptive only on held-out event cells and are affected by censoring selection.

|   Landmark |   At-risk cells |   Events after landmark |   Censored |   OOF C-index |   Event-only RUL MAE |   Event-only RUL RMSE |   Event-only RUL R² |
|-----------:|----------------:|------------------------:|-----------:|--------------:|---------------------:|----------------------:|--------------------:|
|     50.000 |         124.000 |                  43.000 |     81.000 |         0.887 |              100.566 |               208.394 |              -6.537 |
|    100.000 |         124.000 |                  43.000 |     81.000 |         0.874 |              194.775 |               845.479 |            -123.052 |
|    150.000 |         123.000 |                  42.000 |     81.000 |         0.898 |               61.102 |                90.743 |              -1.479 |
|    200.000 |         123.000 |                  42.000 |     81.000 |         0.899 |               73.933 |               109.575 |              -2.615 |
|    400.000 |         121.000 |                  40.000 |     81.000 |         0.957 |               34.557 |               117.782 |              -5.703 |

The prior CNN-LSTM/DeepSurv run recorded overall OOF C-index **0.735**. The new AFT landmark C-indices are higher, but that comparison is contextual because the new scores are landmark-specific. The strongest result (0.957 at 400 cycles) has fewer event cells remaining at risk and must not be read as comparable to the 50-cycle score. The AFT median RUL MAE is 100.57 cycles at 50 and 194.78 at 100; this indicates poor point calibration despite the ranking scores.

## 5. What the hybrid adds

The new feature branch combines early history, charge-protocol descriptors parsed from MATR policy metadata, Q(V) mean/variability/latest/slope features, and Q(V) shifts from cycle 10. Landmark features are cut off at the prediction time. The SoH branch excludes capacity-derived predictors. The survival branch retains right-censored cells through the AFT likelihood. GPU fits were run on the RTX 5060 at CUDA ordinal `cuda:0`.

## Scope and limitations

- MATR EOL uses the implemented threshold of measured discharge capacity below 0.88 Ah; this report does not merge or equate the MATR labels with NASA's EOL definition.
- The baseline and hybrid point models are grouped by cell, but not by batch. Since all observed failures are from one batch, batch/protocol associations may contribute to the apparent gains and high C-index.
- Point MAE/RMSE/R² use complete EOL cells. Censored cells are included in survival training/evaluation, not fabricated as completed lifetimes.
- AFT uncertainty calibration has not been demonstrated. Neither its high C-index nor this 100-cycle point-RUL gain establishes production reliability or transfer to new cell populations.
- The model comparison CSVs and OOF predictions are the underlying evidence; no scores in this report are inferred from feature importance or model filenames.

## Artifacts and reproduction

- Hybrid OOF metrics: `results/metrics/physics_protocol_hybrid/hybrid_model_metrics.csv`
- Baseline comparison: `results/metrics/physics_protocol_hybrid/hybrid_vs_baseline.csv`
- Hybrid OOF predictions: `results/predictions/matr_hybrid_physics_point_heads_oof.csv` and `results/predictions/matr_hybrid_aft_landmark_oof.csv`
- Training script: `scripts/train_matr_physics_hybrid.py`
- Model artifacts: `models/matr/physics_protocol_hybrid/` (22 model files were load-verified)

Reproduce from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts\train_matr_physics_hybrid.py
```


## OJAS matched-fold follow-up (2026-12-09)

The original 12.2% comparison above is retained as a historical result from its original fold setup. A newer audit retrained both physics/protocol point heads using the same cell-fold manifest as a fresh matched tabular baseline rerun. Under that shared manifest, the Ridge head achieved MAE 32.88 cycles (43 event cells), versus Random Forest 38.89 cycles and standard CatBoost 40.80 cycles. The hybrid CatBoost head scored 42.45 cycles, worse than standard CatBoost. A paired cell bootstrap for Ridge versus Random Forest estimated a 6.01-cycle observed MAE reduction, with 95% range -2.07 to 18.45 cycles. Therefore the old 12.2% percentage should not be treated as the current matched-fold estimate; the updated Ridge result remains inconclusive at this sample size. See `docs/OJAS_MODEL_BENCHMARK.md` for the full matched table and artifacts.
