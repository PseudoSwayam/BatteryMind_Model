# CPDT-RUL experimental results

## Evaluation definition

- Cohort: canonical MATR published-124; 99,198 valid cycles in the existing audited export.
- Outcomes: 43 observed EOL cells and 81 right-censored cells. All observed events are from the June 2017 batch.
- EOL: first recorded/canonical end-of-life at 0.88 Ah (80% of the 1.1 Ah nominal capacity); cycle-1 zero placeholders excluded.
- Landmarks: 50, 100, 150, 200 and 400 cycles. Inputs and history features are truncated at each landmark.
- Split: five folds, `GroupKFold(cell_id)`. Scalers and imputers are fit within each training fold. Censored cells contribute future partial capacity labels and a survival term; no exact censored RUL is manufactured.
- Point scores: observed-event cells only. Harrell C-index uses all eligible event/censored cells at that landmark. Fold test assignments are shared with the point baseline table.
- Training device: NVIDIA GeForce RTX 5060, `cuda:0`.

## Result files

- `results/metrics/cpdt_rul/cpdt_rul_oof_metrics.csv`
- `results/metrics/cpdt_rul/cpdt_rul_oof_predictions.csv`
- `results/metrics/cpdt_rul/cpdt_rul_training_log.csv`
- `results/metrics/cpdt_rul/same_fold_point_baselines.csv`
- `results/metrics/cpdt_rul/cpdt_rul_same_fold_comparison.csv`
- `results/metrics/cpdt_rul/split_manifest.json`

The CSV files are authoritative; update this document after every final rerun. Point metrics use event cells only, while C-index includes censoring. Do not compare C-index numerically with MAE.

## Same-fold point comparison

The comparison uses the exact CPDT GroupKFold cell assignments. Each tree/linear model is trained only on event cells, because those are the only cells with exact point-RUL labels; all held-out cells are scored for C-index. CPDT's censored survival term uses the 81 censor records. Best point baseline means the best of Ridge, Random Forest, Extra Trees, CatBoost, and XGBoost in this same-fold run.

| Landmark | Events scored | Best matched baseline | Baseline MAE | CPDT MAE | Baseline RMSE | CPDT RMSE | Baseline R² | CPDT R² | CPDT C-index (all cells) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 50 | 43 | Extra Trees | 41.29 | 77.05 | 67.39 | 105.57 | 0.212 | -0.934 | 0.819 |
| 100 | 43 | Random Forest | 38.89 | 59.18 | 69.48 | 85.93 | 0.162 | -0.282 | 0.865 |
| 150 | 42 | CatBoost | 35.77 | 46.97 | 58.24 | 72.21 | -0.021 | -0.570 | 0.871 |
| 200 | 42 | CatBoost | 33.95 | 47.67 | 57.23 | 100.00 | 0.014 | -2.011 | 0.887 |
| 400 | 40 | Extra Trees | 14.97 | 14.11 | 33.19 | 26.19 | 0.468 | 0.668 | 0.950 |

CPDT's 400-cycle MAE is 0.86 cycles lower than matched Extra Trees (about 5.8% lower) and its RMSE is 6.99 cycles lower. However, CatBoost has higher C-index at that landmark (0.959 vs 0.950). Early-landmark point prediction is substantially worse. This is a single 5-fold split and one seed; the 400-cycle result is a hypothesis, not robust evidence of an overall improvement.

## Censor-aware ranking

CPDT's Harrell C-index from all eligible cells (43/81 events/censored) is 0.819, 0.865, 0.871, 0.887, and 0.950 at landmarks 50, 100, 150, 200, and 400 respectively. Pairwise comparables per landmark are in the CSV. These ranking values answer a different question from event-only point RUL error and must not be compared to MAE.

## Existing reference metrics

Previously recorded MATR metrics (from their own documented evaluation artifacts, not a same-fold comparison with the new model):

| Landmark | Existing reference | MAE (cycles) | RMSE | R² |
|---:|---|---:|---:|---:|
| 50 | CatBoost | 35.86 | 58.99 | 0.396 |
| 100 | CatBoost | 36.73 | 63.34 | 0.304 |
| 200 | CatBoost | 32.50 | 54.01 | 0.421 |
| 400 | Random Forest | 11.88 | 29.94 | 0.633 |

These values have different eligible counts/splits at later landmarks from the new same-fold comparison, so they are context and not a paired inferential test.
