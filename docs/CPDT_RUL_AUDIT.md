# CPDT-RUL baseline and cohort audit

## Data cohort

- Published-124 targets: 124 cells; 43 observed EOL; 81 right-censored.
- Valid cycle rows after excluding invalid and cycle-1 placeholder records: 99,198.
- EOL definition: 0.88 Ah (80% of 1.1 Ah nominal capacity), per the audited MATR cohort.
- Raw 140-row extraction is not included in this audit.

### Batch/event composition

| Batch | Cells | Observed EOL | Censored |
|---|---:|---:|---:|
| 2017-05-12 | 41 | 0 | 41 |
| 2017-06-30 | 43 | 43 | 0 |
| 2018-04-12 | 40 | 0 | 40 |

## Baseline reproduction

- Saved OOF prediction rows: 615; saved fold assignments: 5.
- Cell overlap across train/test assignments: 124 test-cell assignments checked; none found.
- Stored CPDT metrics were recomputed from the saved OOF predictions. Values below are rounded for readability.

| Landmark | Event cells | Censored | MAE | RMSE | R² | Stored MAE | Stored RMSE | Stored R² |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 43 | 81 | 77.0532 | 105.5741 | -0.9343 | 77.0532 | 105.5741 | -0.9343 |
| 100 | 43 | 81 | 59.1823 | 85.9333 | -0.2815 | 59.1823 | 85.9333 | -0.2815 |
| 150 | 42 | 81 | 46.9748 | 72.2055 | -0.5697 | 46.9748 | 72.2055 | -0.5697 |
| 200 | 42 | 81 | 47.6657 | 99.9999 | -2.0107 | 47.6657 | 99.9999 | -2.0107 |
| 400 | 40 | 81 | 14.1060 | 26.1941 | 0.6685 | 14.1060 | 26.1941 | 0.6685 |

## Interpretation

The current CPDT baseline is reproducible from its saved OOF rows, but its point MAE is worse than matched point baselines at 50–200 cycles. The 400-cycle result is modestly better than matched Extra Trees on point MAE, while CatBoost has a higher C-index. No overall superiority is established.

MATR observed EOL events occur only in the June 2017 batch; cell-wise cross-validation therefore does not establish out-of-batch event generalisation. See the versioned experiment outputs and limitations report.
