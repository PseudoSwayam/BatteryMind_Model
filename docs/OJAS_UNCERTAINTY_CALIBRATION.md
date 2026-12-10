# OJAS RUL Uncertainty and Calibration

## Cell-disjoint conformal experiment

A single CPDT fit used 74 training cells, then calibrated absolute event-only residuals on 25 distinct cells and tested on 25 other distinct cells. Each landmark had nine calibration events and eight or nine test events. Censored records were used in model fitting but not assigned point-RUL residuals. The saved split prevents cell overlap; it does not provide a large enough event sample for precise coverage claims.

| Landmark | Nominal coverage | Test coverage | Mean interval width, cycles | Calibration/test events |
|---:|---:|---:|---:|---:|
| 50 | 80% | 88.9% | 308 | 9 / 9 |
| 50 | 90% | 100% | 737 | 9 / 9 |
| 100 | 80% / 90% | 100% / 100% | 705 / 947 | 9 / 9 |
| 150 | 80% / 90% | 100% / 100% | 358 / 648 | 9 / 9 |
| 200 | 80% / 90% | 100% / 100% | 395 / 703 | 9 / 9 |
| 400 | 80% / 90% | 100% / 100% | 140 / 365 | 9 / 8 |

Intervals are very wide and the test counts tiny. The nominal 90% result is not evidence of well-calibrated live uncertainty. This calibration object belongs to its own split/model fit and is not applied to the final all-cell API refit. Monte Carlo trajectory bands and AFT quantiles are also not empirically calibrated prediction intervals.

## Uncertainty semantics

The project has exploratory cell-disjoint split-conformal intervals and stochastic trajectory spread. It has not established a production-calibrated predictive distribution or separated epistemic from aleatoric uncertainty. A confidence percentage should not be shown. The decision engine therefore routes uncalibrated RUL uncertainty to VERIFY.

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_cpdt_cell_disjoint_calibration.py --epochs 60 --seed 42
```

Use the existing detailed tables under `results/metrics/cpdt_rul/cell_disjoint_calibration/`. For a new run, save a new experiment version and keep train/calibration/test cell IDs disjoint.
