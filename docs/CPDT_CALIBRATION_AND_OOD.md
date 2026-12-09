# CPDT-RUL cell-disjoint calibration and OOD screening

## RUL interval calibration

`scripts/evaluate_cpdt_cell_disjoint_calibration.py` fits one CPDT model on a stratified cell-level training partition, calibrates absolute event-only residuals on a disjoint partition, and evaluates on a third disjoint cell partition. All cycle rows for a cell remain in one partition. Censored cells contribute to CPDT's censored survival likelihood during model fitting, but are not assigned exact point-RUL labels for conformal residuals or coverage.

The split contains 74 training, 25 calibration and 25 test cells. At each landmark, nine event cells are available for calibration; the test set has eight or nine event cells. A 90% interval is mathematically supportable under the finite-sample order-statistic rule at n=9, but these observed coverage estimates are extremely imprecise. Report them as exploratory rather than evidence of population-level calibration.

| Landmark | Nominal | Calibration event cells | Test event cells | Half-width (cycles) | Test coverage | Mean width |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | 80% | 9 | 9 | 153.97 | 88.9% | 307.95 |
| 50 | 90% | 9 | 9 | 368.71 | 100% | 737.41 |
| 100 | 80% | 9 | 9 | 352.61 | 100% | 705.22 |
| 100 | 90% | 9 | 9 | 473.71 | 100% | 947.42 |
| 150 | 80% | 9 | 9 | 179.08 | 100% | 358.16 |
| 150 | 90% | 9 | 9 | 323.92 | 100% | 647.83 |
| 200 | 80% | 9 | 9 | 197.40 | 100% | 394.80 |
| 200 | 90% | 9 | 9 | 351.59 | 100% | 703.18 |
| 400 | 80% | 9 | 8 | 69.97 | 100% | 139.93 |
| 400 | 90% | 9 | 8 | 182.70 | 100% | 365.41 |

The high empirical coverage is partly purchased with broad intervals and a tiny test sample. The conformal artifact is not wired as a claimed production interval for the final all-cell inference refit because its model/split differs. Existing Monte Carlo trajectory bands also remain uncalibrated.

## Feature-space OOD screening

`scripts/calibrate_cpdt_ood.py` fits a Ledoit-Wolf regularised Mahalanobis reference separately by landmark. It fits imputation, standardisation and covariance using training cells, sets the 95th percentile threshold on disjoint calibration cells, and evaluates untouched test cells. The saved detector is loaded optionally by FastAPI and returned as a statistical feature-shift signal. It is not evidence of a battery fault or a calibrated failure probability.

| Landmark | Train / calibration / test cells | In-cohort test flag rate | Synthetic +5 SD detection rate |
|---:|---:|---:|---:|
| 50 | 86 / 19 / 19 | 5.3% | 5.3% |
| 100 | 86 / 19 / 19 | 0.0% | 15.8% |
| 150 | 85 / 19 / 19 | 5.3% | 100% |
| 200 | 85 / 19 / 19 | 10.5% | 100% |
| 400 | 84 / 19 / 18 | 0.0% | 100% |

The deliberately severe synthetic perturbation shifts every standardized feature by +5 source-training standard deviations. Sensitivity is inconsistent at earlier landmarks and this artificial shift is not representative of real operating-domain changes. The detector remains advisory; it is not a validated production OOD detector. No cross-batch event generalisation is evaluated: all canonical MATR EOL events are from June 2017.

## Artifacts and reproduction

- Metrics: `results/metrics/cpdt_rul/cell_disjoint_calibration/`
- OOD results: `results/metrics/cpdt_rul/ood/`
- OOD runtime artifact: `models/matr/cpdt_rul_uncertainty/ood_cell_disjoint.joblib`
- Calibration checkpoint: `models/matr/cpdt_rul_uncertainty/cell_disjoint_seed_42.pt`

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_cpdt_cell_disjoint_calibration.py --epochs 60 --seed 42
.\.venv\Scripts\python.exe scripts/calibrate_cpdt_ood.py
```
