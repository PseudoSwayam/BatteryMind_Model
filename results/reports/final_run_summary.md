# BatteryMind Phase 2 final run summary

> **Final-validation addendum (2026-11-20):** The initial Phase 2 counts below describe the raw 140-row extraction. The later author-loader integrity audit resolves these to 124 canonical cells for the published analysis. Use the final filtered results and limitations in `BatteryMind_Final_Technical_Report.md` and `matr_integrity_audit.md`; those supersede the earlier preliminary note that retained all 140 cells for published-cohort comparisons.

## Environment

Python 3.11 in project `.venv` with system site packages. Newly installed packages: CatBoost 1.2.10, XGBoost 3.2.0, SHAP 0.51.0. Existing numerical versions were reused (NumPy 2.4.6, Pandas 3.0.5, SciPy 1.17.1, scikit-learn 1.9.0, Matplotlib 3.11.1, Seaborn 0.13.2, joblib 1.5.3, h5py 3.14.0). NVIDIA RTX 5060 is Windows adapter 1, exposed as the sole CUDA ordinal 0; GPU smoke fits succeeded for CatBoost and XGBoost. GPU-backed models were trained with CUDA ordinal 0; Ridge, Random Forest and Extra Trees run on CPU.

## MATR files and extraction

All three requested files are valid, readable MATLAB v7.3/HDF5 batches. File-specific validation is in `matr_data_validation.md` and `../metrics/matr_file_validation.csv`. Extracted **140 cell rows**, **114,738 cycle summary rows**, **114,692 measured cycles**, **138 finite lifetime labels**, **2 right-censored cells**, and 4,980,091 resampled source time-series points. Two censored cells were excluded from RUL and cycle-life supervised training. One malformed length mismatch count: 0. The MATLAB string barcodes are stored as raw tokens; cell keys combine batch and source row. Source nominal capacity is 1.1 Ah. Source EOL is 80% nominal capacity, per Severson et al. Temperature and IR are used only where the source fields exist.

Raw-data SHA256 checks before/after: unchanged = **True**. See `matr_raw_hashes_before.json` and `matr_raw_hashes_after.json`.

## Training and evaluation

MATR SoH: Ridge, Random Forest, Extra Trees, CatBoost, XGBoost; 5-fold GroupKFold by cell. MATR RUL: Linear Regression, Ridge, Random Forest, Extra Trees, CatBoost, XGBoost; cell-wise 5-fold CV and current/past features only. Early-life lifetime: the same five requested regressors at 50, 100 and 150 early-cycle windows; cells eligible per window: `{50: 138, 100: 138, 150: 138}`. Predictions/metrics are in `../metrics/matr_model_comparison.csv`, `../metrics/early_life_prediction.csv`, and per-window prediction CSVs.

NASA SoH and RUL were retrained with the newly installed CatBoost/XGBoost and prior Ridge/RF/ExtraTrees models under the existing battery-wise holdout approach. Newly trained artifacts were written under `models/nasa/phase2/`; prior artifacts were retained and load-tested. Mendeley artifacts and metrics were retained as supplementary, not mixed into the MATR data.

Cross-domain NASA-to-MATR SoH fits NASA only and evaluates on MATR cells with mapped discharge features. MATR cell-wise OOF results are listed separately. Results are cross-domain, not evidence isolating chemistry: NASA README does not specify exact cathode chemistry, and charging/discharge protocols and source-time units differ. No calibrated confidence interval is claimed.

Anomaly evaluation includes original unlabelled MATR scores and controlled synthetic corruption on copies of held-out source waveform windows. Synthetic metrics are separate from observed original scores; no real fault ground truth is present. Prior NASA synthetic anomaly results are retained in `pre_phase2_metrics.csv`.

SHAP plots, global values and individual explanations are saved under `../plots/shap/` and `../reports/`; see `shap_status.csv` for any compatibility fallback. Previous artifacts are load-checked in `pre_phase2_artifact_verification.csv`.

## Limitations

The three files contain 140 cell rows while the paper reports 124 cells; this run retains all available rows and records the discrepancy instead of silently dropping rows. Two cells are censored. Some source batches contain cycle records beyond source cycle life; RUL training excludes records after EOL. Early-cycle model scores may differ from the paper because the validation split and features differ. Sensor anomaly precision/recall uses synthetic labels only. MATLAB string data is not decoded as human-readable barcode; raw tokens and a batch-row key are preserved. Data-level and protocol shift prevent interpreting NASA-to-MATR scores as chemistry-only effects.

## Reproduction

Run `python scripts\run_phase2.py` from the project root using `.venv`. Complete logs are in `../logs/phase2_run.log`.

Final published-cohort integrity, grouped baseline, calibration, SensorTrust, decision-engine and report regeneration command:

```powershell
.\.venv\Scripts\python.exe scripts\run_final_validation.py
```

The final audit contains 124 canonical cells, 43 measured complete-EOL cells and 81 right-censored cells. Filtered tables and model artifacts are stored separately; the raw 140-row files and earlier Phase 2 artifacts are preserved.
