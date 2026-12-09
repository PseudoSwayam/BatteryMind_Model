# OJAS OOD and SensorTrust Validation

## Offline feature-shift experiments

An OOD screen was calibrated on cell-disjoint partitions using training data for transformations and a separate calibration set for thresholds. The versioned v2 stress table contains untouched in-cohort cells and synthetic Gaussian noise, drift, stuck readings, protocol shifts, outliers, combined perturbations and missingness. Across the five landmarks, the in-cohort mean flag rate was about 4.2%; synthetic 20% missingness triggered the explicit quality rule in all evaluated cases; protocol-only shifts were detected at about 7.4% on average. Subtle 0.5-SD noise and one stuck feature were near the in-cohort rate and were often missed.

These are software stress tests with artificial fault labels, not real fault-detection precision/recall evidence. A feature-distance signal is not proof of a physical fault. The severe +5 SD OOD experiment in the earlier report is a different stress definition and should not be pooled with v2 results.

## SensorTrust and evidence-gated decisions

SensorTrust reports raw-curve quality heuristics and detected input issues; the dataset's archived raw sensor tensors cover only cycles 1–100. The API now reports whether quality evidence is from the selected cycle. For later landmarks it returns unavailable evidence and VERIFY; it does not silently reuse stale measurements. Sensor tests alter an actual selected MATR curve copy, run the configured SensorTrust checks, and distinguish original issues from newly detected thresholds.

The five-state policy is PREDICT, FLAG, VERIFY, ABSTAIN or RECOMMEND DIAGNOSTIC. Every inference/sensor-test response now includes a stable reason code as well as the human-readable decision. Lack of a calibrated interval routes to VERIFY. These states are evidence-routing outputs, not safety certification or a confirmed battery-fault diagnosis.

## Reproduction and limitations

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_ojas_ood_stress.py
.\.venv\Scripts\python.exe scripts\calibrate_cpdt_ood.py
.\.venv\Scripts\python.exe -m pytest tests\test_ood_detection.py tests\test_decision_engine.py tests\test_api_cpdt.py -q
```

Results are under `results/metrics/ojas_benchmark/v1/ood_stress_v2/`; runtime detector metadata/artifacts are in `models/matr/cpdt_rul_uncertainty/`. There are no engineering-reviewed field fault labels in the available cohort.
