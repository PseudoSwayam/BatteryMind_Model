# Evidence-Gated Decision Engine validation

The engine consumes held-out MATR SoH and RUL point predictions with their split-conformal intervals when available, per-sensor quality, Isolation Forest anomaly flag, and a feature-based distribution-shift flag. Threshold defaults are in `src/decision_engine.py`; the decisions and reasons are in `evidence_gated_decisions.csv`.

| State | Rule |
|---|---|
| PREDICT | Sensor evidence is strong, no anomaly/shift, and a calibrated interval is available within the configured target width. |
| FLAG | Anomaly detector flags a potential sensor/electrical issue. |
| VERIFY | Sensor score is moderate, distribution shift is detected, or interval evidence is unavailable/wide. |
| ABSTAIN | Aggregate quality is below the minimum safe threshold. |
| RECOMMEND DIAGNOSTIC | A severe sensor-specific issue calls for a targeted additional measurement. |

Observed held-out evidence-gate states: {'VERIFY': 4516, 'FLAG': 222}. The current validation data has no independently observed fault labels. Isolation Forest flags are statistical, not confirmed physical faults. Split-conformal coverage is specific to the grouped validation cohort; no universal guarantee is claimed under protocol shift. A calibrated SoH/RUL interval is available only for the recorded test partitions; this does not imply calibrated intervals for all batteries.