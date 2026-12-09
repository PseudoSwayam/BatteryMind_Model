"""Decision-state and reason-code contract tests."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from decision_engine import decide, decide_with_reason  # noqa: E402


def test_evidence_gate_reason_codes_follow_decision_priority():
    cases = [
        (dict(sensor_quality=None), ("VERIFY", "sensor_quality_unavailable")),
        (dict(sensor_quality=20), ("ABSTAIN", "sensor_quality_below_abstain_threshold")),
        (dict(sensor_quality=90, anomaly=True), ("FLAG", "sensor_anomaly_detected")),
        (dict(sensor_quality=90, diagnostic_needed=True), ("RECOMMEND DIAGNOSTIC", "diagnostic_evidence_required")),
        (dict(sensor_quality=70, shifted=True), ("VERIFY", "sensor_quality_or_distribution_shift")),
        (dict(sensor_quality=90), ("VERIFY", "uncertainty_not_calibrated")),
        (dict(sensor_quality=90, uncertainty=15, uncertainty_calibrated=True), ("VERIFY", "uncertainty_interval_too_wide")),
        (dict(sensor_quality=90, uncertainty=5, uncertainty_calibrated=True), ("PREDICT", "evidence_sufficient")),
    ]
    for inputs, expected in cases:
        assert decide_with_reason(**inputs) == expected
        assert decide(**inputs) == expected[0]


def test_rul_interval_limit_has_distinct_reason():
    assert decide_with_reason(90, uncertainty=5, uncertainty_calibrated=True,
                              target="rul", rul_interval_width=350) == (
                                  "VERIFY", "rul_interval_too_wide")
