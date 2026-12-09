"""Configurable five-state evidence gate; uncertainty is trusted only if calibrated."""
DEFAULT_THRESHOLDS={'abstain_quality':40.,'predict_quality':85.,'verify_quality':65.,
                    'max_interval_width_soh':10.,'max_interval_width_rul':300.}

def decide_with_reason(sensor_quality, prediction=None, uncertainty=None, shifted=False, anomaly=False,
                      uncertainty_calibrated=False, sensor_issues=False, diagnostic_needed=False,
                      target='soh', thresholds=None, rul_interval_width=None):
    """Return the evidence-gate state and a stable machine-readable reason code.

    Branch ordering intentionally matches the original ``decide`` policy so the
    API can expose an auditable explanation without changing existing decisions.
    """
    t={**DEFAULT_THRESHOLDS,**(thresholds or {})}
    # Missing sensor-quality evidence is a verification gap, not proof that the
    # sensor itself is critically unreliable.
    if sensor_quality is None:
        return 'VERIFY', 'sensor_quality_unavailable'
    if sensor_quality<t['abstain_quality']:
        return 'ABSTAIN', 'sensor_quality_below_abstain_threshold'
    if anomaly:
        return 'FLAG', 'sensor_anomaly_detected'
    if diagnostic_needed:
        return 'RECOMMEND DIAGNOSTIC', 'diagnostic_evidence_required'
    if sensor_issues or shifted or sensor_quality<t['predict_quality']:
        return 'VERIFY', 'sensor_quality_or_distribution_shift'
    # No confidence score is synthesized. Without a validated interval, route to
    # verification; with one, require a target-specific width limit.
    if not uncertainty_calibrated or uncertainty is None:
        return 'VERIFY', 'uncertainty_not_calibrated'
    limit=t['max_interval_width_soh' if target=='soh' else 'max_interval_width_rul']
    if uncertainty>limit:
        return 'VERIFY', 'uncertainty_interval_too_wide'
    if rul_interval_width is not None and rul_interval_width>t['max_interval_width_rul']:
        return 'VERIFY', 'rul_interval_too_wide'
    return 'PREDICT', 'evidence_sufficient'


def decide(sensor_quality, prediction=None, uncertainty=None, shifted=False, anomaly=False,
           uncertainty_calibrated=False, sensor_issues=False, diagnostic_needed=False,
           target='soh', thresholds=None, rul_interval_width=None):
    """Backward-compatible state-only evidence gate."""
    state, _ = decide_with_reason(sensor_quality, prediction, uncertainty, shifted, anomaly,
                                  uncertainty_calibrated, sensor_issues, diagnostic_needed,
                                  target, thresholds, rul_interval_width)
    return state
