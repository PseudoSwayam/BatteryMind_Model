"""Configurable five-state evidence gate; uncertainty is trusted only if calibrated."""
DEFAULT_THRESHOLDS={'abstain_quality':40.,'predict_quality':85.,'verify_quality':65.,
                    'max_interval_width_soh':10.,'max_interval_width_rul':300.}

def decide(sensor_quality, prediction=None, uncertainty=None, shifted=False, anomaly=False,
           uncertainty_calibrated=False, sensor_issues=False, diagnostic_needed=False,
           target='soh', thresholds=None, rul_interval_width=None):
    t={**DEFAULT_THRESHOLDS,**(thresholds or {})}
    # Missing sensor-quality evidence is a verification gap, not proof that the
    # sensor itself is critically unreliable.
    if sensor_quality is None:
        return 'VERIFY'
    if sensor_quality<t['abstain_quality']:
        return 'ABSTAIN'
    if anomaly:
        return 'FLAG'
    if diagnostic_needed:
        return 'RECOMMEND DIAGNOSTIC'
    if sensor_issues or shifted or sensor_quality<t['predict_quality']:
        return 'VERIFY'
    # No confidence score is synthesized. Without a validated interval, route to
    # verification; with one, require a target-specific width limit.
    if not uncertainty_calibrated or uncertainty is None:
        return 'VERIFY'
    limit=t['max_interval_width_soh' if target=='soh' else 'max_interval_width_rul']
    if uncertainty>limit:
        return 'VERIFY'
    if rul_interval_width is not None and rul_interval_width>t['max_interval_width_rul']:
        return 'VERIFY'
    return 'PREDICT'
