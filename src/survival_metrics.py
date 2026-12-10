"""Censor-aware survival metrics with explicit training-fold censor KM.

This module implements standard IPCW estimators for right-censored outcomes.
The censoring survival curve is always fitted on a supplied training partition;
callers must not estimate it from the held-out evaluation cells.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CensoringKaplanMeier:
    """Kaplan-Meier estimate of G(t)=P(C>t), with failure events censored."""

    times: np.ndarray
    survival_after: np.ndarray

    @classmethod
    def fit(cls, time: np.ndarray, event: np.ndarray) -> "CensoringKaplanMeier":
        t = np.asarray(time, dtype=float)
        e = np.asarray(event, dtype=int)
        if t.ndim != 1 or e.shape != t.shape or len(t) == 0:
            raise ValueError("time and event must be non-empty aligned vectors")
        if not np.isfinite(t).all() or (t < 0).any() or not np.isin(e, [0, 1]).all():
            raise ValueError("invalid survival times or event indicators")
        unique = np.unique(t)
        surv = 1.0
        after = []
        for value in unique:
            at_risk = int(np.sum(t >= value))
            censored = int(np.sum((t == value) & (e == 0)))
            if at_risk:
                surv *= 1.0 - censored / at_risk
            after.append(surv)
        return cls(unique, np.asarray(after, dtype=float))

    def survival(self, query: float | np.ndarray, *, left_limit: bool = False) -> float | np.ndarray:
        """Return G(query); left-limit excludes censoring at an equal time."""
        q = np.asarray(query, dtype=float)
        side = "left" if left_limit else "right"
        indices = np.searchsorted(self.times, q, side=side) - 1
        out = np.ones_like(q, dtype=float)
        valid = indices >= 0
        out[valid] = self.survival_after[indices[valid]]
        if q.ndim == 0:
            return float(out)
        return out


def uno_c_index(time: np.ndarray, event: np.ndarray, risk: np.ndarray,
                censoring: CensoringKaplanMeier, *, tau: float | None = None,
                min_g: float = 0.05) -> tuple[float, float, int]:
    """Uno's IPCW concordance for larger scores meaning greater event risk.

    Returns (estimate, total pair weight, comparable pair count). Pairs whose
    event time has unsupported G(t-) are excluded rather than extrapolated.
    """
    t, e, r = _vectors(time, event, risk)
    numerator = denominator = 0.0
    pairs = 0
    for i in range(len(t)):
        if e[i] != 1 or (tau is not None and t[i] > tau):
            continue
        g = float(censoring.survival(t[i], left_limit=True))
        if g < min_g:
            continue
        w = 1.0 / (g * g)
        for j in range(len(t)):
            if t[j] <= t[i]:
                continue
            pairs += 1
            denominator += w
            if r[i] > r[j]: numerator += w
            elif r[i] == r[j]: numerator += 0.5 * w
    return (numerator / denominator if denominator else float("nan"), denominator, pairs)


def ipcw_brier_score(time: np.ndarray, event: np.ndarray, survival_probability: np.ndarray,
                     horizon: float, censoring: CensoringKaplanMeier,
                     *, min_g: float = 0.05) -> tuple[float, int]:
    """IPCW Brier score for predicted S_i(horizon), using fold-train G(t)."""
    t, e, s = _vectors(time, event, survival_probability)
    if not 0 <= horizon:
        raise ValueError("horizon must be non-negative")
    if (s < 0).any() or (s > 1).any():
        raise ValueError("survival probabilities must lie in [0, 1]")
    g_h = float(censoring.survival(horizon))
    if g_h < min_g:
        return float("nan"), 0
    score = 0.0
    included = 0
    for ti, ei, si in zip(t, e, s):
        if ei == 1 and ti <= horizon:
            g_event = float(censoring.survival(ti, left_limit=True))
            if g_event < min_g:
                continue
            score += si * si / g_event
            included += 1
        elif ti > horizon:
            score += (1.0 - si) ** 2 / g_h
            included += 1
        # Censored on/before the horizon: outcome is unknown, so exclude.
    if not included:
        return float("nan"), 0
    # Standard IPCW Brier uses the full evaluation cohort size in the divisor.
    return score / len(t), included


def ipcw_cumulative_dynamic_auc(time: np.ndarray, event: np.ndarray,
                                 risk_by_horizon: np.ndarray, horizon: float,
                                 censoring: CensoringKaplanMeier,
                                 *, min_g: float = 0.05) -> tuple[float, int]:
    """Cumulative/dynamic AUC using inverse censoring weights for cases/controls."""
    t, e, r = _vectors(time, event, risk_by_horizon)
    if len(t) != len(r):
        raise ValueError("risk must align with time")
    g_h = float(censoring.survival(horizon))
    if g_h < min_g:
        return float("nan"), 0
    case_idx = [i for i in range(len(t)) if e[i] == 1 and t[i] <= horizon]
    control_idx = [i for i in range(len(t)) if t[i] > horizon]
    numerator = denominator = 0.0
    pairs = 0
    for i in case_idx:
        g_i = float(censoring.survival(t[i], left_limit=True))
        if g_i < min_g: continue
        wi = 1.0 / g_i
        for j in control_idx:
            pairs += 1
            w = wi / g_h
            denominator += w
            if r[i] > r[j]: numerator += w
            elif r[i] == r[j]: numerator += 0.5 * w
    return (numerator / denominator if denominator else float("nan"), pairs)


def ipcw_observed_survival(time: np.ndarray, event: np.ndarray, horizon: float,
                           censoring: CensoringKaplanMeier,
                           *, min_g: float = 0.05) -> tuple[float, int]:
    """Hajek IPCW estimate of observed S(h), for a calibration diagnostic."""
    t, e = np.asarray(time, dtype=float), np.asarray(event, dtype=int)
    if t.ndim != 1 or e.shape != t.shape or not len(t):
        raise ValueError("time and event must be non-empty aligned vectors")
    g_h = float(censoring.survival(horizon))
    if g_h < min_g: return float("nan"), 0
    weighted_alive = total_weight = 0.0
    included = 0
    for ti, ei in zip(t, e):
        if ei == 1 and ti <= horizon:
            g = float(censoring.survival(ti, left_limit=True))
            if g < min_g: continue
            w = 1.0 / g
            total_weight += w; included += 1
        elif ti > horizon:
            w = 1.0 / g_h
            weighted_alive += w; total_weight += w; included += 1
    return (weighted_alive / total_weight if total_weight else float("nan"), included)


def integrated_brier_score(time: np.ndarray, event: np.ndarray,
                           survival_matrix: np.ndarray, horizons: np.ndarray,
                           censoring: CensoringKaplanMeier,
                           *, min_g: float = 0.05) -> tuple[float, pdict]:
    """Trapezoid IBS over supported horizons; unsupported horizons are omitted.

    Returns IBS and a details dictionary containing scores, support counts, and
    actual horizon range. At least two supported horizons are required.
    """
    h = np.asarray(horizons, dtype=float)
    s = np.asarray(survival_matrix, dtype=float)
    if s.shape != (len(time), len(h)):
        raise ValueError("survival_matrix must have shape [n_samples, n_horizons]")
    rows = []
    for col, horizon in enumerate(h):
        score, included = ipcw_brier_score(time, event, s[:, col], float(horizon), censoring, min_g=min_g)
        if np.isfinite(score): rows.append((float(horizon), score, included))
    if len(rows) < 2:
        return float("nan"), {"supported_horizons": rows, "status": "insufficient_supported_horizons"}
    rows.sort()
    hs = np.asarray([x[0] for x in rows]); bs = np.asarray([x[1] for x in rows])
    ibs = float(np.trapezoid(bs, hs) / (hs[-1] - hs[0]))
    return ibs, {"supported_horizons": rows, "status": "ok",
                 "horizon_min": float(hs[0]), "horizon_max": float(hs[-1])}


def _vectors(time: np.ndarray, event: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t, e, s = np.asarray(time, dtype=float), np.asarray(event, dtype=int), np.asarray(score, dtype=float)
    if t.ndim != 1 or e.shape != t.shape or s.shape != t.shape or len(t) == 0:
        raise ValueError("time, event and score must be non-empty aligned vectors")
    if not np.isfinite(t).all() or not np.isfinite(s).all() or (t < 0).any() or not np.isin(e, [0, 1]).all():
        raise ValueError("invalid survival inputs")
    return t, e, s


# Type alias avoids importing typing on hot metric paths.
pdict = dict[str, object]
