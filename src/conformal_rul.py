"""Small-sample split-conformal utilities for event-only RUL residuals."""
from __future__ import annotations

import math
import numpy as np


def finite_sample_absolute_quantile(residuals: np.ndarray, coverage: float) -> tuple[float, int, bool]:
    """Return split-conformal absolute residual quantile and support status.

    The `ceil((n+1)*coverage)` order statistic is used. If it exceeds n, the
    finite-sample conformal interval is unbounded and status is unavailable.
    """
    values = np.asarray(residuals, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("residuals must be a finite vector")
    if not 0 < coverage < 1:
        raise ValueError("coverage must be between zero and one")
    n = len(values)
    k = int(math.ceil((n + 1) * coverage))
    if n == 0 or k > n:
        return float("inf"), n, False
    q = float(np.sort(np.abs(values))[k - 1])
    return q, n, True


def interval_score(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray,
                   alpha: float) -> np.ndarray:
    """Winkler interval score; lower is better at nominal coverage 1-alpha."""
    y, lo, hi = np.asarray(actual, float), np.asarray(lower, float), np.asarray(upper, float)
    if y.shape != lo.shape or y.shape != hi.shape or not 0 < alpha < 1:
        raise ValueError("aligned vectors and alpha in (0,1) are required")
    if (hi < lo).any():
        raise ValueError("upper interval bound must be >= lower bound")
    return (hi - lo) + (2.0 / alpha) * (lo - y) * (y < lo) + (2.0 / alpha) * (y - hi) * (y > hi)
