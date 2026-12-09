"""Landmark-only capacity change-point and degradation-stage features."""
from __future__ import annotations

import numpy as np
import pandas as pd


STAGE_FEATURES = ["stage_global_slope_ah_per_100cy", "stage_early_slope_ah_per_100cy",
                  "stage_recent_slope_ah_per_100cy", "stage_breakpoint_fraction",
                  "stage_piecewise_sse_gain", "stage_recent_acceleration",
                  "stage_acceleration_probability"]


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.ptp(x) == 0:
        return float("nan")
    return float(np.polyfit(x, y, 1)[0] * 100.0)


def historical_stage_features(history: pd.DataFrame, landmark: int,
                              min_segment_cycles: int = 10) -> dict[str, float]:
    """Summarize observed capacity shape up to (and including) a landmark.

    The estimated break is a descriptive piecewise-linear change point, not a
    verified electrochemical phase transition. No post-landmark row is read.
    """
    if min_segment_cycles < 3:
        raise ValueError("min_segment_cycles must be at least 3")
    selected = history[(history["cycle_index"] <= landmark) &
                       (history["record_valid"] == 1)].copy()
    selected = selected[["cycle_index", "discharge_capacity_ah"]].dropna().drop_duplicates("cycle_index")
    selected = selected.sort_values("cycle_index")
    x = selected.cycle_index.to_numpy(dtype=float)
    y = selected.discharge_capacity_ah.to_numpy(dtype=float)
    result = {name: float("nan") for name in STAGE_FEATURES}
    if len(x) < 2 * min_segment_cycles + 1:
        return result
    global_slope = _slope(x, y)
    recent = _slope(x[-min(30, len(x)):], y[-min(30, len(y)):])
    best_sse, best_idx = float("inf"), None
    for idx in range(min_segment_cycles, len(x) - min_segment_cycles + 1):
        left = np.polyfit(x[:idx], y[:idx], 1)
        right = np.polyfit(x[idx:], y[idx:], 1)
        sse = float(np.square(y[:idx] - np.polyval(left, x[:idx])).sum()
                    + np.square(y[idx:] - np.polyval(right, x[idx:])).sum())
        if sse < best_sse:
            best_sse, best_idx = sse, idx
    one = np.polyfit(x, y, 1)
    one_sse = float(np.square(y - np.polyval(one, x)).sum())
    early_slope = _slope(x[:best_idx], y[:best_idx]) if best_idx else float("nan")
    gain = max(0.0, (one_sse - best_sse) / max(one_sse, 1e-12))
    # Soft acceleration proxy based on slope change, scaled to avoid a brittle
    # hard stage label. It is descriptive and is not a causal probability.
    acceleration = recent - global_slope if np.isfinite(global_slope) and np.isfinite(recent) else float("nan")
    probability = float(1.0 / (1.0 + np.exp(-np.clip(acceleration * 4.0, -40, 40)))) if np.isfinite(acceleration) else float("nan")
    result.update({"stage_global_slope_ah_per_100cy": global_slope,
                   "stage_early_slope_ah_per_100cy": early_slope,
                   "stage_recent_slope_ah_per_100cy": recent,
                   "stage_breakpoint_fraction": float(x[best_idx] / max(float(landmark), 1.0)) if best_idx else float("nan"),
                   "stage_piecewise_sse_gain": gain,
                   "stage_recent_acceleration": acceleration,
                   "stage_acceleration_probability": probability})
    return result
