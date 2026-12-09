"""Censor-aware, monotone degradation trajectories for battery RUL.

The network predicts a non-negative, cell-conditional degradation law. Latent
capacity follows ``q(dt) = q0 - a*sqrt(dt/100) - b*(dt/100)``. Measured
capacity is allowed to fluctuate around that latent trajectory; only the latent
mean is constrained to decrease. Event and right-censor observations enter a
Gaussian accelerated-life likelihood on the threshold-crossing time.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class CPDTConfig:
    input_dim: int
    hidden_dim: int = 48
    dropout: float = 0.15
    nominal_capacity_ah: float = 1.1
    eol_fraction: float = 0.8
    max_rul_cycles: float = 5000.0
    trajectory_weight: float = 1.0
    survival_weight: float = 0.15
    rate_smoothness_weight: float = 1e-4


class CPDTRUL(nn.Module):
    """Small MLP predicts positive trajectory coefficients and life spread."""

    def __init__(self, config: CPDTConfig):
        super().__init__()
        self.config = config
        self.encoder = nn.Sequential(
            nn.Linear(config.input_dim, config.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(config.hidden_dim),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.GELU(),
        )
        self.rate_head = nn.Linear(config.hidden_dim, 3)

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        raw = self.rate_head(self.encoder(features))
        # a and b are fractional capacity loss per sqrt(100 cycles) and per
        # 100 cycles, respectively. The third output is residual-life spread.
        return {
            "rate_sqrt": F.softplus(raw[..., 0]) + 1e-6,
            "rate_linear": F.softplus(raw[..., 1]) + 1e-6,
            "life_sigma": F.softplus(raw[..., 2]) + 1.0,
        }

    def capacity_trajectory(
        self, features: torch.Tensor, q0_ah: torch.Tensor, delta_cycles: torch.Tensor
    ) -> torch.Tensor:
        params = self(features)
        d = delta_cycles.clamp_min(0.0) / 100.0
        loss_fraction = params["rate_sqrt"][:, None] * torch.sqrt(d)
        loss_fraction += params["rate_linear"][:, None] * d
        q0_fraction = q0_ah / self.config.nominal_capacity_ah
        return (q0_fraction[:, None] - loss_fraction).clamp_min(0.0) * self.config.nominal_capacity_ah

    def predicted_rul(self, features: torch.Tensor, q0_ah: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return analytic latent threshold crossing and predicted spread."""
        params = self(features)
        drop = (q0_ah / self.config.nominal_capacity_ah - self.config.eol_fraction).clamp_min(0.0)
        a, b = params["rate_sqrt"], params["rate_linear"]
        # For u=sqrt(dt/100): b*u^2 + a*u - drop = 0.
        u = 2.0 * drop / (a + torch.sqrt(a.square() + 4.0 * b * drop).clamp_min(1e-8))
        rul = (100.0 * u.square()).clamp(max=self.config.max_rul_cycles)
        already_eol = q0_ah <= self.config.eol_fraction * self.config.nominal_capacity_ah
        return torch.where(already_eol, torch.zeros_like(rul), rul), params["life_sigma"]


def cpdt_loss(
    model: CPDTRUL,
    features: torch.Tensor,
    q0_ah: torch.Tensor,
    deltas: torch.Tensor,
    future_capacity_ah: torch.Tensor,
    future_mask: torch.Tensor,
    remaining_observed: torch.Tensor,
    event: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Joint trajectory and event/censor loss, with equalized sample weights.

    Trajectory loss is averaged over valid future observations per landmark
    before averaging samples, preventing long-lived cells from dominating just
    because they have more cycles. Event rows use Gaussian log density; censored
    rows use the right-tail likelihood P(T > censor time).
    """
    params = model(features)
    pred_q = model.capacity_trajectory(features, q0_ah, deltas)
    q_norm = model.config.nominal_capacity_ah
    residual = (pred_q - future_capacity_ah) / q_norm
    mask = future_mask.to(residual.dtype)
    per_sample = (F.huber_loss(residual, torch.zeros_like(residual), reduction="none", delta=0.02) * mask).sum(1)
    per_sample = per_sample / mask.sum(1).clamp_min(1.0)
    trajectory_loss = per_sample.mean()

    q0_fraction = q0_ah / q_norm
    drop = (q0_fraction - model.config.eol_fraction).clamp_min(0.0)
    a, b = params["rate_sqrt"], params["rate_linear"]
    u = 2.0 * drop / (a + torch.sqrt(a.square() + 4.0 * b * drop).clamp_min(1e-8))
    predicted_life = 100.0 * u.square()
    sigma = params["life_sigma"].clamp(1.0, 3000.0)
    survival_nll = gaussian_aft_nll(predicted_life, sigma, remaining_observed, event).mean()

    smoothness = (a.square() + b.square()).mean()
    total = (model.config.trajectory_weight * trajectory_loss
             + model.config.survival_weight * survival_nll
             + model.config.rate_smoothness_weight * smoothness)
    stats = {"total": float(total.detach()), "trajectory": float(trajectory_loss.detach()),
             "survival": float(survival_nll.detach()), "rate_regularizer": float(smoothness.detach())}
    return total, stats


def gaussian_aft_nll(
    predicted_life: torch.Tensor,
    sigma: torch.Tensor,
    observed_time: torch.Tensor,
    event: torch.Tensor,
) -> torch.Tensor:
    """Gaussian AFT negative log likelihood for event and right-censor rows.

    Event observations use ``-log f(t)``. Right-censored observations use
    ``-log S(t)`` and therefore contribute a survival lower bound rather than
    being mislabeled as failures at their censoring time.
    """
    sigma = sigma.clamp_min(1e-4)
    z = (observed_time - predicted_life) / sigma
    event_nll = 0.5 * z.square() + torch.log(sigma) + 0.5 * np.log(2.0 * np.pi)
    censor_nll = -torch.special.log_ndtr(-z).clamp(min=-30.0, max=0.0)
    return torch.where(event > 0.5, event_nll, censor_nll)


def extract_qv_curve_features(row: Any, voltage_grid: np.ndarray | None = None) -> dict[str, float]:
    """Derive robust curve-shape features from existing MATR Q(V) columns.

    The existing Q(V) samples are on a fixed voltage grid. Finite differences
    approximate dQ/dV; duplicate/nonfinite points and short curves are handled
    conservatively. This is feature extraction, not a claim of measured SOC.
    """
    if voltage_grid is None:
        voltage_grid = np.arange(2.0, 3.61, 0.2)
    qcols = [f"q_at_{v:.1f}v_ah" for v in voltage_grid]
    values = np.asarray([getattr(row, c, np.nan) for c in qcols], dtype=float)
    valid = np.isfinite(values)
    v, q = voltage_grid[valid], values[valid]
    out = {"qv_curve_span_ah": np.nan, "qv_curve_slope_mean": np.nan,
           "qv_curve_curvature_mean": np.nan, "dq_dv_peak_v": np.nan,
           "dq_dv_peak_ah_per_v": np.nan, "dq_dv_area": np.nan,
           "dv_dq_peak_ah": np.nan, "dv_dq_peak_v_per_ah": np.nan,
           "dv_dq_area": np.nan}
    if len(q) < 4:
        return out
    # A light three-point median filter suppresses isolated quantization spikes.
    q_smooth = q.copy()
    for i in range(1, len(q) - 1):
        q_smooth[i] = np.median(q[i - 1:i + 2])
    dq_dv = np.gradient(q_smooth, v)
    curvature = np.gradient(dq_dv, v)
    peak = int(np.argmax(np.abs(dq_dv)))
    # dV/dQ is unstable when neighbouring capacity samples are nearly equal.
    # Remove duplicate/non-increasing Q points before differentiating.
    order_q = np.argsort(q_smooth, kind="stable")
    q_sorted, v_sorted = q_smooth[order_q], v[order_q]
    # Resolution below 0.01 Ah is treated as duplicate/noise for dV/dQ. This
    # prevents tiny quantisation steps from generating physically meaningless
    # derivative spikes.
    keep = np.r_[True, np.diff(q_sorted) >= 0.01]
    q_unique, v_unique = q_sorted[keep], v_sorted[keep]
    if len(q_unique) >= 4:
        dv_dq = np.gradient(v_unique, q_unique)
        dv_dq_peak = int(np.argmax(np.abs(dv_dq)))
        dv_dq_area = float(np.trapezoid(np.abs(dv_dq), q_unique))
    else:
        dv_dq = np.asarray([], dtype=float)
        dv_dq_peak = 0
        dv_dq_area = np.nan
    out.update({
        "qv_curve_span_ah": float(np.nanmax(q_smooth) - np.nanmin(q_smooth)),
        "qv_curve_slope_mean": float(np.nanmean(dq_dv)),
        "qv_curve_curvature_mean": float(np.nanmean(np.abs(curvature))),
        "dq_dv_peak_v": float(v[peak]),
        "dq_dv_peak_ah_per_v": float(dq_dv[peak]),
        "dq_dv_area": float(np.trapezoid(np.abs(dq_dv), v)),
        "dv_dq_peak_ah": float(q_unique[dv_dq_peak]) if len(dv_dq) else np.nan,
        "dv_dq_peak_v_per_ah": float(dv_dq[dv_dq_peak]) if len(dv_dq) else np.nan,
        "dv_dq_area": dv_dq_area,
    })
    return out


def first_threshold_crossing(
    cycles: Sequence[float], health: Sequence[float], threshold: float
) -> float | None:
    """Return the first linearly interpolated threshold crossing cycle.

    The inputs are modelled latent health values. No monotonicity is imposed on
    observed measurements; callers may pass any sequence for this utility.
    """
    x = np.asarray(cycles, dtype=float)
    y = np.asarray(health, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) == 0:
        return None
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    if y[0] <= threshold:
        return float(x[0])
    indices = np.flatnonzero(y[1:] <= threshold)
    if not len(indices):
        return None
    j = int(indices[0])
    y0, y1 = y[j], y[j + 1]
    if y0 == y1:
        return float(x[j + 1])
    fraction = (y0 - threshold) / (y0 - y1)
    return float(x[j] + fraction * (x[j + 1] - x[j]))


def remaining_life_from_crossing(current_cycle: float, eol_cycle: float | None) -> float | None:
    """Convert an absolute EOL crossing to RUL, preserving no-crossing as None."""
    if eol_cycle is None or not np.isfinite(eol_cycle):
        return None
    return max(0.0, float(eol_cycle) - float(current_cycle))


def sample_future_trajectories(
    model: CPDTRUL,
    features: torch.Tensor,
    q0_ah: float,
    current_cycle: int,
    *,
    horizon_cycles: int = 2000,
    step_cycles: int = 10,
    samples: int = 64,
) -> dict[str, Any]:
    """Generate dropout trajectories and threshold-crossing estimates.

    The quantiles are an uncalibrated Monte Carlo-dropout spread, not a
    conformal interval or calibrated failure probability. No crossing within
    the requested horizon is returned as a status and is not converted to a
    fabricated large RUL.
    """
    if samples < 2 or horizon_cycles < step_cycles or step_cycles < 1:
        raise ValueError("Require >=2 samples and a positive forecast horizon/step")
    device = next(model.parameters()).device
    delta = torch.arange(step_cycles, horizon_cycles + 1, step_cycles,
                         dtype=torch.float32, device=device).unsqueeze(0)
    x = features.reshape(1, -1).to(device)
    q0 = torch.tensor([float(q0_ah)], dtype=torch.float32, device=device)
    threshold = model.config.nominal_capacity_ah * model.config.eol_fraction
    prior_mode = model.training
    model.train()  # Keep dropout active for epistemic sampling.
    curves: list[np.ndarray] = []
    rul_samples: list[float] = []
    try:
        with torch.no_grad():
            for _ in range(samples):
                curve = model.capacity_trajectory(x, q0, delta)[0].detach().cpu().numpy()
                crossing = first_threshold_crossing(
                    np.r_[float(current_cycle), float(current_cycle) + delta.cpu().numpy()[0]],
                    np.r_[float(q0_ah), curve], threshold,
                )
                curves.append(curve)
                if crossing is not None:
                    rul_samples.append(max(0.0, crossing - current_cycle))
    finally:
        model.train(prior_mode)
    curves_np = np.asarray(curves, dtype=float)
    crossing_rate = len(rul_samples) / samples
    result: dict[str, Any] = {
        "cycles": (int(current_cycle) + delta.cpu().numpy()[0]).astype(int).tolist(),
        "capacity_median_ah": np.median(curves_np, axis=0).tolist(),
        "capacity_p10_ah": np.quantile(curves_np, .1, axis=0).tolist(),
        "capacity_p90_ah": np.quantile(curves_np, .9, axis=0).tolist(),
        "crossing_fraction_within_horizon": float(crossing_rate),
        "samples": int(samples),
        "uncertainty_method": "Monte Carlo dropout; uncalibrated",
        "eol_threshold_ah": float(threshold),
    }
    if len(rul_samples) / samples < .8:
        result.update({"status": "no_reliable_crossing_within_horizon", "rul_median_cycles": None,
                      "rul_p10_cycles": None, "rul_p90_cycles": None,
                      "eol_crossing_cycle_median": None})
    else:
        rul = np.asarray(rul_samples, dtype=float)
        median_rul = float(np.median(rul))
        result.update({"status": "estimated", "rul_median_cycles": median_rul,
                       "rul_p10_cycles": float(np.quantile(rul, .1)),
                       "rul_p90_cycles": float(np.quantile(rul, .9)),
                       "eol_crossing_cycle_median": float(current_cycle + median_rul)})
    return result


def numpy_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Small dependency-free metric helper for per-cell RUL outputs."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    y = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    return {"mae": float(mean_absolute_error(y, p)),
            "rmse": float(np.sqrt(mean_squared_error(y, p))),
            "r2": float(r2_score(y, p)) if len(y) > 1 else float("nan")}

