"""Compact monotone trajectory alternatives for CPDT research comparisons.

Families:
* ``sqrt_linear``: existing square-root plus linear loss law.
* ``power_law``: one positive rate and a learned exponent in [0.5, 2.0].

Observation likelihood is selected per experiment and fitted using only the
training fold. This is research code; it does not replace the live CPDT model.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from cpdt_rul import gaussian_aft_nll


@dataclass(frozen=True)
class TrajectoryAlternativeConfig:
    input_dim: int
    family: str = "sqrt_linear"
    observation_likelihood: str = "gaussian"
    hidden_dim: int = 48
    dropout: float = 0.15
    nominal_capacity_ah: float = 1.1
    eol_fraction: float = 0.8
    max_rul_cycles: float = 2000.0


class MonotoneTrajectoryAlternative(nn.Module):
    """Predict positive degradation parameters and an AFT spread.

    `power_law` is monotone because its rate coefficient is positive and its
    exponent is constrained to a positive interval. Both forms permit noisy
    measured capacities around the latent, non-increasing trajectory.
    """

    def __init__(self, config: TrajectoryAlternativeConfig):
        super().__init__()
        if config.family not in {"sqrt_linear", "power_law"}:
            raise ValueError(f"Unsupported trajectory family: {config.family}")
        if config.observation_likelihood not in {"gaussian", "student_t", "heteroscedastic_gaussian"}:
            raise ValueError(f"Unsupported observation likelihood: {config.observation_likelihood}")
        self.config = config
        self.encoder = nn.Sequential(
            nn.Linear(config.input_dim, config.hidden_dim), nn.GELU(),
            nn.LayerNorm(config.hidden_dim), nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.hidden_dim), nn.GELU(),
        )
        self.rate_head = nn.Linear(config.hidden_dim, 3)
        if config.observation_likelihood == "heteroscedastic_gaussian":
            self.noise_head = nn.Linear(config.hidden_dim, 1)
        else:
            self.noise_head = None
            self.log_observation_scale = nn.Parameter(torch.tensor(math.log(0.03)))

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        encoded = self.encoder(features)
        raw = self.rate_head(encoded)
        params = {"rate": F.softplus(raw[:, 0]) + 1e-6,
                  "life_sigma": F.softplus(raw[:, 2]) + 1.0}
        if self.config.family == "sqrt_linear":
            params["rate_linear"] = F.softplus(raw[:, 1]) + 1e-6
        else:
            params["power"] = 0.5 + 1.5 * torch.sigmoid(raw[:, 1])
        if self.noise_head is not None:
            params["observation_scale"] = F.softplus(self.noise_head(encoded).squeeze(-1)) + 0.005
        else:
            params["observation_scale"] = self.log_observation_scale.exp().clamp(0.005, 0.2).expand(len(features))
        return params

    def capacity_trajectory(self, features: torch.Tensor, q0_ah: torch.Tensor,
                            delta_cycles: torch.Tensor) -> torch.Tensor:
        params = self(features)
        time = delta_cycles.clamp_min(0.0) / 100.0
        if self.config.family == "sqrt_linear":
            drop_fraction = params["rate"][:, None] * torch.sqrt(time)
            drop_fraction = drop_fraction + params["rate_linear"][:, None] * time
        else:
            drop_fraction = params["rate"][:, None] * time.clamp_min(1e-8).pow(params["power"][:, None])
            drop_fraction = torch.where(time > 0, drop_fraction, torch.zeros_like(drop_fraction))
        return (q0_ah[:, None] / self.config.nominal_capacity_ah - drop_fraction).clamp_min(0.0) * self.config.nominal_capacity_ah

    def predicted_rul(self, features: torch.Tensor, q0_ah: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        params = self(features)
        drop = (q0_ah / self.config.nominal_capacity_ah - self.config.eol_fraction).clamp_min(0.0)
        if self.config.family == "sqrt_linear":
            a, b = params["rate"], params["rate_linear"]
            u = 2.0 * drop / (a + torch.sqrt(a.square() + 4.0 * b * drop).clamp_min(1e-8))
            rul = 100.0 * u.square()
        else:
            rul = 100.0 * (drop / params["rate"].clamp_min(1e-8)).clamp_min(0.0).pow(1.0 / params["power"])
        rul = torch.where(drop <= 0, torch.zeros_like(rul), rul).clamp(max=self.config.max_rul_cycles)
        return rul, params["life_sigma"]


def observation_nll(predicted_ah: torch.Tensor, observed_ah: torch.Tensor,
                    scale: torch.Tensor, likelihood: str, nominal_ah: float = 1.1) -> torch.Tensor:
    """Per-sample masked trajectory NLL on capacity residuals in normalized units."""
    residual = (predicted_ah - observed_ah) / nominal_ah
    scale = scale[:, None].clamp(0.005, 0.2)
    if likelihood in {"gaussian", "heteroscedastic_gaussian"}:
        element = 0.5 * (residual / scale).square() + torch.log(scale) + 0.5 * math.log(2.0 * math.pi)
    elif likelihood == "student_t":
        distribution = torch.distributions.StudentT(df=4.0, loc=torch.zeros_like(residual), scale=scale)
        element = -distribution.log_prob(residual)
    else:
        raise ValueError(f"Unsupported observation likelihood: {likelihood}")
    return element


def trajectory_objective(model: MonotoneTrajectoryAlternative, features: torch.Tensor,
                         q0_ah: torch.Tensor, deltas: torch.Tensor, future_q_ah: torch.Tensor,
                         future_mask: torch.Tensor, observed_life: torch.Tensor,
                         event: torch.Tensor, survival_weight: float = 0.15) -> tuple[torch.Tensor, dict[str, float]]:
    params = model(features)
    predicted_q = model.capacity_trajectory(features, q0_ah, deltas)
    element = observation_nll(predicted_q, future_q_ah, params["observation_scale"],
                              model.config.observation_likelihood, model.config.nominal_capacity_ah)
    mask = future_mask.to(element.dtype)
    trajectory_nll = ((element * mask).sum(1) / mask.sum(1).clamp_min(1.0)).mean()
    predicted_life, life_sigma = model.predicted_rul(features, q0_ah)
    survival = gaussian_aft_nll(predicted_life, life_sigma, observed_life, event).mean()
    total = trajectory_nll + survival_weight * survival
    return total, {"total": float(total.detach()), "trajectory_nll": float(trajectory_nll.detach()),
                   "survival_nll": float(survival.detach()),
                   "observation_scale_mean": float(params["observation_scale"].mean().detach())}
