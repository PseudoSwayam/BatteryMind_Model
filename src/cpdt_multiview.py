"""Compact, mask-aware multi-view encoders for CPDT-RUL experiments.

This module is a candidate architecture, not a performance claim. Temporal
histories and voltage-capacity curves are encoded separately from operating
conditions so their incremental value can be tested by cell-wise folds.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class MultiViewConfig:
    temporal_dim: int
    curve_points: int
    operating_dim: int
    hidden_dim: int = 24
    dropout: float = .2
    nominal_capacity_ah: float = 1.1
    eol_fraction: float = .8
    max_rul_cycles: float = 5000.


class MultiViewCPDTRUL(nn.Module):
    """GRU history, per-cycle Q(V) CNN, operating encoder and gated fusion."""

    def __init__(self, config: MultiViewConfig):
        super().__init__()
        self.config = config
        h = config.hidden_dim
        self.temporal_encoder = nn.GRU(config.temporal_dim, h, batch_first=True)
        self.curve_encoder = nn.Sequential(
            nn.Conv1d(2, 8, kernel_size=3, padding=1), nn.GELU(),
            nn.Conv1d(8, 8, kernel_size=3, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(8, h), nn.GELU(),
        )
        self.operating_encoder = nn.Sequential(
            nn.Linear(config.operating_dim, h), nn.GELU(), nn.Dropout(config.dropout),
            nn.Linear(h, h), nn.GELU(),
        )
        self.view_gate = nn.Sequential(nn.Linear(h * 3 + 3, h * 3), nn.Softmax(dim=-1))
        self.fusion = nn.Sequential(nn.Linear(h * 3, h), nn.LayerNorm(h), nn.GELU(),
                                    nn.Dropout(config.dropout), nn.Linear(h, h), nn.GELU())
        self.cycle_fusion = nn.Sequential(nn.Linear(h * 2, h), nn.GELU(), nn.Dropout(config.dropout))
        self.rate_head = nn.Linear(h, 3)
        self.curve_decoder = nn.Linear(h, config.curve_points)
        self.next_cycle_head = nn.Linear(h, 1)

    def forward(self, temporal: torch.Tensor, curves: torch.Tensor, operating: torch.Tensor,
                valid_mask: torch.Tensor, curve_observed_mask: torch.Tensor | None = None,
                view_enabled: tuple[bool, bool, bool] = (True, True, True)) -> dict[str, torch.Tensor]:
        if temporal.ndim != 3 or curves.ndim != 3 or valid_mask.ndim != 2:
            raise ValueError("Expected temporal/curve [batch, cycles, features] and mask [batch, cycles]")
        valid = valid_mask.bool()
        lengths = valid.sum(1)
        if torch.any(lengths < 1):
            raise ValueError("Every history must contain at least one valid cycle")
        if curve_observed_mask is None:
            curve_observed_mask = torch.isfinite(curves)
        clean_curves = torch.nan_to_num(curves)
        curve_inputs = torch.stack([clean_curves, curve_observed_mask.to(curves.dtype)], dim=2)
        b, cycles, _, points = curve_inputs.shape
        flat = curve_inputs.reshape(b * cycles, 2, points)
        cycle_curve = self.curve_encoder(flat).reshape(b, cycles, -1)
        curve_valid = curve_observed_mask.any(dim=-1) & valid
        weights = curve_valid.to(temporal.dtype).unsqueeze(-1)
        curve_view = (cycle_curve * weights).sum(1) / weights.sum(1).clamp_min(1.)

        temporal_clean = torch.nan_to_num(temporal)
        packed = nn.utils.rnn.pack_padded_sequence(temporal_clean, lengths.cpu(), batch_first=True,
                                                   enforce_sorted=False)
        packed_out, _ = self.temporal_encoder(packed)
        temporal_out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True,
                                                            total_length=cycles)
        temporal_view = temporal_out[torch.arange(b, device=temporal.device), lengths.to(temporal.device)-1]
        op_view = self.operating_encoder(torch.nan_to_num(operating))
        availability = torch.stack([
            torch.ones(b, device=temporal.device, dtype=temporal.dtype),
            curve_valid.any(1).to(temporal.dtype),
            torch.isfinite(operating).any(1).to(temporal.dtype),
        ], dim=1)
        enabled = torch.as_tensor(view_enabled, device=temporal.device, dtype=temporal.dtype).unsqueeze(0)
        availability = availability * enabled
        temporal_view = temporal_view * enabled[:, 0:1]
        curve_view = curve_view * enabled[:, 1:2]
        op_view = op_view * enabled[:, 2:3]
        joined = torch.cat([temporal_view, curve_view, op_view, availability], dim=1)
        gates = self.view_gate(joined).reshape(b, 3, -1)
        view_available = availability.bool()
        gates = gates * view_available.unsqueeze(-1).to(gates.dtype)
        gates = gates / gates.sum(dim=1, keepdim=True).clamp_min(1e-8)
        views = torch.stack([temporal_view, curve_view, op_view], dim=1) * gates
        fused = self.fusion(views.flatten(1))
        cycle_states = self.cycle_fusion(torch.cat([temporal_out, cycle_curve], dim=-1))
        raw = self.rate_head(fused)
        params = {"rate_sqrt": F.softplus(raw[:, 0]) + 1e-6,
                  "rate_linear": F.softplus(raw[:, 1]) + 1e-6,
                  "life_sigma": F.softplus(raw[:, 2]) + 1.0}
        params["curve_reconstruction"] = self.curve_decoder(cycle_states)
        params["next_cycle_capacity"] = self.next_cycle_head(temporal_out).squeeze(-1)
        params["temporal_states"] = temporal_out
        params["fused_representation"] = fused
        return params

    def capacity_trajectory(self, inputs: tuple[torch.Tensor, ...], q0_ah: torch.Tensor,
                            delta_cycles: torch.Tensor) -> torch.Tensor:
        params = self(*inputs)
        d = delta_cycles.clamp_min(0.) / 100.
        loss = params["rate_sqrt"][:, None] * torch.sqrt(d) + params["rate_linear"][:, None] * d
        return (q0_ah[:, None] / self.config.nominal_capacity_ah - loss).clamp_min(0.) * self.config.nominal_capacity_ah

    def predicted_rul(self, inputs: tuple[torch.Tensor, ...], q0_ah: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        params = self(*inputs)
        drop = (q0_ah / self.config.nominal_capacity_ah - self.config.eol_fraction).clamp_min(0.)
        a, b = params["rate_sqrt"], params["rate_linear"]
        u = 2. * drop / (a + torch.sqrt(a.square() + 4. * b * drop).clamp_min(1e-8))
        rul = (100. * u.square()).clamp(max=self.config.max_rul_cycles)
        return torch.where(q0_ah <= self.config.nominal_capacity_ah*self.config.eol_fraction,
                           torch.zeros_like(rul), rul), params["life_sigma"]


def masked_reconstruction_loss(prediction: torch.Tensor, target: torch.Tensor,
                               masked_positions: torch.Tensor, valid_positions: torch.Tensor) -> torch.Tensor:
    """MSE only on intentionally masked, valid curve values."""
    mask = masked_positions.bool() & valid_positions.bool() & torch.isfinite(target)
    if not mask.any():
        return prediction.sum() * 0.
    return F.smooth_l1_loss(prediction[mask], target[mask])


def next_cycle_loss(prediction: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Next-cycle auxiliary loss; invalid/padded targets do not contribute."""
    mask = valid_mask.bool() & torch.isfinite(target)
    if not mask.any():
        return prediction.sum() * 0.
    return F.smooth_l1_loss(prediction[mask], target[mask])
