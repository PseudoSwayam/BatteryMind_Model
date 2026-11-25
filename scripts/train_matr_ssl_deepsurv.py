"""Self-supervised CNN-LSTM + DeepSurv for the MATR Severson cells.

This is a standalone three-phase research pipeline:
  1. Read the MATLAB v7.3/HDF5 batches and build [124, 100, 256, 4] curves.
  2. Pretrain a convolutional/LSTM autoencoder on each training fold's first
     50 cycles, then calibrate a Mahalanobis reconstruction-error detector.
  3. Freeze that encoder and fit a Cox/DeepSurv risk head, using both events
     and right-censored cells. Evaluate with cell-grouped 5-fold CV.

The script deliberately requires CUDA device cuda:0 and does not fall back to
CPU. On this machine that CUDA ordinal is the NVIDIA RTX 5060 (Windows GPU 1).
The first 50 cycles are treated as a nominally healthy pretraining window; the
dataset has no sensor-fault annotations to verify that assumption.

Run from the project root:
    .venv/Scripts/python.exe scripts/train_matr_ssl_deepsurv.py

Optional runtime controls:
    --ae-epochs 20 --survival-epochs 100 --batch-size 2 --num-workers 2
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import scipy.interpolate
import torch
from sklearn.covariance import LedoitWolf
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "dataset" / "raw" / "MATR_Severson_2019_LFP"
PROCESSED_DIR = ROOT / "dataset" / "processed" / "ssl_deepsurv"
MODEL_DIR = ROOT / "models" / "matr" / "self_supervised_deepsurv"
RESULT_DIR = ROOT / "results" / "metrics" / "self_supervised_deepsurv"
REPORT_DIR = ROOT / "results" / "reports"
PLOT_DIR = ROOT / "results" / "plots" / "self_supervised_deepsurv"
LOG = logging.getLogger("batterymind.ssl_deepsurv")

BATCH_FILES = {
    "2017-05-12": "2017-05-12_batchdata_updated_struct_errorcorrect.mat",
    "2017-06-30": "2017-06-30_batchdata_updated_struct_errorcorrect.mat",
    "2018-04-12": "2018-04-12_batchdata_updated_struct_errorcorrect.mat",
}
FEATURES = ("V", "I", "T", "discharge_dQdV")
CANONICAL_EARLY_EXCLUSIONS = {9, 11, 13, 14, 23}
JUNE_CONTINUATIONS = {8: 1, 9: 2, 10: 3, 16: 4, 17: 5}
NOISY_2018_POST_CAP = {3, 40, 41}
CHANNEL_46_ROW = 38
SEED = 42
DEVICE = torch.device("cuda:0")


@dataclass(frozen=True)
class Config:
    time_steps: int = 256
    cycles: int = 100
    healthy_cycles: int = 50
    n_splits: int = 5
    batch_size: int = 4
    num_workers: int = min(2, max(0, (os.cpu_count() or 2) // 2))
    ae_epochs: int = 20
    survival_epochs: int = 100
    ae_patience: int = 5
    survival_patience: int = 12
    learning_rate: float = 1e-3
    survival_learning_rate: float = 2e-3
    weight_decay: float = 1e-4
    anomaly_quantile: float = 0.99
    injected_spike_c: float = 15.0
    injected_cycle_fraction: float = 0.20


def _seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Avoid workspace-heavy autotuned kernels on Windows/WDDM's 8 GB GPU.
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Install a CUDA 13.0+ PyTorch build and verify "
            "the NVIDIA driver before running this RTX 5060 pipeline."
        )
    if torch.cuda.device_count() < 1:
        raise RuntimeError("No CUDA device found for the required cuda:0 run.")
    name = torch.cuda.get_device_name(0)
    LOG.info(
        "Using cuda:0: %s; capability=%s", name, torch.cuda.get_device_capability(0)
    )
    if "5060" not in name:
        raise RuntimeError(f"Expected RTX 5060 on cuda:0, found {name!r}.")


def _resolve_ref(handle: h5py.File, reference: Any) -> h5py.Dataset | h5py.Group | None:
    """Dereference MATLAB v7.3 references without loading a whole batch."""
    if not reference:
        return None
    try:
        obj_id = h5py.h5r.dereference(reference, handle.id)
        if isinstance(obj_id, h5py.h5d.DatasetID):
            return h5py.Dataset(obj_id)
        if isinstance(obj_id, h5py.h5g.GroupID):
            return h5py.Group(obj_id)
    except (TypeError, ValueError, KeyError):
        return None
    return None


def _cell_obj(
    handle: h5py.File, field: str, row: int
) -> h5py.Dataset | h5py.Group | None:
    return _resolve_ref(handle, handle["batch"][field][row, 0])


def _matlab_numeric(obj: Any) -> np.ndarray:
    """Read a MATLAB struct field/cell reference as a finite numeric vector."""
    if isinstance(obj, h5py.Dataset) and not obj.attrs.get("MATLAB_empty", 0):
        try:
            return np.asarray(obj[...], dtype=np.float64).reshape(-1)
        except (TypeError, ValueError, OSError):
            return np.empty(0, dtype=np.float64)
    return np.empty(0, dtype=np.float64)


def _field_vector(
    handle: h5py.File, parent: h5py.Group, field: str, index: int
) -> np.ndarray:
    if field not in parent:
        return np.empty(0, dtype=np.float64)
    item = parent[field]
    if isinstance(item, h5py.Dataset) and item.dtype == h5py.ref_dtype:
        if index >= item.shape[0]:
            return np.empty(0, dtype=np.float64)
        return _matlab_numeric(_resolve_ref(handle, item[index, 0]))
    if isinstance(item, h5py.Dataset):
        arr = _matlab_numeric(item)
        return (
            arr[index : index + 1]
            if index < len(arr)
            else np.empty(0, dtype=np.float64)
        )
    return np.empty(0, dtype=np.float64)


def _resample_curve(values: np.ndarray, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate one irregular-length curve to n_steps, preserving missingness."""
    curve = np.full(n_steps, np.nan, dtype=np.float32)
    observed = np.zeros(n_steps, dtype=bool)
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    valid = np.isfinite(values)
    if valid.sum() < 2:
        return curve, observed
    x = np.linspace(0.0, 1.0, len(values))[valid]
    y = values[valid]
    unique_x, inverse = np.unique(x, return_inverse=True)
    if len(unique_x) < 2:
        return curve, observed
    unique_y = np.bincount(inverse, weights=y) / np.bincount(inverse)
    target_x = np.linspace(0.0, 1.0, n_steps)
    interp = scipy.interpolate.interp1d(
        unique_x,
        unique_y,
        kind="linear",
        bounds_error=False,
        fill_value=(unique_y[0], unique_y[-1]),
        assume_sorted=True,
    )
    curve[:] = interp(target_x).astype(np.float32)
    observed[:] = True
    return curve, observed


def _summary_arrays(handle: h5py.File, row: int) -> dict[str, np.ndarray]:
    summary = _cell_obj(handle, "summary", row)
    if not isinstance(summary, h5py.Group):
        raise ValueError(f"Row {row + 1}: missing summary MATLAB structure")
    arrays: dict[str, np.ndarray] = {}
    for name in summary.keys():
        if isinstance(summary[name], h5py.Dataset):
            arrays[name] = _matlab_numeric(summary[name])
    return arrays


def _cycle_group(handle: h5py.File, row: int) -> h5py.Group:
    obj = _cell_obj(handle, "cycles", row)
    if not isinstance(obj, h5py.Group):
        raise ValueError(f"Row {row + 1}: missing cycles MATLAB structure")
    return obj


def _load_curve_arrays(
    handle: h5py.File, row: int, source_index: int
) -> dict[str, np.ndarray]:
    cycles = _cycle_group(handle, row - 1)
    return {
        name: _field_vector(handle, cycles, name, source_index) for name in FEATURES
    }


def _source_records(path: Path, batch_id: str) -> list[dict[str, Any]]:
    """Read cycle metadata and requested raw arrays for each cell in one batch."""
    records: list[dict[str, Any]] = []
    with h5py.File(path, "r") as handle:
        batch = handle["batch"]
        expected = {"cycles", "summary", "channel_id"}
        if not expected.issubset(batch.keys()):
            raise ValueError(
                f"{path.name} lacks fields {sorted(expected - set(batch.keys()))}"
            )
        n_cells = int(batch["cycles"].shape[0])
        for row in range(n_cells):
            summary = _summary_arrays(handle, row)
            cycle_numbers = summary.get("cycle", np.empty(0))
            qd = summary.get("QDischarge", np.empty(0))
            channel = _matlab_numeric(_cell_obj(handle, "channel_id", row))
            channel_id = int(channel[0]) if len(channel) else row + 1
            cells: list[dict[str, Any]] = []
            for index, cycle_number in enumerate(cycle_numbers):
                # MATLAB cycle number is an integer but keep it as an integer key.
                cells.append(
                    {
                        "cycle": int(round(float(cycle_number))),
                        "q_discharge": float(qd[index]) if index < len(qd) else np.nan,
                        "source_index": index,
                        "features": None,
                    }
                )
            records.append(
                {
                    "batch_id": batch_id,
                    "row": row + 1,
                    "channel_id": channel_id,
                    "cycles": cells,
                    "max_source_cycle": max((c["cycle"] for c in cells), default=0),
                    "final_qd": next(
                        (
                            c["q_discharge"]
                            for c in sorted(
                                cells, key=lambda c: c["cycle"], reverse=True
                            )
                            if np.isfinite(c["q_discharge"])
                        ),
                        np.nan,
                    ),
                }
            )
    LOG.info("Parsed %s: %d cell rows", path.name, len(records))
    return records


def _published_cells(batches: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Apply the authors' 124-cell selection and five June continuation merges."""
    selected: list[dict[str, Any]] = []
    may = batches["2017-05-12"]
    june = batches["2017-06-30"]
    april = batches["2018-04-12"]
    for cell in may:
        if cell["row"] not in CANONICAL_EARLY_EXCLUSIONS:
            cell["cell_id"] = f"2017-05-12:row{cell['row']:03d}"
            cell["segments"] = [(cell, 0)]
            selected.append(cell)

    # Append the five known June continuation records to May rows 1..5.
    may_by_row = {cell["row"]: cell for cell in may}
    for june_row, may_row in JUNE_CONTINUATIONS.items():
        if may_row in CANONICAL_EARLY_EXCLUSIONS:
            continue
        target = may_by_row[may_row]
        target_id = f"2017-05-12:row{may_row:03d}"
        target["cell_id"] = target_id
        target["segments"] = [(target, 0)]
        continuation = next(cell for cell in june if cell["row"] == june_row)
        offset = max((c["cycle"] for c in target["cycles"]), default=0)
        target["segments"].append((continuation, offset))

    merged_target_ids = {
        f"2017-05-12:row{may_row:03d}"
        for may_row in JUNE_CONTINUATIONS.values()
        if may_row not in CANONICAL_EARLY_EXCLUSIONS
    }
    existing = {c["cell_id"] for c in selected}
    for cell in may:
        cid = f"2017-05-12:row{cell['row']:03d}"
        if cell["row"] not in CANONICAL_EARLY_EXCLUSIONS and cid not in existing:
            cell["cell_id"] = cid
            cell["segments"] = [(cell, 0)]
            selected.append(cell)
    for cell in june:
        if cell["row"] not in JUNE_CONTINUATIONS:
            cell["cell_id"] = f"2017-06-30:row{cell['row']:03d}"
            cell["segments"] = [(cell, 0)]
            selected.append(cell)

    # The paper's MATLAB loader removes channel 46 (source row 38), then two
    # high-final-capacity cells, then three noisy positions in the reduced list.
    april_after_capacity: list[dict[str, Any]] = []
    for cell in april:
        if cell["row"] == CHANNEL_46_ROW:
            continue
        if np.isfinite(cell["final_qd"]) and cell["final_qd"] > 0.885:
            continue
        april_after_capacity.append(cell)
    for index, cell in enumerate(april_after_capacity, start=1):
        if index in NOISY_2018_POST_CAP:
            continue
        cell["cell_id"] = f"2018-04-12:row{cell['row']:03d}"
        cell["segments"] = [(cell, 0)]
        selected.append(cell)

    # Ensure previously selected May cells with a continuation use both segments.
    for cell in selected:
        if (
            cell["batch_id"] == "2017-05-12"
            and cell["row"] in JUNE_CONTINUATIONS.values()
        ):
            target_row = cell["row"]
            continuation_row = next(
                j for j, m in JUNE_CONTINUATIONS.items() if m == target_row
            )
            continuation = next(j for j in june if j["row"] == continuation_row)
            if len(cell.get("segments", [])) == 1:
                offset = max((c["cycle"] for c in cell["cycles"]), default=0)
                cell["segments"].append((continuation, offset))
    # Some selected source record dictionaries were mutated in-place; rebuild
    # IDs/segments consistently and remove duplicate row references.
    unique: dict[str, dict[str, Any]] = {}
    for cell in selected:
        unique[cell["cell_id"]] = cell
    result = list(unique.values())
    if len(result) != 124:
        raise ValueError(
            f"Author-defined cohort selection should yield 124 cells, "
            f"got {len(result)}. "
            "Check raw file versions and source-loader selection rules."
        )
    if len(merged_target_ids) != 5:
        raise RuntimeError("Internal continuation mapping error.")
    return sorted(result, key=lambda cell: cell["cell_id"])


def prepare_data(config: Config) -> dict[str, Any]:
    """Phase 1: parse raw MAT files, build curves, targets, and masks."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    batches: dict[str, list[dict[str, Any]]] = {}
    validation_rows = []
    for batch_id, filename in BATCH_FILES.items():
        path = RAW_DIR / filename
        if not path.is_file() or path.stat().st_size < 1_000_000:
            raise FileNotFoundError(
                f"Missing/implausibly small MATR source file: {path}"
            )
        with h5py.File(path, "r") as handle:
            if "batch" not in handle:
                raise ValueError(f"No MATLAB batch structure in {filename}")
        batches[batch_id] = _source_records(path, batch_id)
        validation_rows.append(
            {
                "file": filename,
                "status": "valid v7.3/HDF5; batch structure readable",
                "size_bytes": path.stat().st_size,
                "raw_cell_rows": len(batches[batch_id]),
            }
        )
    cells = _published_cells(batches)
    cell_ids = [c["cell_id"] for c in cells]
    if len(set(cell_ids)) != 124:
        raise ValueError("Canonical cell IDs are not unique.")

    tensor = np.full(
        (124, config.cycles, config.time_steps, 4), np.nan, dtype=np.float32
    )
    observed = np.zeros_like(tensor, dtype=bool)
    cycle_mask = np.zeros((124, config.cycles), dtype=bool)
    target_time = np.zeros(124, dtype=np.float32)
    event = np.zeros(124, dtype=np.int64)
    metadata_rows = []

    # Open each HDF5 batch once. The raw waveform payloads are loaded lazily for
    # only the selected cells' first 100 cycles, avoiding a full-dataset copy.
    handles = {
        batch_id: h5py.File(RAW_DIR / filename, "r")
        for batch_id, filename in BATCH_FILES.items()
    }
    cycle_groups: dict[tuple[str, int], h5py.Group] = {}
    for batch_id, records in batches.items():
        handle = handles[batch_id]
        for record in records:
            cycle_groups[(batch_id, record["row"])] = _cycle_group(
                handle, record["row"] - 1
            )

    for cell_index, cell in enumerate(cells):
        canonical_cycles: list[dict[str, Any]] = []
        for segment, offset in cell["segments"]:
            for record in segment["cycles"]:
                canonical_cycles.append(
                    {
                        "cycle": record["cycle"] + offset,
                        "q_discharge": record["q_discharge"],
                        "features": None,
                        "source_batch_id": segment["batch_id"],
                        "source_row": segment["row"],
                        "source_index": record["source_index"],
                    }
                )
        canonical_cycles.sort(key=lambda row: row["cycle"])
        # Duplicate cycle keys from malformed segments are not silently combined.
        seen_cycles: set[int] = set()
        deduplicated = []
        for record in canonical_cycles:
            if record["cycle"] in seen_cycles:
                continue
            seen_cycles.add(record["cycle"])
            deduplicated.append(record)
        canonical_cycles = deduplicated
        maximum_observed = max((r["cycle"] for r in canonical_cycles), default=0)
        eol_cycles = [
            r["cycle"]
            for r in canonical_cycles
            if r["cycle"] > 1
            and np.isfinite(r["q_discharge"])
            and r["q_discharge"] > 0
            and r["q_discharge"] < 0.88
        ]
        if eol_cycles:
            event[cell_index] = 1
            target_time[cell_index] = float(min(eol_cycles))
        else:
            event[cell_index] = 0
            target_time[cell_index] = float(maximum_observed)

        for cycle_position, record in enumerate(canonical_cycles[: config.cycles]):
            cycle_mask[cell_index, cycle_position] = True
            key = (record["source_batch_id"], record["source_row"])
            group = cycle_groups[key]
            raw_features = {
                feature: _field_vector(
                    handles[key[0]], group, feature, record["source_index"]
                )
                for feature in FEATURES
            }
            for feature_index, feature in enumerate(FEATURES):
                curve, mask = _resample_curve(raw_features[feature], config.time_steps)
                tensor[cell_index, cycle_position, :, feature_index] = curve
                observed[cell_index, cycle_position, :, feature_index] = mask
        metadata_rows.append(
            {
                "cell_id": cell["cell_id"],
                "canonical_batch": cell["cell_id"].split(":", 1)[0],
                "n_observed_cycles": len(canonical_cycles),
                "max_observed_cycles": maximum_observed,
                "time": float(target_time[cell_index]),
                "event": int(event[cell_index]),
                "eol_cycle": float(min(eol_cycles)) if eol_cycles else np.nan,
                "source_rows": json.dumps(
                    [
                        f"{segment['batch_id']}:row{segment['row']:03d}"
                        for segment, _ in cell["segments"]
                    ]
                ),
                "raw_feature_coverage": json.dumps(
                    {
                        feature: float(observed[cell_index, :, :, i].mean())
                        for i, feature in enumerate(FEATURES)
                    }
                ),
            }
        )
    for handle in handles.values():
        handle.close()
    if int(event.sum()) != 43 or int((event == 0).sum()) != 81:
        raise ValueError(
            f"Expected 43 EOL events and 81 censored cells; got "
            f"{int(event.sum())} events, {int((event == 0).sum())} censored."
        )
    if not np.all(cycle_mask.sum(axis=1) >= config.healthy_cycles):
        short = [
            cell_ids[i]
            for i, n in enumerate(cycle_mask.sum(axis=1))
            if n < config.healthy_cycles
        ]
        raise ValueError(f"Cells lack {config.healthy_cycles} early cycles: {short}")

    tensor_path = PROCESSED_DIR / "matr_curves_first100_raw.npy"
    mask_path = PROCESSED_DIR / "matr_curves_first100_observed_mask.npy"
    cycle_mask_path = PROCESSED_DIR / "matr_curves_first100_cycle_mask.npy"
    np.save(tensor_path, tensor)
    np.save(mask_path, observed)
    np.save(cycle_mask_path, cycle_mask)
    target_frame = pd.DataFrame(metadata_rows)
    target_frame.to_csv(PROCESSED_DIR / "matr_survival_targets.csv", index=False)
    pd.DataFrame(validation_rows).to_csv(
        PROCESSED_DIR / "matr_source_validation.csv", index=False
    )
    meta = {
        "tensor_shape": list(tensor.shape),
        "features": list(FEATURES),
        "interpolation": (
            "linear interpolation over normalized within-cycle sample index"
        ),
        "target_definition": (
            "first measured QDischarge < 0.88 Ah after cycle 1; "
            "otherwise right-censored at maximum observed cycle"
        ),
        "n_cells": 124,
        "events": int(event.sum()),
        "right_censored": int((event == 0).sum()),
        "missing_values_preserved_in_raw_tensor": True,
        "missing_values_training_policy": (
            "fold-specific mean imputation after standardization; "
            "reconstruction loss is masked to observed values"
        ),
    }
    (PROCESSED_DIR / "preparation_metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    LOG.info(
        "Prepared tensor %s; %d events, %d censored",
        tensor.shape,
        int(event.sum()),
        int((event == 0).sum()),
    )
    return {
        "tensor": tensor,
        "observed": observed,
        "cycle_mask": cycle_mask,
        "cell_ids": np.asarray(cell_ids),
        "time": target_time,
        "event": event,
        "metadata": target_frame,
    }


def _fit_scaler(x: np.ndarray, observed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    healthy = x[:, :50].reshape(-1, x.shape[-1])
    valid = observed[:, :50].reshape(-1, x.shape[-1])
    mean = np.zeros(x.shape[-1], dtype=np.float32)
    std = np.ones(x.shape[-1], dtype=np.float32)
    for feature in range(x.shape[-1]):
        vals = healthy[:, feature][valid[:, feature] & np.isfinite(healthy[:, feature])]
        if len(vals):
            mean[feature] = float(np.mean(vals))
            std[feature] = float(np.std(vals))
            if not np.isfinite(std[feature]) or std[feature] < 1e-6:
                std[feature] = 1.0
    return mean, std


def _normalize(
    x: np.ndarray, observed: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    normalized = (x - mean[None, None, None, :]) / std[None, None, None, :]
    valid = observed & np.isfinite(normalized)
    normalized[~valid] = (
        0.0  # fold's mean after standardization; mask excludes it from loss
    )
    return normalized.astype(np.float32, copy=False)


class CellCurveDataset(Dataset):
    """A cell's first 50 normalized cycle curves and observation masks."""

    def __init__(
        self,
        x: np.ndarray,
        observed: np.ndarray,
        cycle_mask: np.ndarray,
        indices: np.ndarray,
        n_cycles: int,
    ):
        self.x = torch.from_numpy(np.ascontiguousarray(x[indices, :n_cycles]))
        self.observed = torch.from_numpy(
            np.ascontiguousarray(observed[indices, :n_cycles])
        )
        self.cycle_mask = torch.from_numpy(
            np.ascontiguousarray(cycle_mask[indices, :n_cycles])
        )

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.x[index], self.observed[index], self.cycle_mask[index]


class CNNLSTMEncoder(nn.Module):
    """Within-cycle spatial CNN followed by cross-cycle temporal LSTM."""

    def __init__(self, n_features: int = 4, hidden_size: int = 96):
        super().__init__()
        self.conv1 = nn.Conv1d(n_features, 32, kernel_size=7, padding=3)
        self.norm1 = nn.BatchNorm1d(32)
        self.spatial_dropout1 = nn.Dropout2d(0.3)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2)
        self.norm2 = nn.BatchNorm1d(64)
        self.spatial_dropout2 = nn.Dropout2d(0.3)
        self.conv3 = nn.Conv1d(64, 64, kernel_size=3, stride=2, padding=1)
        self.norm3 = nn.BatchNorm1d(64)
        self.activation = nn.GELU()
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=0.2,
        )
        self.hidden_size = hidden_size

    @staticmethod
    def _spatial_dropout(dropout: nn.Dropout2d, x: torch.Tensor) -> torch.Tensor:
        # Dropout2d receives [batch, channels, height=1, time], dropping whole maps.
        return dropout(x.unsqueeze(2)).squeeze(2)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        batch_size, cycles, steps, features = x.shape
        z = x.reshape(batch_size * cycles, steps, features).transpose(1, 2)
        z = self.activation(self.norm1(self.conv1(z)))
        z = self._spatial_dropout(self.spatial_dropout1, z)
        z = self.activation(self.norm2(self.conv2(z)))
        z = self._spatial_dropout(self.spatial_dropout2, z)
        z = self.activation(self.norm3(self.conv3(z)))
        # Concatenated mean and max pooling preserve both broad and peak features.
        pooled = torch.cat((z.mean(dim=-1), z.amax(dim=-1)), dim=1)
        sequence = pooled.reshape(batch_size, cycles, -1)
        packed = nn.utils.rnn.pack_padded_sequence(
            sequence, lengths.clamp(min=1).cpu(), batch_first=True, enforce_sorted=False
        )
        encoded, _ = self.lstm(packed)
        unpacked, _ = nn.utils.rnn.pad_packed_sequence(
            encoded, batch_first=True, total_length=cycles
        )
        return unpacked


class CurveAutoencoder(nn.Module):
    """CNN-LSTM encoder and transposed-CNN intra-cycle curve decoder."""

    def __init__(
        self, n_features: int = 4, hidden_size: int = 96, time_steps: int = 256
    ):
        super().__init__()
        self.encoder = CNNLSTMEncoder(n_features, hidden_size)
        self.time_steps = time_steps
        self.decoder_seed_steps = time_steps // 4
        self.decoder_seed_channels = 32
        self.seed = nn.Linear(
            hidden_size, self.decoder_seed_channels * self.decoder_seed_steps
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose1d(16, n_features, kernel_size=4, stride=2, padding=1),
        )

    def forward(
        self, x: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        latent = self.encoder(x, lengths)
        batch_size, cycles, hidden = latent.shape
        decoded = self.seed(latent.reshape(batch_size * cycles, hidden))
        decoded = decoded.reshape(
            batch_size * cycles, self.decoder_seed_channels, self.decoder_seed_steps
        )
        decoded = self.decoder(decoded)
        if decoded.shape[-1] != self.time_steps:
            decoded = nn.functional.interpolate(
                decoded, size=self.time_steps, mode="linear", align_corners=False
            )
        reconstructed = decoded.transpose(1, 2).reshape(
            batch_size, cycles, self.time_steps, -1
        )
        return reconstructed, latent


class DeepSurvHead(nn.Module):
    """MLP producing one log-relative-hazard score per cell."""

    def __init__(self, hidden_size: int = 96):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, representation: torch.Tensor) -> torch.Tensor:
        return self.network(representation).squeeze(-1)


class DeepSurvModel(nn.Module):
    """Frozen pretrained encoder plus a trainable DeepSurv risk head."""

    def __init__(self, encoder: CNNLSTMEncoder):
        super().__init__()
        self.encoder = encoder
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)
        self.head = DeepSurvHead(encoder.hidden_size)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        self.encoder.eval()
        with torch.no_grad():
            # Encode a few cells at a time, then compute the DeepSurv Cox loss
            # over the full fold so every cell remains in each risk set.
            latent_parts = []
            for start in range(0, x.shape[0], 4):
                stop = min(start + 4, x.shape[0])
                latent_parts.append(self.encoder(x[start:stop], lengths[start:stop]))
            latent = torch.cat(latent_parts, dim=0)
            positions = torch.arange(latent.shape[1], device=latent.device)[None, :]
            mask = positions < lengths[:, None]
            representation = (latent * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(
                dim=1, keepdim=True
            ).clamp(min=1)
        return self.head(representation)


def masked_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    observed: torch.Tensor,
    cycle_mask: torch.Tensor,
) -> torch.Tensor:
    mask = observed & cycle_mask[:, :, None, None]
    squared = (prediction - target).square() * mask
    return squared.sum() / mask.sum().clamp(min=1)


def _clip_grad_norm_cuda(parameters, max_norm: float) -> float:
    """Clip gradients without torch.linalg.vector_norm's CUDA foreach path.

    CUDA 13 Windows builds can sporadically fail inside PyTorch's generic
    clip_grad_norm_ reduction. This computes the scalar norm with basic CUDA
    reductions and scales gradients in-place, keeping model gradients on cuda:0.
    """
    gradients = [
        parameter.grad for parameter in parameters if parameter.grad is not None
    ]
    if not gradients:
        return 0.0
    squared_norm = torch.zeros((), device=DEVICE, dtype=torch.float32)
    for gradient in gradients:
        squared_norm.add_(gradient.detach().float().square().sum())
    total_norm = float(torch.sqrt(squared_norm).item())
    if not math.isfinite(total_norm):
        raise FloatingPointError(
            "Non-finite gradient norm; stopping this training step."
        )
    if total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-6)
        for gradient in gradients:
            gradient.mul_(scale)
    return total_norm


def cox_ph_loss(
    log_hazard: torch.Tensor, time: torch.Tensor, event: torch.Tensor
) -> torch.Tensor:
    """Negative Cox partial log-likelihood with Breslow handling of ties."""
    event = event.float()
    n_events = event.sum()
    if n_events.item() < 1:
        raise ValueError(
            "Cox loss requires at least one observed event in a training fold."
        )
    risk_set = time[None, :] >= time[:, None]
    logits = log_hazard[None, :].expand(len(time), -1)
    log_risk = torch.logsumexp(logits.masked_fill(~risk_set, -torch.inf), dim=1)
    return -((log_hazard - log_risk) * event).sum() / n_events


def concordance_index(time: np.ndarray, event: np.ndarray, risk: np.ndarray) -> float:
    """Harrell C-index; larger risk should correspond to shorter survival."""
    comparable = concordant = tied = 0.0
    n = len(time)
    for i in range(n):
        for j in range(i + 1, n):
            if event[i] == 1 and time[i] < time[j]:
                a, b = i, j
            elif event[j] == 1 and time[j] < time[i]:
                a, b = j, i
            else:
                continue
            comparable += 1
            if risk[a] > risk[b]:
                concordant += 1
            elif risk[a] == risk[b]:
                tied += 1
    return float((concordant + 0.5 * tied) / comparable) if comparable else float("nan")


def _make_loader(dataset: Dataset, config: Config, shuffle: bool) -> DataLoader:
    workers = max(0, config.num_workers)
    kwargs: dict[str, Any] = {
        "dataset": dataset,
        "batch_size": min(config.batch_size, max(1, len(dataset))),
        "shuffle": shuffle,
        "num_workers": workers,
        "pin_memory": True,
    }
    if workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(**kwargs)


def _train_autoencoder(
    model: CurveAutoencoder, loader: DataLoader, config: Config, fold_name: str
) -> list[dict[str, Any]]:
    """Phase 2: self-supervised masked reconstruction pretraining."""
    model.to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    best_loss = math.inf
    best_state = None
    no_improvement = 0
    logs = []
    for epoch in range(1, config.ae_epochs + 1):
        model.train()
        total_loss = total_weight = 0.0
        for x, observed, cycle_mask in loader:
            x = x.to(DEVICE, non_blocking=True)
            observed = observed.to(DEVICE, non_blocking=True)
            cycle_mask = cycle_mask.to(DEVICE, non_blocking=True)
            lengths = cycle_mask.sum(dim=1).long()
            optimizer.zero_grad(set_to_none=True)
            reconstructed, _ = model(x, lengths)
            loss = masked_mse(reconstructed, x, observed, cycle_mask)
            loss.backward()
            _clip_grad_norm_cuda(model.parameters(), max_norm=5.0)
            optimizer.step()
            weight = int(observed.sum().item())
            total_loss += float(loss.detach()) * weight
            total_weight += weight
        epoch_loss = total_loss / max(total_weight, 1)
        logs.append(
            {
                "fold": fold_name,
                "phase": "autoencoder",
                "epoch": epoch,
                "train_masked_mse": epoch_loss,
            }
        )
        LOG.info(
            "%s AE epoch %d/%d masked MSE %.6f",
            fold_name,
            epoch,
            config.ae_epochs,
            epoch_loss,
        )
        if epoch_loss < best_loss - 1e-6:
            best_loss = epoch_loss
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            no_improvement = 0
        else:
            no_improvement += 1
            if no_improvement >= config.ae_patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return logs


@torch.no_grad()
def _reconstruction_errors(
    model: CurveAutoencoder,
    x: np.ndarray,
    observed: np.ndarray,
    cycle_mask: np.ndarray,
    indices: np.ndarray,
    max_cycles: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-cycle four-feature MSE and latent sequence representations."""
    model.eval()
    error_parts = []
    latent_parts = []
    # Bound activations for the 8 GB RTX 5060 during full-cohort refitting.
    cycle_count = min(x.shape[1], max_cycles) if max_cycles else x.shape[1]
    for start in range(0, len(indices), 2):
        batch_indices = indices[start : start + 2]
        x_t = torch.from_numpy(np.ascontiguousarray(x[batch_indices, :cycle_count])).to(
            DEVICE
        )
        o_t = torch.from_numpy(
            np.ascontiguousarray(observed[batch_indices, :cycle_count])
        ).to(DEVICE)
        c_t = torch.from_numpy(
            np.ascontiguousarray(cycle_mask[batch_indices, :cycle_count])
        ).to(DEVICE)
        lengths = c_t.sum(dim=1).long()
        reconstructed, latent = model(x_t, lengths)
        squared = (reconstructed - x_t).square()
        valid = o_t & c_t[:, :, None, None]
        denom = valid.sum(dim=2).clamp(min=1)
        feature_error = (squared * valid).sum(dim=2) / denom
        error_parts.append(feature_error.cpu().numpy().astype(np.float64))
        latent_parts.append(latent.cpu().numpy())
    errors = np.concatenate(error_parts, axis=0)
    errors[~cycle_mask[indices, :cycle_count]] = np.nan
    return errors, np.concatenate(latent_parts, axis=0)


def _fit_mahalanobis(
    train_errors: np.ndarray, quantile: float
) -> tuple[LedoitWolf, float, np.ndarray]:
    samples = train_errors.reshape(-1, train_errors.shape[-1])
    samples = samples[np.isfinite(samples).all(axis=1)]
    if len(samples) < 10:
        raise ValueError(
            "Too few normal training reconstruction errors to calibrate "
            "the anomaly threshold."
        )
    covariance = LedoitWolf().fit(samples)
    distances = covariance.mahalanobis(samples)
    threshold = float(np.quantile(distances, quantile))
    return covariance, threshold, distances


def _inject_temperature_spikes(
    x: np.ndarray, cycle_mask: np.ndarray, temp_std: float, config: Config, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Inject +15 C impulses into a copy of held-out standardized curves."""
    rng = np.random.default_rng(seed)
    corrupted = x.copy()
    labels = np.zeros(cycle_mask.shape, dtype=np.int64)
    temp_feature = FEATURES.index("T")
    for cell_idx in range(len(cycle_mask)):
        valid_cycles = np.flatnonzero(cycle_mask[cell_idx])
        n_inject = max(
            1, int(round(len(valid_cycles) * config.injected_cycle_fraction))
        )
        selected = rng.choice(valid_cycles, size=n_inject, replace=False)
        for cycle_idx in selected:
            timestep = int(rng.integers(0, corrupted.shape[2]))
            # A single sample impulse is a 15 C change in original physical units.
            corrupted[cell_idx, cycle_idx, timestep, temp_feature] += (
                config.injected_spike_c / max(temp_std, 1e-6)
            )
            labels[cell_idx, cycle_idx] = 1
    return corrupted, labels


def _score_mahalanobis(covariance: LedoitWolf, errors: np.ndarray) -> np.ndarray:
    flat = errors.reshape(-1, errors.shape[-1])
    score = np.full(len(flat), np.nan, dtype=np.float64)
    valid = np.isfinite(flat).all(axis=1)
    score[valid] = covariance.mahalanobis(flat[valid])
    return score.reshape(errors.shape[:2])


def _train_survival(
    model: DeepSurvModel,
    x: np.ndarray,
    cycle_mask: np.ndarray,
    train_indices: np.ndarray,
    time_values: np.ndarray,
    events: np.ndarray,
    config: Config,
    fold_name: str,
) -> list[dict[str, Any]]:
    """Phase 3: freeze encoder and optimize Cox partial likelihood on cells."""
    model.to(DEVICE)
    train_x = torch.from_numpy(np.ascontiguousarray(x[train_indices, :50])).to(DEVICE)
    train_cm = torch.from_numpy(
        np.ascontiguousarray(cycle_mask[train_indices, :50])
    ).to(DEVICE)
    lengths = train_cm.sum(dim=1).long()
    t = torch.as_tensor(time_values[train_indices], device=DEVICE, dtype=torch.float32)
    e = torch.as_tensor(events[train_indices], device=DEVICE, dtype=torch.float32)
    optimizer = torch.optim.AdamW(
        model.head.parameters(),
        lr=config.survival_learning_rate,
        weight_decay=config.weight_decay,
    )
    best_loss = math.inf
    best_state = None
    wait = 0
    logs = []
    for epoch in range(1, config.survival_epochs + 1):
        model.train()
        model.encoder.eval()  # keep frozen encoder's batchnorm/dropout deterministic
        optimizer.zero_grad(set_to_none=True)
        risk = model(train_x, lengths)
        loss = cox_ph_loss(risk, t, e)
        loss.backward()
        _clip_grad_norm_cuda(model.head.parameters(), max_norm=5.0)
        optimizer.step()
        value = float(loss.detach())
        logs.append(
            {
                "fold": fold_name,
                "phase": "deepsurv",
                "epoch": epoch,
                "train_cox_npll": value,
            }
        )
        if value < best_loss - 1e-5:
            best_loss = value
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.head.state_dict().items()
            }
            wait = 0
        else:
            wait += 1
            if wait >= config.survival_patience:
                break
    if best_state is not None:
        model.head.load_state_dict(best_state)
    model.eval()
    return logs


@torch.no_grad()
def _risk_predictions(
    model: DeepSurvModel, x: np.ndarray, cycle_mask: np.ndarray, indices: np.ndarray
) -> np.ndarray:
    model.eval()
    scores = []
    for start in range(0, len(indices), 4):
        batch_indices = indices[start : start + 4]
        xt = torch.from_numpy(np.ascontiguousarray(x[batch_indices, :50])).to(DEVICE)
        cm = torch.from_numpy(np.ascontiguousarray(cycle_mask[batch_indices, :50])).to(
            DEVICE
        )
        lengths = cm.sum(dim=1).long()
        scores.append(model(xt, lengths).detach().cpu().numpy().astype(float))
    return np.concatenate(scores)


def run_cross_validation(
    data: dict[str, Any], config: Config
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]], pd.DataFrame]:
    """Run leakage-aware grouped CV; each cell appears in one test fold."""
    x_raw = data["tensor"]
    observed = data["observed"]
    cycle_mask = data["cycle_mask"]
    times = data["time"]
    events = data["event"]
    groups = data["cell_ids"]
    splitter = GroupKFold(n_splits=config.n_splits)
    fold_rows: list[dict[str, Any]] = []
    anomaly_rows: list[dict[str, Any]] = []
    training_logs: list[dict[str, Any]] = []
    oof_risk = np.full(len(groups), np.nan, dtype=float)
    oof_fold = np.zeros(len(groups), dtype=np.int64)
    oof_anomaly_labels: list[int] = []
    oof_anomaly_predictions: list[int] = []

    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(np.arange(len(groups)), events, groups), start=1
    ):
        fold_name = f"fold_{fold}"
        LOG.info(
            "Starting %s: %d train cells, %d held-out cells",
            fold_name,
            len(train_idx),
            len(test_idx),
        )
        mean, std = _fit_scaler(x_raw[train_idx], observed[train_idx])
        x = _normalize(x_raw, observed, mean, std)
        ae_dataset = CellCurveDataset(
            x, observed, cycle_mask, train_idx, config.healthy_cycles
        )
        ae_loader = _make_loader(ae_dataset, config, shuffle=True)
        autoencoder = CurveAutoencoder(time_steps=config.time_steps)
        training_logs.extend(
            _train_autoencoder(autoencoder, ae_loader, config, fold_name)
        )

        train_error, _ = _reconstruction_errors(
            autoencoder,
            x,
            observed,
            cycle_mask,
            train_idx,
            max_cycles=config.healthy_cycles,
        )
        covariance, threshold, train_distances = _fit_mahalanobis(
            train_error, config.anomaly_quantile
        )
        test_error, _ = _reconstruction_errors(
            autoencoder,
            x,
            observed,
            cycle_mask,
            test_idx,
            max_cycles=config.healthy_cycles,
        )
        test_error_early = test_error
        base_scores = _score_mahalanobis(covariance, test_error_early)
        base_valid = cycle_mask[test_idx, : config.healthy_cycles]
        normal_pred = base_scores >= threshold

        # Simulated sensor fault evaluation on copies of held-out clean cells.
        test_x = x[test_idx, : config.healthy_cycles].copy()
        test_cycle_mask = cycle_mask[test_idx, : config.healthy_cycles]
        corrupt_x, injected_labels = _inject_temperature_spikes(
            test_x,
            test_cycle_mask,
            float(std[FEATURES.index("T")]),
            config,
            SEED + fold,
        )
        # Score injected and unmodified held-out curves with the same trained AE.
        corrupt_full = x.copy()
        corrupt_full[test_idx, : config.healthy_cycles] = corrupt_x
        corrupt_error, _ = _reconstruction_errors(
            autoencoder,
            corrupt_full,
            observed,
            cycle_mask,
            test_idx,
            max_cycles=config.healthy_cycles,
        )
        corrupt_scores = _score_mahalanobis(covariance, corrupt_error)
        scored_valid = (
            base_valid & np.isfinite(base_scores) & np.isfinite(corrupt_scores)
        )
        y_true = injected_labels[scored_valid].astype(int)
        y_pred = (corrupt_scores[scored_valid] >= threshold).astype(int)
        oof_anomaly_labels.extend(y_true.tolist())
        oof_anomaly_predictions.extend(y_pred.tolist())
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        anomaly_rows.append(
            {
                "fold": fold,
                "threshold_train_p99": threshold,
                "n_train_normal_cycle_scores": int(np.isfinite(train_distances).sum()),
                "n_test_cells": len(test_idx),
                "n_test_cycles_scored": int(scored_valid.sum()),
                "precision": precision_score(y_true, y_pred, zero_division=0),
                "recall": recall_score(y_true, y_pred, zero_division=0),
                "f1": f1_score(y_true, y_pred, zero_division=0),
                "confusion_matrix_tn_fp_fn_tp": json.dumps(cm.tolist()),
                "fault_definition": (
                    "single random +15 C temperature impulse; synthetic label only"
                ),
                "nominal_false_positive_rate": float(np.mean(normal_pred[base_valid]))
                if base_valid.any()
                else np.nan,
            }
        )

        survival = DeepSurvModel(autoencoder.encoder)
        training_logs.extend(
            _train_survival(
                survival, x, cycle_mask, train_idx, times, events, config, fold_name
            )
        )
        risk = _risk_predictions(survival, x, cycle_mask, test_idx)
        oof_risk[test_idx] = risk
        oof_fold[test_idx] = fold
        fold_c = concordance_index(times[test_idx], events[test_idx], risk)
        fold_rows.append(
            {
                "fold": fold,
                "n_train_cells": len(train_idx),
                "n_test_cells": len(test_idx),
                "n_train_events": int(events[train_idx].sum()),
                "n_test_events": int(events[test_idx].sum()),
                "n_train_censored": int((events[train_idx] == 0).sum()),
                "n_test_censored": int((events[test_idx] == 0).sum()),
                "concordance_index": fold_c,
                "risk_direction": "higher score predicts shorter survival",
                "split": "GroupKFold by canonical cell_id",
            }
        )
        torch.cuda.empty_cache()

    cindex_oof = concordance_index(times, events, oof_risk)
    fold_rows.append(
        {
            "fold": "pooled_oof",
            "n_train_cells": 124,
            "n_test_cells": 124,
            "n_train_events": int(events.sum()),
            "n_test_events": int(events.sum()),
            "n_train_censored": int((events == 0).sum()),
            "n_test_censored": int((events == 0).sum()),
            "concordance_index": cindex_oof,
            "risk_direction": "higher score predicts shorter survival",
            "split": "pooled out-of-fold predictions; GroupKFold by canonical cell_id",
        }
    )
    anomaly_cm = confusion_matrix(
        oof_anomaly_labels, oof_anomaly_predictions, labels=[0, 1]
    )
    anomaly_rows.append(
        {
            "fold": "pooled_oof",
            "threshold_train_p99": np.nan,
            "n_train_normal_cycle_scores": np.nan,
            "n_test_cells": 124,
            "n_test_cycles_scored": len(oof_anomaly_labels),
            "precision": precision_score(
                oof_anomaly_labels, oof_anomaly_predictions, zero_division=0
            ),
            "recall": recall_score(
                oof_anomaly_labels, oof_anomaly_predictions, zero_division=0
            ),
            "f1": f1_score(
                oof_anomaly_labels, oof_anomaly_predictions, zero_division=0
            ),
            "confusion_matrix_tn_fp_fn_tp": json.dumps(anomaly_cm.tolist()),
            "fault_definition": (
                "single random +15 C temperature impulse; synthetic label only"
            ),
            "nominal_false_positive_rate": np.nan,
        }
    )
    oof = pd.DataFrame(
        {
            "cell_id": groups,
            "time": times,
            "event": events,
            "risk_score": oof_risk,
            "fold": oof_fold,
        }
    )
    return pd.DataFrame(fold_rows), pd.DataFrame(anomaly_rows), training_logs, oof


def fit_final_model(data: dict[str, Any], config: Config) -> dict[str, Any]:
    """Fit deployment artifacts on all 124 cells after grouped CV is complete."""
    all_indices = np.arange(len(data["cell_ids"]))
    mean, std = _fit_scaler(data["tensor"], data["observed"])
    x = _normalize(data["tensor"], data["observed"], mean, std)
    dataset = CellCurveDataset(
        x, data["observed"], data["cycle_mask"], all_indices, config.healthy_cycles
    )
    loader = _make_loader(dataset, config, shuffle=True)
    autoencoder = CurveAutoencoder(time_steps=config.time_steps)
    logs = _train_autoencoder(autoencoder, loader, config, "final_all_cells")
    errors, _ = _reconstruction_errors(
        autoencoder,
        x,
        data["observed"],
        data["cycle_mask"],
        all_indices,
        max_cycles=config.healthy_cycles,
    )
    covariance, threshold, _ = _fit_mahalanobis(errors, config.anomaly_quantile)
    survival = DeepSurvModel(autoencoder.encoder)
    logs.extend(
        _train_survival(
            survival,
            x,
            data["cycle_mask"],
            all_indices,
            data["time"],
            data["event"],
            config,
            "final_all_cells",
        )
    )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "matr_cnn_lstm_deepsurv_rtx5060.pt"
    torch.save(
        {
            "autoencoder_state_dict": autoencoder.state_dict(),
            "survival_head_state_dict": survival.head.state_dict(),
            "mean": mean,
            "std": std,
            "mahalanobis_location": covariance.location_,
            "mahalanobis_precision": covariance.precision_,
            "anomaly_threshold_p99": threshold,
            "config": asdict(config),
            "features": list(FEATURES),
            "cell_ids": data["cell_ids"].tolist(),
            "target_time": data["time"],
            "target_event": data["event"],
            "device_used": str(DEVICE),
            "gpu_name": torch.cuda.get_device_name(0),
        },
        model_path,
    )
    return {
        "model_path": str(model_path),
        "threshold": threshold,
        "train_logs": logs,
        "mean": mean,
        "std": std,
    }


def _write_report(
    data: dict[str, Any],
    cv: pd.DataFrame,
    anomaly: pd.DataFrame,
    final: dict[str, Any],
    config: Config,
) -> None:
    pooled = cv[cv.fold.eq("pooled_oof")].iloc[0]
    pooled_anomaly = anomaly[anomaly.fold.eq("pooled_oof")].iloc[0]
    text = f"""# Self-Supervised CNN-LSTM + DeepSurv (MATR)

## Run summary

- Device: `{DEVICE}` / `{torch.cuda.get_device_name(0)}`.
- Input shape: `{list(data["tensor"].shape)}` = batteries × cycles × time steps
  × features.
- Features: voltage, current, temperature, and discharge incremental capacity
  (`discharge_dQdV`).
- Population: 124 canonical cells; {int(data["event"].sum())} observed EOL
  events and {int((data["event"] == 0).sum())} right-censored cells.
- EOL target: first measured discharge capacity below 0.88 Ah after the cycle-1
  placeholder; event time is that cycle. Censored time is the maximum observed
  cycle.
- OOF cell-grouped 5-fold C-index: **{float(pooled.concordance_index):.4f}**.
- Synthetic +15 °C spike detector: precision
  {float(pooled_anomaly.precision):.4f}, recall {float(pooled_anomaly.recall):.4f},
  F1 {float(pooled_anomaly.f1):.4f}; confusion matrix
  `{pooled_anomaly.confusion_matrix_tn_fp_fn_tp}`.
- Autoencoder calibrated the anomaly threshold at the
  {config.anomaly_quantile:.0%} training Mahalanobis quantile; final model
  threshold {final["threshold"]:.6f}.
- Final full-cohort model: `{final["model_path"]}`.

## Method and safeguards

The parser uses the author-defined selection and continuation mapping to
reconstruct the 124-cell population. Raw voltage, current, temperature, and
incremental-capacity curves are linearly interpolated over normalized
within-cycle sample position to 256 steps. The raw tensor and observation mask
are saved under `dataset/processed/ssl_deepsurv/`; missing source measurements
remain missing there. Fold-specific scaling is learned from training-cell early
cycles. Mean-imputed normalized zeros are excluded from reconstruction loss by
the observed-value mask.

Each CV fold pretrains its own CNN-LSTM autoencoder on only the training cells'
first 50 cycles, calibrates its Mahalanobis threshold on training reconstruction
errors, freezes the encoder, and trains a DeepSurv head using training-fold event
and censored records. Test cells do not enter feature scaling, autoencoder
fitting, or threshold calibration. A final refit uses all 124 cells only after
cross-validation.

The 15 °C fault injection is synthetic: one random temperature impulse per
selected held-out early cycle, affecting 20% of cycles. These scores do not
establish real sensor-fault performance. The first 50 cycles are a nominal
early-life window, not a verified fault-free interval. Cox risk scores are
relative rankings and are not calibrated survival probabilities or
cycle-specific RUL estimates.

All 43 complete-life cells are from the June 2017 batch; May and April cells
are censored. Therefore the survival experiment cannot validate transfer of
event prediction across MATR batches. C-index is also uncertain with only 43
observed events.

## Artifacts

- Fold survival metrics: `results/metrics/self_supervised_deepsurv/c_index_by_fold.csv`.
- Fold and pooled synthetic anomaly metrics:
  `results/metrics/self_supervised_deepsurv/anomaly_metrics.csv`.
- OOF cell risk scores:
  `results/metrics/self_supervised_deepsurv/oof_survival_predictions.csv`.
- Training curves/logs: `results/metrics/self_supervised_deepsurv/training_log.csv`.
- Prepared tensor, feature mask, cycle mask, target table, and source validation:
  `dataset/processed/ssl_deepsurv/`.

## Reproduction

Install `requirements.txt`, place the three raw MATR batches in
`dataset/raw/MATR_Severson_2019_LFP/`, then run:

```powershell
.\\.venv\\Scripts\\python.exe scripts\\train_matr_ssl_deepsurv.py
```
"""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "matr_ssl_deepsurv_report.md").write_text(text, encoding="utf-8")


def run(config: Config) -> None:
    """Execute preparation, grouped CV, final fit, and artifact generation."""
    _seed_everything()
    _require_cuda()
    for directory in (PROCESSED_DIR, MODEL_DIR, RESULT_DIR, REPORT_DIR, PLOT_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    started = time.time()
    data = prepare_data(config)
    cv, anomaly, logs, oof = run_cross_validation(data, config)
    final = fit_final_model(data, config)
    RESULT_DIR.joinpath("c_index_by_fold.csv").write_text(
        cv.to_csv(index=False), encoding="utf-8"
    )
    anomaly.to_csv(RESULT_DIR / "anomaly_metrics.csv", index=False)
    oof.to_csv(RESULT_DIR / "oof_survival_predictions.csv", index=False)
    pd.DataFrame(logs + final["train_logs"]).to_csv(
        RESULT_DIR / "training_log.csv", index=False
    )
    summary = {
        "device": str(DEVICE),
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "c_index_oof": float(
            cv.loc[cv.fold.eq("pooled_oof"), "concordance_index"].iloc[0]
        ),
        "anomaly_pooled": anomaly.loc[anomaly.fold.eq("pooled_oof")].iloc[0].to_dict(),
        "n_cells": 124,
        "n_events": int(data["event"].sum()),
        "n_censored": int((data["event"] == 0).sum()),
        "elapsed_seconds": time.time() - started,
        "model_path": final["model_path"],
        "anomaly_threshold_p99": final["threshold"],
        "config": asdict(config),
    }
    (RESULT_DIR / "run_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    _write_report(data, cv, anomaly, final, config)
    LOG.info(
        "Finished in %.1f sec. Pooled OOF C-index=%.4f. Model=%s",
        summary["elapsed_seconds"],
        summary["c_index_oof"],
        final["model_path"],
    )


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ae-epochs", type=int, default=20)
    parser.add_argument("--survival-epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument(
        "--num-workers", type=int, default=min(2, max(0, (os.cpu_count() or 2) // 2))
    )
    args = parser.parse_args()
    return Config(
        ae_epochs=args.ae_epochs,
        survival_epochs=args.survival_epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )


def main() -> None:
    (ROOT / "results" / "logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(
                ROOT / "results" / "logs" / "ssl_deepsurv.log", encoding="utf-8"
            ),
        ],
    )
    run(parse_args())


if __name__ == "__main__":
    main()
