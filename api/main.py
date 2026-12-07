"""FastAPI application for the BatteryMind research demonstration."""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from sensortrust import detailed_quality_report  # noqa: E402
from decision_engine import decide  # noqa: E402
import train_matr_physics_hybrid as physics  # noqa: E402
import train_matr_ssl_deepsurv as ssl  # noqa: E402

LOG = logging.getLogger("batterymind.api")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str
    dataset_id: Literal["matr_published124", "nasa"] = "matr_published124"
    cell_id: str | None = None
    cycle_index: int | None = Field(default=None, ge=1)
    observation_window_cycles: Literal[50, 100, 150] | None = None
    features: dict[str, float | None] | None = None

    @field_validator("features")
    @classmethod
    def finite_features(cls, value: dict[str, float | None] | None) -> dict[str, float | None] | None:
        if value is None:
            return value
        if any(v is not None and not np.isfinite(v) for v in value.values()):
            raise ValueError("All manually edited feature values must be finite numbers.")
        return value


class EvaluationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str
    dataset_id: Literal["matr_published124", "nasa"] = "matr_published124"
    cell_id: str
    cycle_index: int | None = Field(default=None, ge=1)


class SensorTestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cell_id: str
    cycle_index: int = Field(ge=1, le=100)
    fault_type: Literal[
        "none", "missing_readings", "abnormal_voltage", "temperature_spike",
        "current_anomaly", "sudden_fluctuation", "out_of_range", "stuck_reading",
    ] = "none"


class ModelService:
    """Load the checked-in MATR data and final model artifacts once at startup."""

    def __init__(self) -> None:
        self.models: dict[str, dict[str, Any]] = {}
        self.cycle_rows: pd.DataFrame | None = None
        self.cell_table: pd.DataFrame | None = None
        self.early_table: pd.DataFrame | None = None
        self.targets: pd.DataFrame | None = None
        self.nasa_rows: pd.DataFrame | None = None
        self.landmarks: dict[int, pd.DataFrame] = {}
        self.tensor: np.ndarray | None = None
        self.observed: np.ndarray | None = None
        self.cycle_mask: np.ndarray | None = None
        self.cell_ids: list[str] = []
        self.cell_positions: dict[str, int] = {}
        self.autoencoder = None
        self.survival_model = None
        self.device = "cpu"

    @staticmethod
    def _metadata(path: Path) -> dict[str, Any]:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def _add_pipeline(self, model_id: str, name: str, task: str, path: Path,
                      metadata_path: Path, dataset: str = "MATR · published 124",
                      dataset_id: str = "matr_published124") -> None:
        if not path.is_file():
            return
        try:
            model = joblib.load(path)
            feature_names = list(getattr(model, "feature_names_in_", []))
            meta = self._metadata(metadata_path)
            if not feature_names:
                feature_names = json.loads(meta.get("feature_set", "[]"))
            if not feature_names:
                LOG.warning("Skip %s: artifact has no feature order", model_id)
                return
            self.models[model_id] = {
                "id": model_id, "name": name, "task": task,
                "dataset": dataset, "dataset_id": dataset_id, "input_type": "tabular",
                "features": feature_names, "model": model,
                "metrics": self._metric_summary(meta),
                "target_definition": meta.get("target_definition", task),
                "split_strategy": meta.get("split_strategy", "Grouped cell validation; see model metadata"),
                "artifact_available": True,
                "oof_model": meta.get("model", name),
                "observation_window_cycles": meta.get("observation_window_cycles"),
            }
            LOG.info("Loaded %s (%d inputs)", model_id, len(feature_names))
        except Exception:
            LOG.exception("Could not load model %s", model_id)

    @staticmethod
    def _metric_summary(meta: dict[str, Any]) -> dict[str, Any]:
        result = {}
        for key in ("mae", "rmse", "r2", "mape_percent", "c_index"):
            value = meta.get(key)
            if value is not None and np.isfinite(float(value)):
                result[key] = float(value)
        if "n_cells" in meta:
            result["n_cells"] = int(meta["n_cells"])
        if "n_records" in meta:
            result["n_records"] = int(meta["n_records"])
        return result

    def load(self) -> None:
        metrics_root = ROOT / "results" / "metrics"
        matr_models = ROOT / "models" / "matr" / "published_124"
        names = {
            "linearregression": "Linear Regression", "ridge": "Ridge Regression",
            "randomforest": "Random Forest", "extratrees": "Extra Trees",
            "catboost": "CatBoost", "xgboost": "XGBoost",
        }
        nasa_models = ROOT / "models" / "nasa" / "phase2"
        for task in ("soh", "rul"):
            keys = names.items()
            for key, label in keys:
                artifact = nasa_models / f"{task}_{key}_phase2.joblib"
                self._add_pipeline(f"nasa_{task}_{key}", f"{label} · NASA", task,
                                   artifact, artifact.with_suffix(".metadata.json"),
                                   dataset="NASA Ames · B0005/B0006/B0007/B0018", dataset_id="nasa")

        for task in ("soh", "rul"):
            for key, label in names.items():
                artifact = matr_models / task / f"{task}_{key}_phase2.joblib"
                metadata = artifact.with_suffix(".metadata.json")
                model_id = f"matr_{task}_{key}"
                self._add_pipeline(model_id, f"{label} · MATR {task.upper()}", task,
                                   artifact, metadata)
                if task == "rul" and model_id in self.models:
                    scored = pd.read_csv(metrics_root / "final_baseline_matr_rul_metrics.csv")
                    matched = scored[(scored.model == label.replace(" ", "")) &
                                     pd.to_numeric(scored.cutoff_requested_cycles, errors="coerce").eq(100)]
                    if len(matched):
                        row = matched.iloc[0]
                        self.models[model_id]["metrics"] = {
                            k: float(row[k]) for k in ("mae", "rmse", "r2", "mape_percent")
                            if pd.notna(row.get(k))
                        } | {"n_cells": int(row.n_valid_predictions)}
                        self.models[model_id]["evaluation_slice"] = "MATR RUL at 100 observed cycles; 5-fold cell-grouped OOF"

        for window in (50, 100, 150):
            for key, label in names.items():
                artifact = matr_models / "early_life" / str(window) / f"early_life_{key}_phase2.joblib"
                metadata = artifact.with_suffix(".metadata.json")
                model_id = f"matr_early_{window}_{key}"
                self._add_pipeline(model_id, f"{label} · early life ({window} cycles)",
                                   "early_life", artifact, metadata)
                if model_id in self.models:
                    self.models[model_id]["observation_window_cycles"] = window

        hybrid_dir = ROOT / "models" / "matr" / "physics_protocol_hybrid"
        hybrid_metadata = self._metadata(hybrid_dir / "metadata.json")
        comparison = pd.read_csv(metrics_root / "physics_protocol_hybrid" / "hybrid_vs_baseline.csv")
        for landmark in (50, 100, 200, 400):
            for kind in ("ridge", "catboost"):
                suffix = "joblib" if kind == "ridge" else "cbm"
                path = hybrid_dir / f"rul_physics_protocol_{kind}_landmark_{landmark}.{suffix}"
                if not path.is_file():
                    continue
                try:
                    if kind == "ridge":
                        model = joblib.load(path)
                        features = list(model.feature_names_in_)
                    else:
                        from catboost import CatBoostRegressor
                        model = CatBoostRegressor()
                        model.load_model(str(path))
                        features = list(model.feature_names_)
                    model_id = f"matr_rul_hybrid_{kind}_{landmark}"
                    summary = comparison[(comparison.task == "rul_event_only_point_metrics") &
                                         (comparison.landmark_cycle == landmark) &
                                         (comparison.hybrid_model == f"PhysicsProtocol_{kind.title()}_PointHead")]
                    metric = {}
                    if len(summary):
                        row = summary.iloc[0]
                        metric = {"mae": float(row.hybrid_mae), "rmse": float(row.hybrid_rmse),
                                  "r2": float(row.hybrid_r2), "n_cells": int(row.hybrid_n_records)}
                    self.models[model_id] = {
                        "id": model_id, "name": f"Physics/protocol {kind.title()} · RUL at cycle {landmark}",
                        "task": "rul", "dataset": "MATR · published 124", "input_type": "hybrid_landmark",
                        "dataset_id": "matr_published124",
                        "features": features, "model": model, "metrics": metric,
                        "target_definition": "Remaining cycles at landmark; observed EOL cells; source EOL <0.88 Ah",
                        "split_strategy": hybrid_metadata.get("split", "5-fold GroupKFold by cell; OOF"),
                        "landmark": landmark, "artifact_available": True,
                        "oof_model": f"PhysicsProtocol_{kind.title()}_PointHead",
                    }
                except Exception:
                    LOG.exception("Could not load hybrid %s at cycle %d", kind, landmark)

        self._load_sequence_models()
        self._load_data()

    def _load_sequence_models(self) -> None:
        checkpoint_path = ROOT / "models" / "matr" / "self_supervised_deepsurv" / "matr_cnn_lstm_deepsurv_rtx5060.pt"
        if not checkpoint_path.is_file():
            return
        try:
            import torch
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            config = checkpoint.get("config", {})
            autoencoder = ssl.CurveAutoencoder(time_steps=int(config.get("time_steps", 256)))
            autoencoder.load_state_dict(checkpoint["autoencoder_state_dict"])
            autoencoder.to(self.device).eval()
            survival = ssl.DeepSurvModel(autoencoder.encoder)
            survival.head.load_state_dict(checkpoint["survival_head_state_dict"])
            survival.to(self.device).eval()
            self.autoencoder, self.survival_model = autoencoder, survival
            self.cell_ids = list(checkpoint["cell_ids"])
            self.cell_positions = {cell: i for i, cell in enumerate(self.cell_ids)}
            self.sequence_checkpoint = checkpoint
            self.models["matr_cnn_lstm_autoencoder"] = {
                "id": "matr_cnn_lstm_autoencoder", "name": "CNN-LSTM curve autoencoder · anomaly score",
                "task": "anomaly", "dataset": "MATR · published 124", "dataset_id": "matr_published124", "input_type": "sequence",
                "features": ["V", "I", "T", "discharge_dQdV"], "model": autoencoder,
                "metrics": {}, "target_definition": "First 50 resampled intra-cycle curves; reconstruction error and p99 Mahalanobis anomaly threshold",
                "split_strategy": "5-fold grouped evaluation; final all-cell fit for demonstration",
                "artifact_available": True, "oof_model": "CNN-LSTM autoencoder",
            }
            self.models["matr_deepsurv_risk"] = {
                "id": "matr_deepsurv_risk", "name": "DeepSurv · relative risk", "task": "survival_risk",
                "dataset": "MATR · published 124", "dataset_id": "matr_published124", "input_type": "sequence",
                "features": ["V", "I", "T", "discharge_dQdV"], "model": survival,
                "metrics": {"c_index": 0.7349839523154517, "n_cells": 124},
                "target_definition": "Relative log-hazard score; not a cycle RUL or calibrated failure probability",
                "split_strategy": "5-fold GroupKFold by cell; pooled OOF C-index",
                "artifact_available": True, "oof_model": "DeepSurv",
            }
            LOG.info("Loaded CNN-LSTM and DeepSurv checkpoint on %s", self.device)
        except Exception:
            LOG.exception("Could not load CNN-LSTM/DeepSurv checkpoint")

    def _load_data(self) -> None:
        processed = ROOT / "dataset" / "processed"
        if not self.cell_ids:
            targets = pd.read_csv(processed / "ssl_deepsurv" / "matr_survival_targets.csv")
            self.cell_ids = targets.cell_id.astype(str).tolist()
            self.cell_positions = {cell: i for i, cell in enumerate(self.cell_ids)}
        # Numeric cycle feature data are precomputed by the same pipeline used to train the models.
        cycle_path = processed / "matr_cycle_features_published_124.csv"
        self.cycle_rows = pd.read_csv(cycle_path, low_memory=False)
        self.cycle_rows["cell_id"] = self.cycle_rows.cell_id.astype(str)
        self.cell_table = pd.read_csv(processed / "matr_battery_features_published_124.csv", low_memory=False)
        self.cell_table["cell_id"] = self.cell_table.cell_id.astype(str)
        self.early_table = pd.read_csv(processed / "matr_early_life_features_published_124.csv", low_memory=False)
        survival_targets = pd.read_csv(processed / "ssl_deepsurv" / "matr_survival_targets.csv")
        self.targets = survival_targets.set_index("cell_id")
        self.targets.index = self.targets.index.astype(str)
        self.landmarks = physics._build_landmarks(
            self.cycle_rows, self.cell_table, survival_targets[["cell_id", "time", "event"]]
        )
        self.tensor = np.load(processed / "ssl_deepsurv" / "matr_curves_first100_raw.npy", mmap_mode="r")
        self.observed = np.load(processed / "ssl_deepsurv" / "matr_curves_first100_observed_mask.npy", mmap_mode="r")
        self.cycle_mask = np.load(processed / "ssl_deepsurv" / "matr_curves_first100_cycle_mask.npy", mmap_mode="r")
        nasa_features = pd.read_csv(processed / "battery_cycle_features.csv", low_memory=False)
        nasa_targets = pd.read_csv(processed / "battery_targets.csv", low_memory=False)
        if len(nasa_features) != len(nasa_targets):
            raise RuntimeError("NASA feature and target row counts differ; refusing positional join.")
        self.nasa_rows = pd.concat([nasa_targets.reset_index(drop=True), nasa_features.reset_index(drop=True)], axis=1)
        self.nasa_rows["battery_id"] = self.nasa_rows.battery_id.astype(str)
        LOG.info("Loaded %d-cell MATR lookup tables (%d cycle rows)", len(self.cell_ids), len(self.cycle_rows))

    def public_models(self) -> list[dict[str, Any]]:
        result = []
        for model in self.models.values():
            result.append({k: v for k, v in model.items() if k not in {"model"}})
        return result

    def _get_model(self, model_id: str) -> dict[str, Any]:
        model = self.models.get(model_id)
        if model is None:
            raise HTTPException(404, "This trained artifact or inference path is unavailable.")
        return model

    def cell_summaries(self, dataset_id: str = "matr_published124") -> list[dict[str, Any]]:
        if dataset_id == "nasa":
            if self.nasa_rows is None:
                raise HTTPException(503, "NASA measured features are unavailable.")
            result = []
            for cell_id, rows in self.nasa_rows.groupby("battery_id", sort=True):
                rows = rows.sort_values("cycle_index")
                event = bool(rows.rul_censored.eq(False).any())
                by_cycle = rows.set_index("cycle_index")
                result.append({"cell_id": str(cell_id), "batch_id": "NASA Ames PCoE",
                    "cycle_count": int(pd.to_numeric(rows.cycle_index, errors="coerce").max()),
                    "event_observed": event,
                    "soh_at_100": _float_or_none(by_cycle.soh_percent.get(100)),
                    "soh_at_400": _float_or_none(by_cycle.soh_percent.get(400))})
            return result
        assert self.cycle_rows is not None and self.targets is not None
        valid = self.cycle_rows[self.cycle_rows.record_valid.eq(1)]
        summary = valid.groupby("cell_id", sort=True).agg(
            batch_id=("batch_id", "first"), cycle_count=("cycle_index", "max"),
        )
        # Keep cell/cycle joins explicit; no target fields enter model features.
        at100 = valid[pd.to_numeric(valid.cycle_index, errors="coerce").eq(100)].set_index("cell_id").soh_percent
        at400 = valid[pd.to_numeric(valid.cycle_index, errors="coerce").eq(400)].set_index("cell_id").soh_percent
        result = []
        for cell_id, row in summary.iterrows():
            target = self.targets.loc[cell_id]
            result.append({"cell_id": cell_id, "batch_id": row.batch_id,
                           "cycle_count": int(row.cycle_count), "event_observed": bool(target.event),
                           "soh_at_100": _float_or_none(at100.get(cell_id)),
                           "soh_at_400": _float_or_none(at400.get(cell_id))})
        return result

    def cell_detail(self, cell_id: str, dataset_id: str = "matr_published124") -> dict[str, Any]:
        if dataset_id == "nasa":
            if self.nasa_rows is None:
                raise HTTPException(503, "NASA measured features are unavailable.")
            rows = self.nasa_rows[self.nasa_rows.battery_id.eq(cell_id)].sort_values("cycle_index")
            if rows.empty:
                raise HTTPException(404, "NASA battery identifier is unavailable.")
            event = bool(rows.rul_censored.eq(False).any())
            cycles = [{"cycle_index": int(r.cycle_index), "soh_percent": _float_or_none(r.soh_percent),
                       "discharge_capacity_ah": _float_or_none(r.discharge_capacity_ah),
                       "actual_rul_cycles": _float_or_none(r.rul_cycles) if event and _float_or_none(r.rul_cycles) is not None and _float_or_none(r.rul_cycles) >= 0 else None}
                      for r in rows.itertuples(index=False)]
            life = _float_or_none(rows.eol_cycle.dropna().iloc[0]) if rows.eol_cycle.notna().any() else int(rows.cycle_index.max())
            return {"cell_id": cell_id, "batch_id": "NASA Ames PCoE", "event_observed": event,
                    "observed_life_cycles": int(life), "cycle_options": [r["cycle_index"] for r in cycles], "cycles": cycles}
        assert self.cycle_rows is not None and self.targets is not None
        if cell_id not in self.cell_positions:
            raise HTTPException(404, "Cell identifier is not in the published MATR cohort.")
        rows = self.cycle_rows[(self.cycle_rows.cell_id == cell_id) & self.cycle_rows.record_valid.eq(1)].sort_values("cycle_index")
        if rows.empty:
            raise HTTPException(404, "No valid measured cycle records for this cell.")
        target = self.targets.loc[cell_id]
        event = bool(target.event)
        cycles = []
        for row in rows.itertuples(index=False):
            cycle = int(row.cycle_index)
            cycles.append({"cycle_index": cycle, "soh_percent": _float_or_none(row.soh_percent),
                           "discharge_capacity_ah": _float_or_none(row.discharge_capacity_ah),
                           "actual_rul_cycles": max(float(target.time) - cycle, 0) if event else None})
        return {"cell_id": cell_id, "batch_id": rows.iloc[0].batch_id,
                "event_observed": event, "observed_life_cycles": int(target.time),
                "cycle_options": [r["cycle_index"] for r in cycles], "cycles": cycles}

    def cycle_detail(self, cell_id: str, cycle_index: int, dataset_id: str = "matr_published124") -> dict[str, Any]:
        if dataset_id == "nasa":
            if self.nasa_rows is None:
                raise HTTPException(503, "NASA measured features are unavailable.")
            row = self.nasa_rows[self.nasa_rows.battery_id.eq(cell_id) &
                                 pd.to_numeric(self.nasa_rows.cycle_index, errors="coerce").eq(cycle_index)]
            if row.empty:
                raise HTTPException(404, "No NASA row for this battery and cycle.")
            measured = row.iloc[0]
            event = not bool(measured.rul_censored)
            return {"cell_id": cell_id, "cycle_index": cycle_index, "batch_id": "NASA Ames PCoE",
                    "soh_percent": _float_or_none(measured.soh_percent),
                    "discharge_capacity_ah": _float_or_none(measured.discharge_capacity_ah),
                    "actual_rul_cycles": _float_or_none(measured.rul_cycles) if event else None,
                    "event_observed": event}
        assert self.cycle_rows is not None and self.targets is not None
        if cell_id not in self.cell_positions:
            raise HTTPException(404, "Cell identifier is not in the published MATR cohort.")
        row = self.cycle_rows[(self.cycle_rows.cell_id == cell_id) &
                              pd.to_numeric(self.cycle_rows.cycle_index, errors="coerce").eq(cycle_index)]
        if row.empty:
            raise HTTPException(404, "No cycle record for this cell and cycle.")
        measured = row.iloc[0]
        target = self.targets.loc[cell_id]
        return {"cell_id": cell_id, "cycle_index": cycle_index,
                "batch_id": measured.batch_id, "record_valid": bool(measured.record_valid),
                "soh_percent": _float_or_none(measured.soh_percent),
                "discharge_capacity_ah": _float_or_none(measured.discharge_capacity_ah),
                "actual_rul_cycles": max(float(target.time) - cycle_index, 0) if bool(target.event) else None,
                "event_observed": bool(target.event)}

    def _features_for(self, model: dict[str, Any], cell_id: str | None, cycle: int | None,
                      window: int | None) -> tuple[dict[str, float], dict[str, Any]]:
        if cell_id is None:
            raise HTTPException(422, "Select an actual battery cell or supply the exact feature vector.")
        if model["dataset_id"] == "nasa":
            if self.nasa_rows is None:
                raise HTTPException(503, "NASA measured features are unavailable.")
            if model["task"] == "early_life":
                raise HTTPException(422, "No NASA early-life lifetime artifact is available.")
            rows = self.nasa_rows[self.nasa_rows.battery_id.eq(cell_id)]
            if rows.empty:
                raise HTTPException(404, "NASA battery identifier is unavailable.")
            cycle = cycle or int(pd.to_numeric(rows.cycle_index, errors="coerce").max())
            selected = rows[pd.to_numeric(rows.cycle_index, errors="coerce").eq(int(cycle))]
            if selected.empty:
                raise HTTPException(422, "No NASA measured row for this cycle.")
            record = selected.iloc[0].to_dict()
            if model["task"] == "rul" and (not bool(record.get("rul_censored", True))
                                              and (_float_or_none(record.get("rul_cycles")) is None
                                                   or _float_or_none(record.get("rul_cycles")) < 0)):
                raise HTTPException(422, "This NASA observation is after its documented EOL and is not a valid RUL prediction point.")
            features = {name: _float_or_nan(record.get(name)) for name in model["features"]}
            if not any(np.isfinite(value) for value in features.values()):
                raise HTTPException(422, "The selected NASA row has no usable features for this model.")
            return features, {"cell_id": cell_id, "cycle_index": int(cycle), "row": record}
        if cell_id not in self.cell_positions:
            raise HTTPException(404, "Cell identifier is not in the published MATR cohort.")
        if model["input_type"] == "tabular" and model["task"] == "early_life":
            window = window or model.get("observation_window_cycles")
            row = self.early_table[(self.early_table.cell_id == cell_id) &
                                   (self.early_table.observation_window_cycles == int(window))]
            if row.empty:
                raise HTTPException(422, "This cell does not have the requested early-life window.")
            record = row.iloc[0].to_dict()
        elif model["input_type"] in ("tabular", "hybrid_landmark"):
            cycle = cycle or (model.get("landmark") if model["input_type"] == "hybrid_landmark" else None)
            rows = self.cycle_rows[(self.cycle_rows.cell_id == cell_id) &
                                   self.cycle_rows.record_valid.eq(1)]
            if model["input_type"] == "hybrid_landmark":
                cycle = model["landmark"]
                rows = self.landmarks[int(cycle)][self.landmarks[int(cycle)].cell_id == cell_id]
                if rows.empty:
                    raise HTTPException(422, "Cell is not eligible at this landmark (insufficient history or already at EOL).")
                record = rows.iloc[0].to_dict()
            else:
                if cycle is None:
                    cycle = int(rows.cycle_index.max())
                selected = rows[pd.to_numeric(rows.cycle_index, errors="coerce").eq(int(cycle))]
                if selected.empty:
                    raise HTTPException(422, "No valid measured row for this cycle.")
                record = selected.iloc[0].to_dict()
        else:
            record = {}
        row_target = None
        if model["task"] == "early_life":
            row_target = record
            cycle = int(window or model.get("observation_window_cycles") or 100)
        else:
            actual_row = self.cycle_rows[(self.cycle_rows.cell_id == cell_id) &
                                         pd.to_numeric(self.cycle_rows.cycle_index, errors="coerce").eq(int(cycle or 1))]
            row_target = actual_row.iloc[0].to_dict() if len(actual_row) else record
        features = {name: _float_or_nan(record.get(name)) for name in model["features"]}
        missing = [name for name, value in features.items() if not np.isfinite(value)]
        if len(missing) == len(features):
            raise HTTPException(422, "The selected row does not contain usable measurements for this model.")
        return features, {"cell_id": cell_id, "cycle_index": cycle, "row": row_target}

    def sample_features(self, model_id: str, cell_id: str, cycle: int | None,
                        window: int | None, dataset_id: str = "matr_published124") -> dict[str, Any]:
        model = self._get_model(model_id)
        if model["dataset_id"] != dataset_id:
            raise HTTPException(422, "Selected model is not trained for the chosen dataset.")
        if model["input_type"] == "sequence":
            return {"model_id": model_id, "features": {}, "input_type": "sequence"}
        features, context = self._features_for(model, cell_id, cycle, window)
        # JSON nulls are explicit missing fields; the saved sklearn pipeline owns imputation.
        safe = {name: (float(value) if np.isfinite(value) else None) for name, value in features.items()}
        return {"model_id": model_id, "cell_id": cell_id, "dataset_id": dataset_id,
                "cycle_index": context.get("cycle_index"), "features": safe,
                "input_type": model["input_type"], "source": f"actual {model['dataset']} feature row"}

    def _sequence_predict(self, model: dict[str, Any], cell_id: str) -> dict[str, Any]:
        import torch
        position = self.cell_positions.get(cell_id)
        if position is None:
            raise HTTPException(404, "Cell identifier is not in the published MATR cohort.")
        checkpoint = self.sequence_checkpoint
        raw = np.array(self.tensor[position:position + 1, :100], dtype=np.float32, copy=True)
        observed = np.array(self.observed[position:position + 1, :100], dtype=bool, copy=True)
        cycle_mask = np.array(self.cycle_mask[position:position + 1, :100], dtype=bool, copy=True)
        mean = np.asarray(checkpoint["mean"], dtype=np.float32)
        std = np.maximum(np.asarray(checkpoint["std"], dtype=np.float32), 1e-8)
        normalized = (raw - mean[None, None, None, :]) / std[None, None, None, :]
        valid = observed & np.isfinite(normalized)
        normalized[~valid] = 0.0
        length = int(cycle_mask.sum())
        x = torch.from_numpy(normalized).to(self.device)
        lengths = torch.tensor([length], dtype=torch.long, device=self.device)
        if model["task"] == "survival_risk":
            with torch.no_grad():
                risk = float(self.survival_model(x[:, :50], lengths.clamp(max=50)).cpu().numpy()[0])
            return {"prediction": risk, "unit": "relative log-risk score", "prediction_label": "Relative risk",
                    "interpretation": "Higher scores indicate higher relative hazard ranking. This is not predicted RUL or a calibrated probability."}
        with torch.no_grad():
            reconstruction, _ = self.autoencoder(x[:, :50], lengths.clamp(max=50))
        source = x[:, :50]
        mask = torch.from_numpy(valid[:, :50]).to(self.device) & torch.from_numpy(cycle_mask[:, :50, None, None]).to(self.device)
        squared = (reconstruction - source).square()
        denom = mask.sum(dim=2).clamp(min=1)
        per_feature_error = (squared * mask).sum(dim=2) / denom
        error = per_feature_error[0].detach().cpu().numpy()
        location = np.asarray(checkpoint["mahalanobis_location"], dtype=float)
        precision = np.asarray(checkpoint["mahalanobis_precision"], dtype=float)
        threshold = float(checkpoint["anomaly_threshold_p99"])
        valid_errors = error[np.isfinite(error).all(axis=1)]
        delta = valid_errors - location
        distance = np.einsum("ni,ij,nj->n", delta, precision, delta) if len(delta) else np.array([])
        anomaly_count = int((distance > threshold).sum())
        return {"prediction": float(np.mean(error)), "unit": "normalized reconstruction MSE",
                "prediction_label": "Curve reconstruction error", "anomaly_threshold": threshold,
                "anomaly_cycles": anomaly_count, "cycles_scored": int(len(distance)),
                "interpretation": "Reconstruction error above the stored training p99 Mahalanobis threshold marks a curve anomaly; it is not SoH or RUL."}

    def predict(self, request: PredictionRequest) -> dict[str, Any]:
        model = self._get_model(request.model_id)
        if model["dataset_id"] != request.dataset_id:
            raise HTTPException(422, "Selected model is not trained for the chosen dataset.")
        if model["input_type"] == "sequence":
            if not request.cell_id:
                raise HTTPException(422, "Sequence models require a MATR cell selection.")
            details = self._sequence_predict(model, request.cell_id)
            return {"model": model["name"], "model_id": model["id"], "task": model["task"],
                    "cell_id": request.cell_id, **details, "source": "actual MATR measured curves",
                    "evaluation_warning": "Live inference uses the final all-cell fit. Use the recorded OOF metrics for held-out performance."}
        manual_mode = request.features is not None
        if manual_mode:
            input_features = request.features
            extra = sorted(set(input_features) - set(model["features"]))
            missing = sorted(set(model["features"]) - set(input_features))
            if extra or missing:
                raise HTTPException(422, {"message": "Manual fields must exactly match the trained model schema.", "missing": missing[:30], "unexpected": extra[:30], "feature_count": len(model["features"])})
            context = {"cell_id": request.cell_id, "cycle_index": request.cycle_index, "row": {}}
        else:
            input_features, context = self._features_for(model, request.cell_id,
                                                         request.cycle_index,
                                                         request.observation_window_cycles)
        x = pd.DataFrame([[input_features[name] for name in model["features"]]], columns=model["features"])
        try:
            raw_prediction = float(np.asarray(model["model"].predict(x)).reshape(-1)[0])
        except Exception:
            LOG.exception("Inference failed for %s", request.model_id)
            raise HTTPException(500, "Model inference failed; check the selected observation and required inputs.")
        prediction = max(raw_prediction, 0.0) if model["task"] == "rul" else raw_prediction
        target = context.get("row") or {}
        event = None
        actual = None
        if request.dataset_id == "nasa" and self.nasa_rows is not None and request.cell_id:
            nasa_cell = self.nasa_rows[self.nasa_rows.battery_id.eq(request.cell_id)]
            event = bool(not nasa_cell.empty and nasa_cell.rul_censored.eq(False).any())
        elif request.cell_id and request.cell_id in self.targets.index:
            event = bool(self.targets.loc[request.cell_id].event)
        if model["task"] == "soh":
            actual = None if manual_mode else _float_or_none(target.get("soh_percent"))
            unit = "% SoH"
        elif model["task"] == "rul":
            if event and not manual_mode:
                actual = _float_or_none(target.get("rul_cycles"))
            unit = "cycles"
        else:
            if event and not manual_mode:
                actual = _float_or_none(target.get("cycle_life"))
            unit = "total cycles"
        abs_error = abs(prediction - actual) if actual is not None else None
        return {"model_id": model["id"], "model": model["name"], "task": model["task"],
                "prediction": prediction, "raw_prediction": raw_prediction, "unit": unit,
                "cell_id": context.get("cell_id"), "cycle_index": context.get("cycle_index"),
                "observation_window_cycles": request.observation_window_cycles or model.get("observation_window_cycles"),
                "actual": actual, "event_observed": event, "absolute_error": abs_error,
                "features_used": list(model["features"]), "feature_count": len(model["features"]),
                "source": f"actual {model['dataset']} measured feature record" if not manual_mode else "manually edited features using the exact trained schema",
                "dataset_id": request.dataset_id,
                "metrics": model["metrics"], "split_strategy": model["split_strategy"],
                "evaluation_warning": "This final all-cell refit is for live inference demonstration; the displayed stored metrics are from cell-grouped out-of-fold evaluation. The selected cell may have appeared during final fitting."}

    def evaluate(self, request: EvaluationRequest) -> dict[str, Any]:
        model = self._get_model(request.model_id)
        if model["dataset_id"] != request.dataset_id:
            raise HTTPException(422, "Selected model is not trained for the chosen dataset.")
        if model["task"] in ("anomaly", "survival_risk"):
            if model["task"] == "survival_risk":
                path = ROOT / "results" / "metrics" / "self_supervised_deepsurv" / "oof_survival_predictions.csv"
                pred = pd.read_csv(path)
                pred = pred[pred.cell_id.astype(str).eq(request.cell_id)]
                if pred.empty:
                    return {"model_id": request.model_id, "cell_id": request.cell_id, "points": [], "metrics": model["metrics"],
                            "evaluation_basis": "Pooled five-fold cell-grouped OOF; relative-risk survival ranking"}
                return {"model_id": request.model_id, "cell_id": request.cell_id,
                        "points": [{"cycle_index": int(r.time), "actual": int(r.event), "predicted": float(r.risk_score), "label": "event / censor time and relative risk"} for r in pred.itertuples()],
                        "metrics": model["metrics"], "evaluation_basis": "Pooled five-fold cell-grouped OOF. Event/censor indicator and time are shown with risk score; no direct RUL comparison."}
            return {"model_id": request.model_id, "cell_id": request.cell_id, "points": [],
                    "metrics": model["metrics"], "evaluation_basis": "CNN-LSTM reconstruction is not a regression target; use the live anomaly score and SensorTrust demo."}

        pred_path = ROOT / "results" / "predictions"
        if request.dataset_id == "nasa":
            path = pred_path / ("final_baseline_nasa_soh_predictions.csv" if model["task"] == "soh"
                                else "final_baseline_nasa_rul_predictions.csv")
            frame = pd.read_csv(path)
            frame = frame[(frame.cell_id.astype(str) == request.cell_id) &
                          (frame.model.astype(str) == model["oof_model"])]
            if model["task"] == "rul" and request.cycle_index is not None and "cutoff" in frame:
                frame = frame[pd.to_numeric(frame.cutoff, errors="coerce").eq(request.cycle_index)]
            if model["task"] == "rul" and "prediction_status" in frame:
                frame = frame[frame.prediction_status.fillna("").astype(str).ne("censored")]
            if frame.empty:
                return {"model_id": request.model_id, "cell_id": request.cell_id, "points": [],
                        "metrics": model["metrics"],
                        "evaluation_basis": "No saved NASA OOF prediction at this exact cycle/cutoff; aggregate metrics remain from the recorded NASA holdout evaluation."}
            points = []
            for row in frame.to_dict("records"):
                cycle = row.get("cycle_index", row.get("cutoff"))
                actual, predicted = _float_or_none(row.get("actual")), _float_or_none(row.get("predicted"))
                points.append({"cycle_index": int(cycle) if cycle is not None and pd.notna(cycle) else None,
                               "actual": actual, "predicted": predicted,
                               "absolute_error": abs(actual - predicted) if actual is not None and predicted is not None else None,
                               "fold": int(row["fold"]) if pd.notna(row.get("fold")) else None})
            vals = [p for p in points if p["actual"] is not None and p["predicted"] is not None]
            metric = ({"mae": float(mean_absolute_error([p["actual"] for p in vals], [p["predicted"] for p in vals])),
                       "rmse": float(mean_squared_error([p["actual"] for p in vals], [p["predicted"] for p in vals]) ** .5)} if vals else {})
            if len(vals) > 1:
                metric["r2"] = float(r2_score([p["actual"] for p in vals], [p["predicted"] for p in vals]))
            return {"model_id": request.model_id, "cell_id": request.cell_id, "points": points,
                    "metrics": metric,
                    "evaluation_basis": "Saved NASA leave-one-battery-out predictions. RUL comparison is returned only for the requested cutoff when matching stored predictions exist."}
        if model["task"] == "soh":
            path = pred_path / "final_baseline_matr_soh_predictions.csv"
            frame = pd.read_csv(path)
            frame = frame[(frame.cell_id.astype(str) == request.cell_id) &
                          (frame.model == model["oof_model"])]
            actual_col, predicted_col = "actual", "predicted"
        elif model["task"] == "rul":
            if model["input_type"] == "hybrid_landmark":
                frame = pd.read_csv(pred_path / "matr_hybrid_physics_point_heads_oof.csv")
                frame = frame[(frame.cell_id.astype(str) == request.cell_id) &
                              (frame.landmark_cycle == model["landmark"]) &
                              (frame.model == model["oof_model"]) &
                              (frame.prediction_target == "remaining_cycles")]
                actual_col, predicted_col = "remaining_lower", "oof_prediction"
            else:
                frame = pd.read_csv(pred_path / "final_baseline_matr_rul_predictions.csv")
                frame = frame[(frame.cell_id.astype(str) == request.cell_id) &
                              (frame.model == model["oof_model"]) & (frame.cutoff == 100)]
                actual_col, predicted_col = "actual", "predicted"
        else:
            frame = pd.read_csv(pred_path / "matr_early_life_predictions.csv")
            window = int(model["observation_window_cycles"])
            frame = frame[(frame.cell_id.astype(str) == request.cell_id) &
                          (frame.model == model["oof_model"]) &
                          (frame.observation_window_cycles == window)]
            actual_col, predicted_col = "actual", "predicted"
        if frame.empty:
            return {"model_id": request.model_id, "cell_id": request.cell_id, "points": [],
                    "metrics": model["metrics"], "evaluation_basis": "No saved OOF prediction for this cell/model slice."}
        if model["task"] == "rul":
            frame = frame[frame[actual_col].notna()]
        points = []
        for row in frame.to_dict("records"):
            cycle = row.get("cycle_index", row.get("landmark_cycle", row.get("observation_window_cycles")))
            actual = _float_or_none(row.get(actual_col))
            predicted = _float_or_none(row.get(predicted_col))
            points.append({"cycle_index": int(cycle) if cycle is not None and pd.notna(cycle) else None,
                           "actual": actual, "predicted": predicted,
                           "absolute_error": abs(actual - predicted) if actual is not None and predicted is not None else None,
                           "fold": int(row["fold"]) if pd.notna(row.get("fold")) else None})
        actual_values = [p["actual"] for p in points if p["actual"] is not None]
        predicted_values = [p["predicted"] for p in points if p["predicted"] is not None]
        metric = {}
        if len(actual_values):
            metric["mae"] = float(mean_absolute_error(actual_values, predicted_values))
            metric["rmse"] = float(mean_squared_error(actual_values, predicted_values) ** .5)
        if len(actual_values) > 1:
            metric["r2"] = float(r2_score(actual_values, predicted_values))
        return {"model_id": request.model_id, "cell_id": request.cell_id,
                "points": points, "metrics": metric,
                "evaluation_basis": "Saved out-of-fold predictions; this cell was held out in its recorded GroupKFold fold. RUL values refer to the same cycle landmark and MATR <0.88 Ah event definition."}

    def sensor_test(self, request: SensorTestRequest) -> dict[str, Any]:
        if self.tensor is None or self.observed is None:
            raise HTTPException(503, "Measured cycle curves are unavailable.")
        position = self.cell_positions.get(request.cell_id)
        if position is None:
            raise HTTPException(404, "Cell identifier is not in the published MATR cohort.")
        cycle_idx = request.cycle_index - 1
        if not bool(self.cycle_mask[position, cycle_idx]):
            raise HTTPException(422, "No measured curve is available at the selected cycle.")
        raw = np.array(self.tensor[position, cycle_idx], dtype=np.float64, copy=True)
        observed = np.array(self.observed[position, cycle_idx], dtype=bool, copy=True)
        raw[~observed] = np.nan
        original = raw.copy()
        modified = raw.copy()
        n = len(modified)
        start, stop = max(0, n // 3), max(1, 2 * n // 3)
        fault = request.fault_type
        if fault == "missing_readings":
            modified[start:stop:2, :3] = np.nan
        elif fault == "abnormal_voltage":
            modified[start:stop, 0] = 4.8
        elif fault == "temperature_spike":
            baseline = np.nanmedian(modified[:, 2])
            modified[start:stop, 2] = baseline + 15.0
        elif fault == "current_anomaly":
            modified[start:stop, 1] = 15.0
        elif fault == "sudden_fluctuation":
            base = np.nanmedian(modified[:, 0])
            modified[start:stop:4, 0] = base + 0.9
        elif fault == "out_of_range":
            modified[start:stop:4, 0] = -1.0
            modified[start:stop:4, 1] = 20.0
            modified[start:stop:4, 2] = 150.0
        elif fault == "stuck_reading":
            finite = modified[start, :3].copy()
            modified[start:, :3] = finite
        columns = ["voltage_v", "current_a", "temperature_c"]
        frame = pd.DataFrame(modified[:, :3], columns=columns)
        frame["source_time"] = np.linspace(0.0, 1.0, n)
        original_frame = pd.DataFrame(original[:, :3], columns=columns)
        original_frame["source_time"] = np.linspace(0.0, 1.0, n)
        config = {
            "voltage_v": {"bounds": (2.0, 4.3)},
            "current_a": {"bounds": (-10.0, 10.0)},
            "temperature_c": {"bounds": (-20.0, 100.0)},
        }
        sensor_columns = {"voltage_v": "voltage_v", "current_a": "current_a", "temperature_c": "temperature_c"}
        report = detailed_quality_report(frame, phase="discharge", sensor_columns=sensor_columns, config=config)
        baseline_report = detailed_quality_report(original_frame, phase="discharge", sensor_columns=sensor_columns, config=config)
        per_sensor = report["sensor_scores"]
        baseline_per_sensor = baseline_report["sensor_scores"]
        issues = []
        newly_detected = []
        delta_thresholds = {"missing_ratio": 0.02, "outlier_ratio": 0.02,
                            "physical_violation_ratio": 0.0, "drift_ratio": 0.25,
                            "stuck_ratio": 0.10, "noise_ratio": 0.25}
        for sensor, scores in per_sensor.items():
            if scores.get("missing_ratio", 0) > .05: issues.append(f"{sensor}: missing readings")
            if scores.get("outlier_ratio", 0) > .02: issues.append(f"{sensor}: robust outliers")
            if scores.get("physical_violation_ratio", 0) > 0: issues.append(f"{sensor}: physical bound violations")
            if scores.get("drift_ratio", 0) > .75: issues.append(f"{sensor}: drift")
            if scores.get("stuck_ratio", 0) > .1: issues.append(f"{sensor}: stuck readings")
            baseline_scores = baseline_per_sensor.get(sensor, {})
            for metric, minimum_delta in delta_thresholds.items():
                current_value = scores.get(metric)
                baseline_value = baseline_scores.get(metric)
                if (current_value is not None and baseline_value is not None
                        and np.isfinite(current_value) and np.isfinite(baseline_value)
                        and current_value - baseline_value > minimum_delta):
                    newly_detected.append(f"{sensor}: increased {metric.replace('_ratio', '').replace('_', ' ')}")
        if np.isfinite(report["temperature_consistency_flag_rate"]) and report["temperature_consistency_flag_rate"] > .05:
            issues.append("temperature: abrupt sample-to-sample changes")
            if (not np.isfinite(baseline_report["temperature_consistency_flag_rate"])
                    or report["temperature_consistency_flag_rate"] - baseline_report["temperature_consistency_flag_rate"] > .02):
                newly_detected.append("temperature: increased abrupt sample-to-sample changes")
        if np.isfinite(report["sampling_irregularity"]) and report["sampling_irregularity"] > .5:
            issues.append("time: irregular sample intervals")
        baseline_issues = []
        for sensor, scores in baseline_per_sensor.items():
            if scores.get("missing_ratio", 0) > .05: baseline_issues.append(f"{sensor}: missing readings")
            if scores.get("outlier_ratio", 0) > .02: baseline_issues.append(f"{sensor}: robust outliers")
            if scores.get("physical_violation_ratio", 0) > 0: baseline_issues.append(f"{sensor}: physical bound violations")
            if scores.get("drift_ratio", 0) > .75: baseline_issues.append(f"{sensor}: drift")
            if scores.get("stuck_ratio", 0) > .1: baseline_issues.append(f"{sensor}: stuck readings")
        if (np.isfinite(baseline_report["temperature_consistency_flag_rate"])
                and baseline_report["temperature_consistency_flag_rate"] > .05):
            baseline_issues.append("temperature: abrupt sample-to-sample changes")
        if np.isfinite(baseline_report["sampling_irregularity"]) and baseline_report["sampling_irregularity"] > .5:
            baseline_issues.append("time: irregular sample intervals")
        anomaly = bool(issues)
        baseline_anomaly = bool(baseline_issues)
        decision = decide(report["sensor_quality_score"], anomaly=anomaly,
                          sensor_issues=anomaly, uncertainty_calibrated=False)
        baseline_decision = decide(baseline_report["sensor_quality_score"], anomaly=baseline_anomaly,
                                   sensor_issues=baseline_anomaly, uncertainty_calibrated=False)
        severity = ("critical" if report["sensor_quality_score"] < 40 else
                    "high" if anomaly or report["sensor_quality_score"] < 65 else
                    "moderate" if report["sensor_quality_score"] < 85 else "low")
        stride = max(1, n // 64)
        def points(array: np.ndarray) -> list[dict[str, Any]]:
            return [{"sample": int(i), "voltage_v": _float_or_none(array[i, 0]),
                     "current_a": _float_or_none(array[i, 1]), "temperature_c": _float_or_none(array[i, 2])}
                    for i in range(0, n, stride)]
        return {"cell_id": request.cell_id, "cycle_index": request.cycle_index,
                "fault_type": fault, "source": "Actual MATR measured curves, resampled by the audited preprocessing pipeline",
                "sensor_quality": report, "baseline_sensor_quality": baseline_report,
                "baseline_detected_anomalies": baseline_issues or ["No configured SensorTrust threshold was exceeded"],
                "newly_detected_anomalies": newly_detected or ["No new threshold increase was isolated from the original trace"],
                "baseline_decision": baseline_decision,
                "detected_anomalies": issues or ["No configured SensorTrust threshold was exceeded"],
                "severity": severity, "decision": decision,
                "prediction_allowed": decision == "PREDICT",
                "uncertainty_note": "No calibrated prediction interval is available for this sensor test.",
                "points_original": points(original), "points_modified": points(modified)}


def _float_or_none(value: Any) -> float | None:
    try:
        result = float(value)
        return result if np.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _float_or_nan(value: Any) -> float:
    result = _float_or_none(value)
    return float(result) if result is not None else float("nan")


service = ModelService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    LOG.info("Starting BatteryMind inference service")
    service.load()
    app.state.service = service
    yield
    LOG.info("Stopping BatteryMind inference service")


app = FastAPI(title="BatteryMind Model API", version="1.0.0",
              description="Real inference using saved BatteryMind MATR artifacts and measured records.", lifespan=lifespan)
origins = [x.strip() for x in os.getenv("BATTERYMIND_CORS_ORIGINS", "http://127.0.0.1:5173,http://localhost:5173").split(",") if x.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False,
                   allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


@app.middleware("http")
async def request_log(request: Request, call_next):
    started = time.perf_counter()
    response = await call_next(request)
    LOG.info("%s %s %s %.1fms", request.method, request.url.path, response.status_code,
             (time.perf_counter() - started) * 1000)
    return response


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok" if service.models else "degraded", "models_loaded": len(service.models),
            "dataset_loaded": service.cycle_rows is not None, "device": service.device,
            "available_models": [m["id"] for m in service.public_models()]}


@app.get("/api/models")
def models() -> list[dict[str, Any]]:
    return service.public_models()


@app.get("/api/model-metrics")
def model_metrics() -> list[dict[str, Any]]:
    return [{"model_id": m["id"], "model": m["name"], "task": m["task"],
             "dataset": m["dataset"], "metrics": m["metrics"],
             "split_strategy": m["split_strategy"]} for m in service.public_models()]


@app.get("/api/datasets")
def datasets() -> list[dict[str, Any]]:
    count = len(service.cell_ids)
    nasa_count = len(service.nasa_rows.battery_id.unique()) if service.nasa_rows is not None else 0
    nasa_eol = int(service.nasa_rows.groupby("battery_id").rul_censored.first().eq(False).sum()) if service.nasa_rows is not None else 0
    return [{"id": "matr_published124", "name": "MATR Severson · published 124 cells",
             "cells": count, "observed_eol": 43, "right_censored": 81,
             "input": "Actual measurements and audited cycle-level features"},
            {"id": "nasa", "name": "NASA Ames · B0005/B0006/B0007/B0018",
             "cells": nasa_count, "observed_eol": nasa_eol, "right_censored": nasa_count - nasa_eol,
             "input": "Actual NASA cycle feature/target tables; no raw time series loaded by the API"}]


@app.get("/api/datasets/{dataset_id}/cells")
def cells(dataset_id: str) -> list[dict[str, Any]]:
    if dataset_id not in {"matr_published124", "nasa"}:
        raise HTTPException(404, "Dataset is not available for this inference service.")
    return service.cell_summaries(dataset_id)


@app.get("/api/datasets/{dataset_id}/cells/{cell_id}")
def cell(dataset_id: str, cell_id: str) -> dict[str, Any]:
    if dataset_id not in {"matr_published124", "nasa"}:
        raise HTTPException(404, "Dataset is not available for this inference service.")
    return service.cell_detail(cell_id, dataset_id)


@app.get("/api/datasets/{dataset_id}/cells/{cell_id}/cycles/{cycle_index}")
def cycle(dataset_id: str, cell_id: str, cycle_index: int) -> dict[str, Any]:
    if dataset_id not in {"matr_published124", "nasa"}:
        raise HTTPException(404, "Dataset is not available for this inference service.")
    return service.cycle_detail(cell_id, cycle_index, dataset_id)


@app.get("/api/sample")
def sample(model_id: str, cell_id: str, cycle_index: int | None = None,
           observation_window_cycles: int | None = None,
           dataset_id: Literal["matr_published124", "nasa"] = "matr_published124") -> dict[str, Any]:
    return service.sample_features(model_id, cell_id, cycle_index, observation_window_cycles, dataset_id)


@app.post("/api/predict")
def predict(request: PredictionRequest) -> dict[str, Any]:
    return service.predict(request)


@app.post("/api/evaluate")
def evaluate(request: EvaluationRequest) -> dict[str, Any]:
    return service.evaluate(request)


@app.post("/api/sensor-test")
def sensor_test(request: SensorTestRequest) -> dict[str, Any]:
    return service.sensor_test(request)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host=os.getenv("BATTERYMIND_HOST", "127.0.0.1"),
                port=int(os.getenv("BATTERYMIND_PORT", "8000")), reload=False)
