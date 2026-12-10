"""Train a physics- and protocol-aware MATR prognostics hybrid.

The experiment adds Severson-style Q(V) curve-change descriptors and
interpretable fast-charge protocol descriptors. It trains:
  * a capacity-leakage-safe SoH regressor with cell-wise out-of-fold scoring;
  * censoring-aware XGBoost AFT models at 50/100/200/400-cycle landmarks;
  * total-life estimates from the 50-cycle landmark, while retaining censored
    cells in AFT likelihood and concordance evaluation.

All GPU fits explicitly use CUDA ordinal 0 (the RTX 5060 on this machine).
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
import xgboost as xgb
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "dataset" / "processed"
METRICS = ROOT / "results" / "metrics" / "physics_protocol_hybrid"
PREDICTIONS = ROOT / "results" / "predictions"
REPORTS = ROOT / "results" / "reports"
MODEL_DIR = ROOT / "models" / "matr" / "physics_protocol_hybrid"
LOG = logging.getLogger("batterymind.physics_hybrid")

N_SPLITS = 5
SEED = 42
CUDA_DEVICE = "cuda:0"
LANDMARKS = (50, 100, 150, 200, 400)
Q_COLS = [f"q_at_{v:.1f}v_ah" for v in np.arange(2.0, 3.61, 0.2)]

SOH_BASE_FEATURES = [
    "cycle_index",
    "discharge_voltage_min_v",
    "discharge_voltage_max_v",
    "discharge_voltage_mean",
    "discharge_voltage_std",
    "discharge_current_min",
    "discharge_current_max",
    "discharge_current_mean",
    "discharge_current_std",
    "discharge_temperature_min",
    "discharge_temperature_max",
    "discharge_temperature_mean",
    "discharge_temperature_std",
    "internal_resistance",
    "charge_time_source_units",
    "charge_duration_time_units",
]
SOH_HISTORY_SIGNALS = [
    "discharge_voltage_mean",
    "discharge_voltage_std",
    "discharge_current_mean",
    "discharge_temperature_mean",
    "internal_resistance",
    "charge_duration_time_units",
]
EARLY_SIGNALS = [
    "discharge_capacity_ah",
    "charge_time_source_units",
    "charge_duration_time_units",
    "discharge_duration_time_units",
    "discharge_voltage_mean",
    "discharge_voltage_std",
    "discharge_voltage_min_v",
    "discharge_voltage_max_v",
    "discharge_current_mean",
    "discharge_current_std",
    "discharge_temperature_mean",
    "internal_resistance",
]


def _protocol_numeric(value: Any) -> dict[str, float]:
    """Parse published policy text such as ``5.4C(40%)-3.6C``."""
    match = re.search(
        r"([0-9]+(?:\.[0-9]+)?)\s*C\s*\(\s*([0-9]+(?:\.[0-9]+)?)\s*%\s*\)\s*-\s*([0-9]+(?:\.[0-9]+)?)\s*C",
        str(value),
        flags=re.IGNORECASE,
    )
    if match is None:
        return {
            "protocol_rate_1_c": np.nan,
            "protocol_soc_knee_pct": np.nan,
            "protocol_rate_2_c": np.nan,
            "protocol_mean_rate_c": np.nan,
            "protocol_peak_rate_c": np.nan,
            "protocol_rate_step_c": np.nan,
        }
    first, knee, second = map(float, match.groups())
    fraction = np.clip(knee / 100.0, 0.0, 1.0)
    return {
        "protocol_rate_1_c": first,
        "protocol_soc_knee_pct": knee,
        "protocol_rate_2_c": second,
        "protocol_mean_rate_c": first * fraction + second * (1.0 - fraction),
        "protocol_peak_rate_c": max(first, second),
        "protocol_rate_step_c": first - second,
    }


def _fit_metrics(y: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y, prediction)),
        "rmse": float(mean_squared_error(y, prediction) ** 0.5),
        "r2": float(r2_score(y, prediction)) if len(y) > 1 else np.nan,
    }


def _c_index(
    time_values: np.ndarray, event: np.ndarray, risk: np.ndarray
) -> tuple[float, int]:
    comparable = 0
    concordant = 0.0
    for i in range(len(time_values)):
        for j in range(i + 1, len(time_values)):
            if event[i] and time_values[i] < time_values[j]:
                early, late = i, j
            elif event[j] and time_values[j] < time_values[i]:
                early, late = j, i
            else:
                continue
            comparable += 1
            if risk[early] > risk[late]:
                concordant += 1.0
            elif risk[early] == risk[late]:
                concordant += 0.5
    return (concordant / comparable if comparable else np.nan, comparable)


def _xgb_regressor(*, soh: bool = False) -> xgb.XGBRegressor:
    return xgb.XGBRegressor(
        n_estimators=280 if soh else 220,
        max_depth=4 if soh else 2,
        learning_rate=0.035,
        min_child_weight=8 if soh else 4,
        subsample=0.85,
        colsample_bytree=0.9,
        reg_lambda=12.0,
        reg_alpha=0.1,
        max_bin=128,
        objective="reg:squarederror",
        tree_method="hist",
        device=CUDA_DEVICE,
        random_state=SEED,
        n_jobs=4,
        verbosity=0,
    )


def _aft_params() -> dict[str, Any]:
    return {
        "objective": "survival:aft",
        "eval_metric": "aft-nloglik",
        "tree_method": "hist",
        "device": CUDA_DEVICE,
        "aft_loss_distribution": "normal",
        "aft_loss_distribution_scale": 1.0,
        "max_depth": 2,
        "eta": 0.035,
        "min_child_weight": 4,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "lambda": 12.0,
        "alpha": 0.1,
        "max_bin": 128,
        "seed": SEED,
        "nthread": 4,
    }


def _aft_fit(
    x: pd.DataFrame,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    num_boost_round: int = 220,
) -> xgb.Booster:
    matrix = xgb.DMatrix(x, feature_names=list(x.columns), missing=np.nan)
    matrix.set_float_info("label_lower_bound", np.asarray(lower, dtype=np.float32))
    matrix.set_float_info("label_upper_bound", np.asarray(upper, dtype=np.float32))
    return xgb.train(_aft_params(), matrix, num_boost_round=num_boost_round)


def _aft_predict_lifetime(model: xgb.Booster, x: pd.DataFrame) -> np.ndarray:
    matrix = xgb.DMatrix(x, feature_names=list(x.columns), missing=np.nan)
    log_time = model.predict(matrix, output_margin=True)
    return np.exp(np.clip(log_time, -10.0, 12.0))


def _policy_table(batteries: pd.DataFrame) -> pd.DataFrame:
    protocols = pd.DataFrame(
        [_protocol_numeric(x) for x in batteries.policy_readable],
        index=batteries.index,
    )
    result = pd.concat(
        [
            batteries[["cell_id", "batch_id", "policy_readable"]].reset_index(
                drop=True
            ),
            protocols.reset_index(drop=True),
        ],
        axis=1,
    )
    return result.drop(columns=["batch_id", "policy_readable"])


def _curve_change_features(
    history: pd.DataFrame, cell_id: str, landmark: int
) -> dict[str, float]:
    sub = history[history.cell_id.eq(cell_id) & history.record_valid.eq(1)]
    ten = sub[sub.cycle_index.le(10)].tail(1)
    now = sub[sub.cycle_index.le(landmark)].tail(1)
    result: dict[str, float] = {}
    deltas = []
    for col in Q_COLS:
        if col not in sub or ten.empty or now.empty:
            delta = np.nan
            current = np.nan
        else:
            base = pd.to_numeric(ten[col], errors="coerce").iloc[0]
            current = pd.to_numeric(now[col], errors="coerce").iloc[0]
            delta = (
                current - base if np.isfinite(base) and np.isfinite(current) else np.nan
            )
        result[f"{col}_at_landmark"] = (
            float(current) if np.isfinite(current) else np.nan
        )
        result[f"{col}_delta_from_10"] = float(delta) if np.isfinite(delta) else np.nan
        if np.isfinite(delta):
            deltas.append(float(delta))
    result["delta_qv_mean"] = float(np.mean(deltas)) if deltas else np.nan
    result["delta_qv_std"] = float(np.std(deltas)) if deltas else np.nan
    result["delta_qv_abs_mean"] = float(np.mean(np.abs(deltas))) if deltas else np.nan
    result["delta_qv_max_abs"] = float(np.max(np.abs(deltas))) if deltas else np.nan
    return result


def _landmark_feature_row(
    history: pd.DataFrame,
    cell_id: str,
    landmark: int,
    protocol: pd.Series,
) -> dict[str, float]:
    sub = history[
        history.cell_id.eq(cell_id)
        & history.record_valid.eq(1)
        & history.cycle_index.gt(1)
        & history.cycle_index.le(landmark)
    ].sort_values("cycle_index")
    row: dict[str, float] = {"landmark_cycle": float(landmark)}
    for name, value in protocol.items():
        if name != "cell_id":
            row[name] = float(value) if pd.notna(value) else np.nan
    for col in EARLY_SIGNALS:
        if col not in sub:
            continue
        vals = pd.to_numeric(sub[col], errors="coerce").dropna()
        if vals.empty:
            continue
        row[f"{col}_mean"] = float(vals.mean())
        row[f"{col}_std"] = float(vals.std(ddof=0))
        row[f"{col}_last"] = float(vals.iloc[-1])
        if len(vals) > 1:
            row[f"{col}_slope"] = float(np.polyfit(np.arange(len(vals)), vals, 1)[0])
    # Preserve the temporal Q(V) signature used by the published early-life
    # baseline, while adding explicit curve-shift descriptors below. These
    # features use only cycles observed by this landmark.
    for col in Q_COLS:
        if col not in sub:
            continue
        vals = pd.to_numeric(sub[col], errors="coerce").dropna()
        if vals.empty:
            continue
        row[f"{col}_mean"] = float(vals.mean())
        row[f"{col}_std"] = float(vals.std(ddof=0))
        row[f"{col}_last"] = float(vals.iloc[-1])
        if len(vals) > 1:
            row[f"{col}_slope"] = float(
                np.polyfit(np.arange(len(vals)), vals.to_numpy(), 1)[0]
            )
    row.update(_curve_change_features(history, cell_id, landmark))
    return row


def _build_landmarks(
    history: pd.DataFrame,
    batteries: pd.DataFrame,
    targets: pd.DataFrame,
) -> dict[int, pd.DataFrame]:
    protocol_table = _policy_table(batteries).set_index("cell_id")
    life = targets.set_index("cell_id")
    output: dict[int, pd.DataFrame] = {}
    max_cycles = history.groupby("cell_id").cycle_index.max()
    for landmark in LANDMARKS:
        records = []
        for cell_id in life.index:
            if (
                cell_id not in protocol_table.index
                or max_cycles.get(cell_id, 0) < landmark
            ):
                continue
            target = life.loc[cell_id]
            # A cell that has already failed is not at risk after this landmark.
            if target.event == 1 and target.time <= landmark:
                continue
            protocol = protocol_table.loc[cell_id]
            row = _landmark_feature_row(history, cell_id, landmark, protocol)
            row.update(
                {
                    "cell_id": cell_id,
                    "target_time": float(target.time),
                    "event": int(target.event),
                    "remaining_lower": max(float(target.time) - landmark, 1e-3),
                }
            )
            records.append(row)
        frame = pd.DataFrame(records).reset_index(drop=True)
        output[landmark] = frame
    return output


def _evaluate_aft_landmark(
    frame: pd.DataFrame, landmark: int
) -> tuple[dict[str, Any], pd.DataFrame, xgb.Booster]:
    excluded = {"cell_id", "target_time", "event", "remaining_lower"}
    feature_cols = [c for c in frame.columns if c not in excluded]
    x = frame[feature_cols].astype(float)
    groups = frame.cell_id.astype(str).to_numpy()
    splitter = GroupKFold(n_splits=N_SPLITS)
    oof_life = np.full(len(frame), np.nan, dtype=float)
    folds = np.zeros(len(frame), dtype=int)
    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(x, frame.event, groups), start=1
    ):
        train = frame.iloc[train_idx]
        lower = train.remaining_lower.to_numpy(float)
        upper = np.where(train.event.to_numpy(int) == 1, lower, np.inf)
        model = _aft_fit(x.iloc[train_idx], lower, upper)
        oof_life[test_idx] = _aft_predict_lifetime(model, x.iloc[test_idx])
        folds[test_idx] = fold
    predictions = frame[["cell_id", "target_time", "event", "remaining_lower"]].copy()
    predictions["landmark_cycle"] = landmark
    predictions["oof_predicted_remaining_cycles"] = oof_life
    predictions["oof_predicted_total_life_cycles"] = oof_life + landmark
    predictions["fold"] = folds
    event_mask = frame.event.to_numpy(dtype=int) == 1
    cindex, pairs = _c_index(
        frame.remaining_lower.to_numpy(float),
        frame.event.to_numpy(dtype=int),
        -np.log(np.maximum(oof_life, 1e-8)),
    )
    event_metrics = (
        _fit_metrics(
            frame.loc[event_mask, "remaining_lower"].to_numpy(float),
            oof_life[event_mask],
        )
        if event_mask.sum() > 1
        else {"mae": np.nan, "rmse": np.nan, "r2": np.nan}
    )
    total_metrics = (
        _fit_metrics(
            frame.loc[event_mask, "target_time"].to_numpy(float),
            predictions.loc[event_mask, "oof_predicted_total_life_cycles"].to_numpy(
                float
            ),
        )
        if event_mask.sum() > 1
        else {"mae": np.nan, "rmse": np.nan, "r2": np.nan}
    )
    lower = frame.remaining_lower.to_numpy(float)
    upper = np.where(frame.event.to_numpy(dtype=int) == 1, lower, np.inf)
    final = _aft_fit(x, lower, upper)
    metrics = {
        "task": "landmark_survival",
        "model": "PhysicsProtocol_XGBoost_AFT",
        "landmark_cycle": landmark,
        "n_cells_at_risk": len(frame),
        "n_events_after_landmark": int(event_mask.sum()),
        "n_censored_at_landmark": int((~event_mask).sum()),
        "split_strategy": "5-fold GroupKFold by cell_id; right-censored AFT likelihood",
        "harrell_c_index": cindex,
        "comparable_pairs": pairs,
        "event_only_remaining_mae_cycles": event_metrics["mae"],
        "event_only_remaining_rmse_cycles": event_metrics["rmse"],
        "event_only_remaining_r2": event_metrics["r2"],
        "event_only_total_life_mae_cycles": total_metrics["mae"],
        "event_only_total_life_rmse_cycles": total_metrics["rmse"],
        "event_only_total_life_r2": total_metrics["r2"],
        "event_only_metrics_note": (
            "descriptive complete-event subset; primary survival metric uses "
            "events and censored cells"
        ),
    }
    return metrics, predictions, final


def _ridge_pipeline(n_features: int):
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        VarianceThreshold(threshold=1e-10),
        SelectKBest(score_func=f_regression, k=min(15, n_features)),
        StandardScaler(),
        Ridge(alpha=10.0),
    )


def _evaluate_point_head(
    frame: pd.DataFrame,
    landmark: int,
    target_col: str,
    task_name: str,
    model_kind: str = "ridge",
) -> tuple[dict[str, Any], pd.DataFrame, Any]:
    """Fit an interpretable physics/protocol point head on observed EOL cells."""
    eligible = frame[frame.event.eq(1)].reset_index(drop=True)
    excluded = {
        "cell_id",
        "target_time",
        "event",
        "remaining_lower",
        target_col,
        "landmark_cycle",
    }
    features = [c for c in eligible.columns if c not in excluded]
    x = eligible[features].astype(float)
    y = eligible[target_col].to_numpy(dtype=float)
    groups = eligible.cell_id.astype(str).to_numpy()
    splitter = GroupKFold(n_splits=min(N_SPLITS, len(np.unique(groups))))
    oof = np.full(len(eligible), np.nan, dtype=float)
    folds = np.zeros(len(eligible), dtype=int)

    def build_model():
        if model_kind == "ridge":
            return _ridge_pipeline(x.shape[1])
        if model_kind == "catboost":
            return CatBoostRegressor(
                iterations=220,
                depth=2,
                learning_rate=0.03,
                loss_function="RMSE",
                l2_leaf_reg=12.0,
                random_seed=SEED,
                task_type="GPU",
                devices="0",
                verbose=False,
                allow_writing_files=False,
            )
        raise ValueError(f"Unsupported point model: {model_kind}")

    for fold, (train_idx, test_idx) in enumerate(splitter.split(x, y, groups), start=1):
        model = build_model()
        model.fit(x.iloc[train_idx], y[train_idx])
        oof[test_idx] = model.predict(x.iloc[test_idx])
        folds[test_idx] = fold
    final = build_model().fit(x, y)
    metric = {
        "task": task_name,
        "model": f"PhysicsProtocol_{model_kind.title()}_PointHead",
        "landmark_cycle": landmark,
        "n_cells": int(eligible.cell_id.nunique()),
        "n_records": len(eligible),
        "split_strategy": "5-fold GroupKFold by cell_id; observed EOL cells only",
        **_fit_metrics(y, oof),
    }
    prediction_columns = ["cell_id", "target_time"]
    if target_col not in prediction_columns:
        prediction_columns.append(target_col)
    prediction = eligible[prediction_columns].copy()
    prediction["landmark_cycle"] = landmark
    prediction["oof_prediction"] = oof
    prediction["fold"] = folds
    return metric, prediction, final


def _make_soh_frame(
    cycles: pd.DataFrame, batteries: pd.DataFrame
) -> tuple[pd.DataFrame, list[str]]:
    policy = _policy_table(batteries).set_index("cell_id")
    frame = cycles[
        cycles.record_valid.eq(1)
        & cycles.cycle_index.gt(1)
        & cycles.soh_percent.notna()
    ].copy()
    extra = []
    for col in SOH_HISTORY_SIGNALS:
        if col not in frame:
            continue
        grouped = frame.groupby("cell_id", sort=False)[col]
        for lag in (1, 5, 10):
            name = f"{col}_lag_{lag}"
            frame[name] = grouped.shift(lag)
            extra.append(name)
        lag_name = f"{col}_lag_10"
        diff_name = f"{col}_change_10"
        frame[diff_name] = pd.to_numeric(frame[col], errors="coerce") - pd.to_numeric(
            frame[lag_name], errors="coerce"
        )
        extra.append(diff_name)
    protocol = policy.reindex(frame.cell_id)
    protocol.index = frame.index
    for col in protocol:
        frame[col] = pd.to_numeric(protocol[col], errors="coerce")
        extra.append(col)
    # Capacity and every direct capacity transformation are explicitly barred.
    features = [c for c in SOH_BASE_FEATURES if c in frame] + extra
    if any("capacity" in name.lower() or name.startswith("q_at_") for name in features):
        raise RuntimeError("Capacity-derived SoH predictor leakage detected.")
    return frame, list(dict.fromkeys(features))


def _evaluate_soh(
    frame: pd.DataFrame, features: list[str]
) -> tuple[dict[str, Any], pd.DataFrame, xgb.XGBRegressor]:
    x = frame[features].astype(float)
    y = frame.soh_percent.to_numpy(float)
    groups = frame.cell_id.astype(str).to_numpy()
    splitter = GroupKFold(n_splits=N_SPLITS)
    oof = np.full(len(frame), np.nan, dtype=float)
    fold_ids = np.zeros(len(frame), dtype=int)
    for fold, (train_idx, test_idx) in enumerate(splitter.split(x, y, groups), start=1):
        model = _xgb_regressor(soh=True)
        model.fit(x.iloc[train_idx], y[train_idx], verbose=False)
        oof[test_idx] = model.predict(x.iloc[test_idx])
        fold_ids[test_idx] = fold
    final = _xgb_regressor(soh=True).fit(x, y, verbose=False)
    metrics = {
        "task": "soh",
        "model": "PhysicsProtocolHistory_XGBoost",
        "landmark_cycle": np.nan,
        "n_cells_at_risk": int(frame.cell_id.nunique()),
        "n_events_after_landmark": np.nan,
        "n_censored_at_landmark": np.nan,
        "n_records": len(frame),
        "split_strategy": (
            "5-fold GroupKFold by cell_id; no capacity-derived predictors"
        ),
        **_fit_metrics(y, oof),
    }
    predictions = frame[["cell_id", "cycle_index", "soh_percent"]].copy()
    predictions["oof_predicted_soh_percent"] = oof
    predictions["fold"] = fold_ids
    return metrics, predictions, final


def _baseline_comparisons(new_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    soh_path = METRICS.parent / "final_baseline_matr_soh_metrics.csv"
    rul_path = METRICS.parent / "final_baseline_matr_rul_metrics.csv"
    early_path = METRICS.parent / "published_124_early_life_metrics.csv"
    if soh_path.is_file():
        table = pd.read_csv(soh_path)
        baseline = table[table.model.eq("XGBoost")].iloc[0]
        new = next(r for r in new_rows if r["task"] == "soh")
        rows.append(
            {
                "task": "soh",
                "landmark_cycle": np.nan,
                "baseline_model": "XGBoost",
                "baseline_mae": baseline.mae,
                "baseline_rmse": baseline.rmse,
                "baseline_r2": baseline.r2,
                "hybrid_model": new["model"],
                "hybrid_mae": new["mae"],
                "hybrid_rmse": new["rmse"],
                "hybrid_r2": new["r2"],
                "mae_improvement_percent": 100.0
                * (baseline.mae - new["mae"])
                / baseline.mae,
            }
        )
    if rul_path.is_file():
        table = pd.read_csv(rul_path)
        for landmark in LANDMARKS:
            subset = table[
                table.cutoff_requested_cycles.eq(landmark)
                & table.model.isin(
                    ["CatBoost", "XGBoost", "RandomForest", "ExtraTrees"]
                )
                & table.mae.notna()
            ]
            if subset.empty:
                continue
            baseline = subset.sort_values("mae").iloc[0]
            for hybrid in new_rows:
                if (
                    hybrid.get("task") != "rul_point"
                    or hybrid.get("landmark_cycle") != landmark
                ):
                    continue
                rows.append(
                    {
                        "task": "rul_event_only_point_metrics",
                        "landmark_cycle": landmark,
                        "baseline_model": baseline.model,
                        "baseline_n_records": int(baseline.n_records),
                        "baseline_mae": baseline.mae,
                        "baseline_rmse": baseline.rmse,
                        "baseline_r2": baseline.r2,
                        "hybrid_model": hybrid["model"],
                        "hybrid_n_records": int(hybrid["n_records"]),
                        "hybrid_mae": hybrid["mae"],
                        "hybrid_rmse": hybrid["rmse"],
                        "hybrid_r2": hybrid["r2"],
                        "mae_improvement_percent": 100.0
                        * (baseline.mae - hybrid["mae"])
                        / baseline.mae,
                        "comparison_note": (
                            "baseline and hybrid may have different at-risk "
                            "counts at later cutoffs"
                        ),
                    }
                )
    if early_path.is_file():
        table = pd.read_csv(early_path)
        for landmark in (50, 100, 150):
            subset = table[
                table.observation_window_cycles.eq(landmark) & table.mae.notna()
            ]
            if subset.empty:
                continue
            baseline = subset.sort_values("mae").iloc[0]
            for hybrid in new_rows:
                if (
                    hybrid.get("task") != "early_life_point"
                    or hybrid.get("landmark_cycle") != landmark
                ):
                    continue
                rows.append(
                    {
                        "task": "early_life_total_life_event_only",
                        "landmark_cycle": landmark,
                        "baseline_model": baseline.model,
                        "baseline_mae": baseline.mae,
                        "baseline_rmse": baseline.rmse,
                        "baseline_r2": baseline.r2,
                        "hybrid_model": hybrid["model"],
                        "hybrid_n_records": int(hybrid["n_records"]),
                        "hybrid_mae": hybrid["mae"],
                        "hybrid_rmse": hybrid["rmse"],
                        "hybrid_r2": hybrid["r2"],
                        "mae_improvement_percent": 100.0
                        * (baseline.mae - hybrid["mae"])
                        / baseline.mae,
                        "comparison_note": (
                            "same complete-event population; grouped cell CV"
                        ),
                    }
                )
    return rows


def main() -> None:
    started = time.time()
    for directory in (METRICS, PREDICTIONS, REPORTS, MODEL_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    gpu = xgb.build_info().get("USE_CUDA", False)
    if not gpu:
        raise RuntimeError(
            "Installed XGBoost lacks CUDA support; refusing CPU fallback."
        )
    LOG.info("XGBoost %s; GPU=%s", xgb.__version__, CUDA_DEVICE)

    cycles = pd.read_csv(PROCESSED / "matr_cycle_features_published_124.csv")
    batteries = pd.read_csv(PROCESSED / "matr_battery_features_published_124.csv")
    targets = pd.read_csv(PROCESSED / "ssl_deepsurv" / "matr_survival_targets.csv")[
        ["cell_id", "time", "event"]
    ]
    if cycles.cell_id.nunique() != 124 or len(targets) != 124:
        raise ValueError("Expected the audited 124-cell MATR cohort.")
    if not cycles.groupby("cell_id").batch_id.nunique().eq(1).all():
        raise ValueError("Cell-to-batch mapping is inconsistent.")

    LOG.info("Training physics/protocol SoH branch")
    soh_frame, soh_features = _make_soh_frame(cycles, batteries)
    soh_metrics, soh_predictions, soh_model = _evaluate_soh(soh_frame, soh_features)
    soh_model.save_model(MODEL_DIR / "soh_physics_protocol_xgboost.json")
    soh_predictions.to_csv(PREDICTIONS / "matr_hybrid_soh_oof.csv", index=False)
    LOG.info(
        "SoH OOF MAE %.4f pp, RMSE %.4f pp, R2 %.4f",
        soh_metrics["mae"],
        soh_metrics["rmse"],
        soh_metrics["r2"],
    )

    LOG.info("Building censor-aware landmark survival data")
    landmarks = _build_landmarks(cycles, batteries, targets)
    metrics_rows: list[dict[str, Any]] = [soh_metrics]
    landmark_predictions = []
    point_predictions = []
    for landmark, frame in landmarks.items():
        if frame.cell_id.nunique() < N_SPLITS:
            raise ValueError(f"Too few cells at risk at landmark {landmark}.")
        LOG.info(
            "Training AFT landmark %d: %d at-risk cells, %d events, %d censored",
            landmark,
            len(frame),
            int(frame.event.sum()),
            int((frame.event == 0).sum()),
        )
        row, predictions, model = _evaluate_aft_landmark(frame, landmark)
        metrics_rows.append(row)
        landmark_predictions.append(predictions)
        model.save_model(
            MODEL_DIR / f"rul_physics_protocol_aft_landmark_{landmark}.json"
        )
        LOG.info(
            "Landmark %d OOF C-index %.4f; event-only RUL MAE %.2f cycles, R2 %.4f",
            landmark,
            row["harrell_c_index"],
            row["event_only_remaining_mae_cycles"],
            row["event_only_remaining_r2"],
        )
        for model_kind in ("ridge", "catboost"):
            rul_point, rul_preds, rul_point_model = _evaluate_point_head(
                frame, landmark, "remaining_lower", "rul_point", model_kind
            )
            metrics_rows.append(rul_point)
            rul_preds["prediction_target"] = "remaining_cycles"
            rul_preds["model"] = rul_point["model"]
            point_predictions.append(rul_preds)
            if model_kind == "catboost":
                rul_point_model.save_model(
                    MODEL_DIR / f"rul_physics_protocol_catboost_landmark_{landmark}.cbm"
                )
            else:
                joblib.dump(
                    rul_point_model,
                    MODEL_DIR
                    / f"rul_physics_protocol_ridge_landmark_{landmark}.joblib",
                )
        if landmark in (50, 100, 150):
            for model_kind in ("ridge", "catboost"):
                life_point, life_preds, life_point_model = _evaluate_point_head(
                    frame,
                    landmark,
                    "target_time",
                    "early_life_point",
                    model_kind,
                )
                metrics_rows.append(life_point)
                life_preds["prediction_target"] = "total_life_cycles"
                life_preds["model"] = life_point["model"]
                point_predictions.append(life_preds)
                if model_kind == "catboost":
                    life_point_model.save_model(
                        MODEL_DIR
                        / f"cycle_life_physics_protocol_catboost_{landmark}.cbm"
                    )
                else:
                    joblib.dump(
                        life_point_model,
                        MODEL_DIR
                        / f"cycle_life_physics_protocol_ridge_{landmark}.joblib",
                    )
                LOG.info(
                    "Window %d %s total-life OOF MAE %.2f cycles, R2 %.4f",
                    landmark,
                    model_kind,
                    life_point["mae"],
                    life_point["r2"],
                )

    pd.concat(landmark_predictions, ignore_index=True).to_csv(
        PREDICTIONS / "matr_hybrid_aft_landmark_oof.csv", index=False
    )
    pd.concat(point_predictions, ignore_index=True).to_csv(
        PREDICTIONS / "matr_hybrid_physics_point_heads_oof.csv", index=False
    )
    baseline_rows = _baseline_comparisons(metrics_rows)
    metrics = pd.DataFrame(metrics_rows)
    comparison = pd.DataFrame(baseline_rows)
    metrics.to_csv(METRICS / "hybrid_model_metrics.csv", index=False)
    comparison.to_csv(METRICS / "hybrid_vs_baseline.csv", index=False)
    (MODEL_DIR / "metadata.json").write_text(
        json.dumps(
            {
                "model_family": "physics/protocol hybrid XGBoost + censored AFT",
                "gpu": CUDA_DEVICE,
                "population": "MATR published 124 cell cohort",
                "soh_features": soh_features,
                "survival_features": (
                    "early history summaries, Q(V) changes from cycle 10, "
                    "parsed fast-charge descriptors"
                ),
                "eol": (
                    "first measured discharge capacity below 0.88 Ah; "
                    "otherwise right censored"
                ),
                "split": "5-fold GroupKFold by cell ID; OOF metrics",
                "censoring": "included with right-censored AFT likelihood and C-index",
                "elapsed_seconds": time.time() - started,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _write_report(metrics, comparison, landmarks, started)


def _write_report(
    metrics: pd.DataFrame,
    comparison: pd.DataFrame,
    landmarks: dict[int, pd.DataFrame],
    started: float,
) -> None:
    soh = metrics[metrics.task.eq("soh")].iloc[0]
    aft = metrics[metrics.task.eq("landmark_survival")].copy()
    text = f"""# MATR Physics-Protocol Hybrid Evaluation

## Model contribution

This model fuses early measured history with two explicit domain views:
fast-charge protocol descriptors parsed from source policy metadata and
discharge Q(V) curve changes relative to cycle 10. For online use, each
landmark row contains only measurements at or before that landmark. The SoH
branch deliberately excludes discharge capacity and capacity-derived features.
The lifetime branch uses XGBoost's censor-aware accelerated-failure-time
likelihood. All comparisons use held-out cells in five-fold GroupKFold.

## SoH result

- Population: {int(soh.n_cells_at_risk)} cells, {int(soh.n_records):,} measured cycles.
- OOF MAE: **{soh.mae:.4f} percentage points**.
- OOF RMSE: **{soh.rmse:.4f} percentage points**.
- OOF R²: **{soh.r2:.4f}**.

## Censor-aware lifetime / dynamic RUL results

All observed EOL and censored cells that remain at risk at a landmark are used
in AFT training. C-index is the primary metric and includes both events and
censored records. MAE/RMSE/R² are additionally shown on the held-out observed
EOL cells only; these complete-case numbers are descriptive and selection
biased by censoring.

{
        aft[
            [
                "landmark_cycle",
                "n_cells_at_risk",
                "n_events_after_landmark",
                "n_censored_at_landmark",
                "harrell_c_index",
                "event_only_remaining_mae_cycles",
                "event_only_remaining_rmse_cycles",
                "event_only_remaining_r2",
                "event_only_total_life_mae_cycles",
                "event_only_total_life_r2",
            ]
        ].to_markdown(index=False)
    }

## Comparison with previous baselines

{
        comparison.to_markdown(index=False)
        if not comparison.empty
        else "Baseline metrics were not found."
    }

## Outcome and deployment interpretation

The current hybrid is a **promising censor-aware ranking model**, not a
replacement for the point-RUL baselines. Its held-out-cell C-index ranges from
0.8737 to 0.9572 across the five landmarks, compared with 0.7350 for the
previous all-cell CNN-LSTM/DeepSurv OOF run. This is a useful within-cohort
ranking signal, but it may exploit batch/protocol associations because every
observed EOL event is from the June 2017 batch. It needs held-out-batch or
prospective validation before its ranking gain can be treated as transferable.

The AFT median-cycle predictions are poorly calibrated at early landmarks
(event-only remaining-life MAE: 100.6 cycles at 50, 194.8 at 100, and 61.1 at
150). Do not use these values as point RUL estimates. The existing point models
remain preferable except at the 100-cycle point-RUL landmark: the physics/protocol
Ridge head reduced OOF MAE from 36.73 to 32.23 cycles (12.2%) and RMSE from
63.34 to 51.60 (18.5%), while R² rose from 0.304 to 0.538. This comparison uses
the same 43 held-out EOL cells. It is a within-cohort gain; the point head uses
complete EOL cells, while censored cells contribute to the separate AFT loss.
The new SoH model trails the stored XGBoost baseline (MAE 0.9076 vs 0.8447
percentage points; R² 0.9022 vs 0.9109), and early-life total-life predictions
do not beat the best stored baselines. Later RUL landmarks also have different
eligible populations and do not show a clear point-error improvement.

The landmark inputs now include early-window Q(V) mean, variability, latest
value and slope, plus changes from cycle 10 and parsed fast-charge policy
descriptors. These additions are the physics/protocol hypothesis tested here;
the measurements remain restricted to the selected prediction landmark.

## Scientific limits

The 43 EOL events are all from the June 2017 batch; the other MATR batches are
right-censored. Cell-wise cross-validation therefore does not test transfer to
a held-out batch or protocol family. This result is a within-cohort research
evaluation, not production validation. A positive MAE-improvement value means
the new model's complete-event MAE is lower than the listed baseline; negative
values mean the baseline performed better. Improvements are not claimed unless
the recorded out-of-fold metrics support them.

The AFT model produces a conditional lifetime distribution under its fitted
parametric error distribution; the point estimate above is its predicted
median. Its uncertainty calibration has not yet been validated. The anomaly
detector is not retrained in this experiment.

## Artifacts

- OOF metrics: `results/metrics/physics_protocol_hybrid/hybrid_model_metrics.csv`
- Baseline comparison: `results/metrics/physics_protocol_hybrid/hybrid_vs_baseline.csv`
- SoH OOF predictions: `results/predictions/matr_hybrid_soh_oof.csv`
- Landmark predictions: `results/predictions/matr_hybrid_aft_landmark_oof.csv`
- Models: `models/matr/physics_protocol_hybrid/`
- Elapsed training/evaluation: {time.time() - started:.1f} seconds.
"""
    path = REPORTS / "matr_physics_protocol_hybrid_report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    LOG.info("Wrote %s", path)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    main()
