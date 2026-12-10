"""Train and evaluate CPDT-RUL on the canonical published MATR-124 cohort.

Inputs are computed from histories truncated at each landmark. Future capacity
is used only as a training trajectory target; event/censor likelihood uses the
canonical audited survival table. Evaluation splits whole battery cells.
"""
from __future__ import annotations

import json
import logging
import random
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cpdt_rul import CPDTConfig, CPDTRUL, cpdt_loss, extract_qv_curve_features  # noqa: E402

LOG = logging.getLogger("batterymind.cpdt")
LANDMARKS = (50, 100, 150, 200, 400)
Q_COLS = [f"q_at_{v:.1f}v_ah" for v in np.arange(2.0, 3.61, 0.2)]
BASE_COLS = [
    "discharge_voltage_min_v", "discharge_voltage_max_v", "discharge_voltage_mean",
    "discharge_voltage_std", "discharge_current_min", "discharge_current_max",
    "discharge_current_mean", "discharge_current_std", "discharge_temperature_mean",
    "discharge_temperature_std", "charge_duration_time_units",
    "discharge_duration_time_units", "internal_resistance", "charge_time_source_units",
    *Q_COLS,
]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def protocol_features(text: object) -> dict[str, float]:
    import re
    match = re.search(r"([\d.]+)\s*C\s*\(([\d.]+)%\)\s*-\s*([\d.]+)\s*C", str(text), re.I)
    if not match:
        return {"protocol_rate_1_c": np.nan, "protocol_knee_pct": np.nan,
                "protocol_rate_2_c": np.nan, "protocol_mean_rate_c": np.nan,
                "protocol_peak_rate_c": np.nan}
    r1, knee, r2 = map(float, match.groups())
    return {"protocol_rate_1_c": r1, "protocol_knee_pct": knee,
            "protocol_rate_2_c": r2, "protocol_mean_rate_c": r1*knee/100 + r2*(1-knee/100),
            "protocol_peak_rate_c": max(r1, r2)}


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 3:
        return np.nan
    return float(np.polyfit(x[valid] - x[valid].min(), y[valid], 1)[0])


def landmark_features(history: pd.DataFrame, landmark: int) -> tuple[dict[str, float], float] | None:
    hist = history[(history.cycle_index <= landmark) & (history.record_valid == 1)]
    if hist.empty or hist.cycle_index.max() < landmark:
        return None
    row = hist.iloc[-1]
    q0 = float(row.discharge_capacity_ah)
    if not np.isfinite(q0) or q0 <= 0:
        return None
    vals = {col: float(row[col]) if col in row and pd.notna(row[col]) else np.nan for col in BASE_COLS}
    vals["cycle_index"] = float(landmark)
    vals["capacity_at_landmark_ah"] = q0
    cap = hist.discharge_capacity_ah.to_numpy(float)
    cyc = hist.cycle_index.to_numpy(float)
    vals["capacity_slope_all_history"] = _slope(cyc, cap)
    for window in (10, 25, 50):
        tail = hist.tail(window)
        vals[f"capacity_slope_last_{window}"] = _slope(tail.cycle_index.to_numpy(float), tail.discharge_capacity_ah.to_numpy(float))
        vals[f"capacity_std_last_{window}"] = float(tail.discharge_capacity_ah.std()) if len(tail) > 1 else np.nan
    vals["capacity_change_from_first_valid"] = q0 - float(hist.iloc[0].discharge_capacity_ah)
    full_slope = vals["capacity_slope_all_history"]
    short_slope = vals["capacity_slope_last_10"]
    vals["degradation_stage_slope_ratio"] = (
        float(short_slope / full_slope) if np.isfinite(short_slope) and np.isfinite(full_slope)
        and abs(full_slope) > 1e-8 else np.nan
    )
    vals["degradation_stage_slope_change"] = (
        float(short_slope - full_slope) if np.isfinite(short_slope) and np.isfinite(full_slope) else np.nan
    )
    vals.update(extract_qv_curve_features(row))
    vals.update(protocol_features(row.get("policy_readable", "")))
    return vals, q0


def trajectory_targets(future: pd.DataFrame, landmark: int, horizon: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fut = future[(future.cycle_index > landmark) & (future.record_valid == 1)]
    if fut.empty:
        return np.zeros(horizon, np.float32), np.zeros(horizon, np.float32), np.zeros(horizon, np.float32)
    end = float(fut.cycle_index.max())
    positions = np.linspace(float(landmark + 1), end, horizon)
    cyc = fut.cycle_index.to_numpy(float)
    cap = fut.discharge_capacity_ah.to_numpy(float)
    good = np.isfinite(cyc) & np.isfinite(cap)
    if good.sum() < 2:
        n = int(good.sum())
        ds = np.zeros(horizon, np.float32); qs = np.zeros(horizon, np.float32); mask = np.zeros(horizon, np.float32)
        if n:
            ds[:n] = cyc[good][:n] - landmark; qs[:n] = cap[good][:n]; mask[:n] = 1
        return ds, qs, mask
    q = np.interp(positions, cyc[good], cap[good])
    return (positions - landmark).astype(np.float32), q.astype(np.float32), np.ones(horizon, np.float32)


def feature_columns_for(frame: pd.DataFrame, drop_features: tuple[str, ...] = ()) -> list[str]:
    """Return model inputs while excluding all identifiers and outcome fields."""
    excluded = {"cell_id", "batch_id", "landmark", "q0_ah", "remaining_observed", "event",
                "absolute_end_cycle", "eol_cycle", "oof_predicted_rul",
                "actual_rul_event_only", "ablation_prediction", "fold"}
    excluded.update(drop_features)
    return [name for name in frame.columns if name not in excluded]


def build_samples(cycles: pd.DataFrame, targets: pd.DataFrame, survival: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    labels = survival.set_index("cell_id")
    target_life = targets.groupby("cell_id", sort=False).agg(
        eol_cycle=("eol_cycle", "first"), max_cycle=("cycle_index", "max"),
        event=("rul_censored", lambda x: int(not bool(x.iloc[0]))),
    )
    records: list[dict[str, object]] = []
    all_d, all_q, all_m = [], [], []
    for cell_id, history in cycles.groupby("cell_id", sort=False):
        if cell_id not in labels.index or cell_id not in target_life.index:
            continue
        surv = labels.loc[cell_id]
        event = int(surv.event)
        absolute_end = float(surv.time)
        life = target_life.loc[cell_id]
        eol = float(life.eol_cycle) if pd.notna(life.eol_cycle) else np.nan
        history = history.sort_values("cycle_index")
        for landmark in LANDMARKS:
            if absolute_end <= landmark or (event and eol <= landmark):
                continue
            built = landmark_features(history, landmark)
            if built is None:
                continue
            feat, q0 = built
            # Use the observed EOL/censor endpoint to truncate future trajectory labels.
            fut = history[history.cycle_index <= absolute_end]
            d, q, mask = trajectory_targets(fut, landmark)
            rec: dict[str, object] = {"cell_id": cell_id, "batch_id": str(history.batch_id.iloc[0]),
                "landmark": landmark, "q0_ah": q0, "remaining_observed": absolute_end-landmark,
                "event": event, "absolute_end_cycle": absolute_end, "eol_cycle": eol}
            rec.update(feat)
            records.append(rec); all_d.append(d); all_q.append(q); all_m.append(mask)
    return pd.DataFrame(records), np.stack(all_d), np.stack(all_q), np.stack(all_m)


def fit_fold(frame: pd.DataFrame, deltas: np.ndarray, future_q: np.ndarray, masks: np.ndarray,
             train_idx: np.ndarray, eval_idx: np.ndarray, *, epochs: int, seed: int,
             device: torch.device, artifact_path: Path | None = None,
             trajectory_weight: float = 1.0, survival_weight: float = 0.15,
             drop_features: tuple[str, ...] = ()) -> tuple[np.ndarray, dict[str, object]]:
    seed_everything(seed)
    feature_cols = feature_columns_for(frame, drop_features)
    # Only features at or before the landmark are included; metadata/targets are excluded above.
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(imputer.fit_transform(frame.iloc[train_idx][feature_cols]))
    x_eval = scaler.transform(imputer.transform(frame.iloc[eval_idx][feature_cols]))
    model = CPDTRUL(CPDTConfig(input_dim=x_train.shape[1], hidden_dim=48, dropout=0.15,
                               trajectory_weight=trajectory_weight, survival_weight=survival_weight)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-3)
    tensors = [torch.as_tensor(x_train, dtype=torch.float32),
        torch.as_tensor(frame.iloc[train_idx].q0_ah.to_numpy(float, copy=True), dtype=torch.float32),
        torch.as_tensor(deltas[train_idx], dtype=torch.float32), torch.as_tensor(future_q[train_idx], dtype=torch.float32),
        torch.as_tensor(masks[train_idx], dtype=torch.float32),
        torch.as_tensor(frame.iloc[train_idx].remaining_observed.to_numpy(float, copy=True), dtype=torch.float32),
        torch.as_tensor(frame.iloc[train_idx].event.to_numpy(float, copy=True), dtype=torch.float32)]
    loader = DataLoader(TensorDataset(*tensors), batch_size=min(64, len(train_idx)), shuffle=True,
                        num_workers=0, pin_memory=device.type == "cuda")
    model.train()
    training_log: list[dict[str, float]] = []
    for epoch in range(epochs):
        epoch_stats: dict[str, float] = {}
        batches = 0
        for batch in loader:
            batch = [v.to(device, non_blocking=True) for v in batch]
            optimizer.zero_grad(set_to_none=True)
            loss, batch_stats = cpdt_loss(model, *batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite CPDT loss in epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            batches += 1
            for key, value in batch_stats.items():
                epoch_stats[key] = epoch_stats.get(key, 0.0) + value
        stats = {key: value / max(1, batches) for key, value in epoch_stats.items()}
        training_log.append({"epoch": epoch + 1, **stats})
        if (epoch + 1) % 25 == 0 or epoch == 0:
            LOG.info("Epoch %d/%d loss=%0.5f trajectory=%0.5f survival=%0.5f regularizer=%0.5f",
                     epoch + 1, epochs, stats.get("total", float("nan")),
                     stats.get("trajectory", float("nan")), stats.get("survival", float("nan")),
                     stats.get("rate_regularizer", float("nan")))
    model.eval()
    with torch.no_grad():
        pred_tensor, sigma_tensor = model.predicted_rul(
            torch.as_tensor(x_eval, dtype=torch.float32, device=device),
            torch.as_tensor(frame.iloc[eval_idx].q0_ah.to_numpy(float, copy=True), dtype=torch.float32, device=device))
        pred = pred_tensor.cpu().numpy()
        predicted_sigma = sigma_tensor.cpu().numpy()
    if artifact_path is not None:
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        z_train = scaler.transform(imputer.transform(frame.iloc[train_idx][feature_cols]))
        torch.save({"state_dict": model.cpu().state_dict(), "config": model.config.__dict__,
                    "feature_columns": feature_cols, "imputer": imputer, "scaler": scaler,
                    "training_z_min": np.quantile(z_train, .005, axis=0),
                    "training_z_max": np.quantile(z_train, .995, axis=0),
                    "seed": seed, "epochs": epochs}, artifact_path)
    return pred, {"feature_columns": feature_cols, "training_log": training_log,
                  "predicted_sigma": predicted_sigma}


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {"mae": float(mean_absolute_error(actual, predicted)),
            "rmse": float(mean_squared_error(actual, predicted) ** .5),
            "r2": float(r2_score(actual, predicted)) if len(actual) > 1 else float("nan"),
            "median_absolute_error": float(np.median(np.abs(actual-predicted))),
            "mean_bias": float(np.mean(predicted-actual)), "n_event_cells": int(len(actual))}


def concordance_index(time_values: np.ndarray, event: np.ndarray, predicted_rul: np.ndarray) -> tuple[float, int]:
    """Harrell C-index using lower predicted RUL as higher risk."""
    comparable = 0
    concordant = 0.0
    risk = -np.asarray(predicted_rul, dtype=float)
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
                concordant += 1.
            elif risk[early] == risk[late]:
                concordant += .5
    return (concordant / comparable if comparable else float("nan"), comparable)


def run(epochs: int = 100, seed: int = 42) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    data = ROOT / "dataset" / "processed"
    cycles = pd.read_csv(data / "matr_cycle_features_published_124.csv")
    targets = pd.read_csv(data / "matr_targets_published_124.csv")
    survival = pd.read_csv(data / "ssl_deepsurv" / "matr_survival_targets.csv")
    cycles = cycles[(cycles.record_valid == 1) & (cycles.cycle_index > 1)].copy()
    frame, deltas, future_q, masks = build_samples(cycles, targets, survival)
    if frame.empty:
        raise RuntimeError("No canonical MATR landmark samples were built")
    LOG.info("Built %d landmark samples from %d unique cells", len(frame), frame.cell_id.nunique())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        LOG.info("Training on %s", torch.cuda.get_device_name(0))
    else:
        LOG.warning("CUDA unavailable; training on CPU")
    groups = frame.cell_id.to_numpy()
    oof = np.full(len(frame), np.nan)
    fold_manifest = []
    training_logs = []
    splitter = GroupKFold(n_splits=5)
    model_dir = ROOT / "models" / "matr" / "cpdt_rul"
    for fold, (train_idx, test_idx) in enumerate(splitter.split(frame, groups=groups), start=1):
        LOG.info("Fold %d: %d train samples / %d held-out samples / %d held-out cells",
                 fold, len(train_idx), len(test_idx), frame.iloc[test_idx].cell_id.nunique())
        pred, details = fit_fold(frame, deltas, future_q, masks, train_idx, test_idx,
                           epochs=epochs, seed=seed+fold, device=device)
        training_logs.extend([{"fold": fold, **item} for item in details["training_log"]])
        oof[test_idx] = pred
        fold_manifest.append({"fold": fold, "train_cells": sorted(frame.iloc[train_idx].cell_id.unique().tolist()),
                              "test_cells": sorted(frame.iloc[test_idx].cell_id.unique().tolist())})
    frame["oof_predicted_rul"] = oof
    frame["actual_rul_event_only"] = np.where(frame.event.eq(1), frame.remaining_observed, np.nan)
    metric_rows = []
    pred_rows = []
    for landmark, subset in frame.groupby("landmark"):
        ev = subset[(subset.event == 1) & np.isfinite(subset.oof_predicted_rul)]
        if not ev.empty:
            cindex, comparable = concordance_index(subset.remaining_observed.to_numpy(float),
                                                    subset.event.to_numpy(int),
                                                    subset.oof_predicted_rul.to_numpy(float))
            metric_rows.append({"model": "CPDT-RUL_joint", "dataset": "MATR published124", "landmark": int(landmark),
                                "split": "5-fold GroupKFold(cell_id)", **metrics(ev.remaining_observed.to_numpy(), ev.oof_predicted_rul.to_numpy()),
                                "harrell_c_index_all_cells": cindex, "comparable_pairs": comparable,
                                "n_censored_cells": int((subset.event == 0).sum())})
        for row in subset.itertuples(index=False):
            pred_rows.append({"cell_id": row.cell_id, "batch_id": row.batch_id, "landmark": row.landmark,
                              "event": row.event, "remaining_observed": row.remaining_observed,
                              "predicted_rul": row.oof_predicted_rul,
                              "absolute_error_event_only": abs(row.oof_predicted_rul-row.remaining_observed) if row.event else np.nan})
    out = ROOT / "results" / "metrics" / "cpdt_rul"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metric_rows).to_csv(out / "cpdt_rul_oof_metrics.csv", index=False)
    pd.DataFrame(pred_rows).to_csv(out / "cpdt_rul_oof_predictions.csv", index=False)
    pd.DataFrame(training_logs).to_csv(out / "cpdt_rul_training_log.csv", index=False)
    (out / "split_manifest.json").write_text(json.dumps(fold_manifest, indent=2), encoding="utf-8")
    metadata = {"model": "CPDT-RUL joint trajectory/survival", "cohort": "canonical published MATR-124",
                "cells": int(frame.cell_id.nunique()), "events": int(survival.event.sum()),
                "censored": int((survival.event == 0).sum()), "landmarks": list(LANDMARKS),
                "eol_threshold_ah": .88, "split": "5-fold GroupKFold by cell_id", "seed": seed,
                "epochs": epochs, "device": str(device), "trajectory_future_targets_are_training_only": True,
                "metrics": metric_rows}
    (model_dir / "cpdt_rul_oof_metadata.json").parent.mkdir(parents=True, exist_ok=True)
    (model_dir / "cpdt_rul_oof_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    # Deployment artifact is fit on the full canonical cohort after OOF evaluation.
    all_idx = np.arange(len(frame))
    _, final_details = fit_fold(frame, deltas, future_q, masks, all_idx, all_idx, epochs=epochs, seed=seed,
             device=device, artifact_path=model_dir / "cpdt_rul_final.pt")
    joblib.dump({"metadata": metadata, "feature_columns": feature_columns_for(frame)},
                model_dir / "cpdt_rul_metadata.joblib")
    LOG.info("Saved OOF metrics and final artifact under %s", model_dir)
    print(pd.DataFrame(metric_rows).to_string(index=False))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(epochs=args.epochs, seed=args.seed)
