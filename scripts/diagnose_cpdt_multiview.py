"""Create non-inferential diagnostics for the saved multi-view CPDT runs."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_cpdt_rul import protocol_features  # noqa: E402

Q_COLS = [f"q_at_{v:.1f}v_ah" for v in np.arange(2.0, 3.61, 0.2)]
PROTOCOL_COLS = ["protocol_rate_1_c", "protocol_knee_pct", "protocol_rate_2_c",
                 "protocol_mean_rate_c", "protocol_peak_rate_c"]


def build_input_coverage(cycles: pd.DataFrame, landmarks: list[int]) -> pd.DataFrame:
    rows = []
    for cell_id, history in cycles.groupby("cell_id", sort=False):
        history = history[(history.record_valid == 1) & (history.cycle_index > 1)]
        for landmark in landmarks:
            hist = history[history.cycle_index <= landmark]
            if hist.empty or hist.cycle_index.max() < landmark:
                continue
            endpoint = hist.iloc[-1]
            qv = hist[Q_COLS].to_numpy(float)
            protocol = protocol_features(endpoint.get("policy_readable", ""))
            rows.append({"cell_id": cell_id, "landmark": landmark,
                         "sequence_length": len(hist),
                         "qv_observed_fraction": float(np.isfinite(qv).mean()),
                         "qv_cycle_observed_fraction": float(np.isfinite(qv).any(axis=1).mean()),
                         "protocol_endpoint_missing_fraction": float(pd.isna(pd.Series(protocol)[PROTOCOL_COLS]).mean())})
    return pd.DataFrame(rows)


def run() -> None:
    metrics_root = ROOT / "results" / "metrics" / "cpdt_rul"
    exp_root = metrics_root / "experiments"
    runs = []
    for seed in (42, 123, 777):
        path = exp_root / "objective_full" / f"seed_{seed}" / "oof_predictions.csv"
        pred = pd.read_csv(path)
        pred["seed"] = seed
        runs.append(pred)
    predictions = pd.concat(runs, ignore_index=True)
    actual_error = predictions[predictions.event.eq(1)].copy()
    actual_error["residual"] = actual_error.multiview_oof_rul - actual_error.remaining_observed
    per_cell = (actual_error.groupby(["cell_id", "batch_id", "landmark"], as_index=False)
                .agg(actual_rul=("remaining_observed", "first"),
                     predicted_rul_mean=("multiview_oof_rul", "mean"),
                     predicted_rul_seed_sd=("multiview_oof_rul", "std"),
                     absolute_error=("residual", lambda x: float(np.mean(np.abs(x)))),
                     signed_error=("residual", "mean"), seed_count=("seed", "nunique")))
    per_cell["absolute_error"] = per_cell.absolute_error.astype(float)
    per_cell.to_csv(metrics_root / "experiments" / "per_cell_prediction_diagnostics.csv", index=False)

    summary = []
    for landmark, group in per_cell.groupby("landmark"):
        x, y = group.actual_rul.to_numpy(float), group.predicted_rul_mean.to_numpy(float)
        summary.append({"landmark": int(landmark), "event_cells": len(group),
                        "actual_mean": float(x.mean()), "predicted_mean": float(y.mean()),
                        "mean_bias_prediction_minus_actual": float((y-x).mean()),
                        "mae_on_seed_averaged_predictions": float(np.mean(np.abs(y-x))),
                        "prediction_sd_across_seeds_mean": float(group.predicted_rul_seed_sd.mean()),
                        "prediction_sd_across_seeds_median": float(group.predicted_rul_seed_sd.median()),
                        "actual_prediction_correlation": float(np.corrcoef(x, y)[0, 1]) if len(group)>1 else np.nan,
                        "prediction_on_actual_linear_slope": float(np.polyfit(x, y, 1)[0]) if len(group)>1 else np.nan,
                        "batch_count": int(group.batch_id.nunique())})
    pd.DataFrame(summary).to_csv(metrics_root / "experiments" / "prediction_diagnostics.csv", index=False)

    cycles_path = ROOT / "dataset" / "processed" / "matr_cycle_features_published_124.csv"
    cycles = pd.read_csv(cycles_path, usecols=lambda c: c in {"cell_id", "cycle_index", "record_valid", "policy_readable", *Q_COLS})
    coverage = build_input_coverage(cycles, sorted(predictions.landmark.unique().astype(int).tolist()))
    coverage.to_csv(metrics_root / "experiments" / "input_coverage_by_cell.csv", index=False)
    coverage_summary = (coverage.groupby("landmark", as_index=False)
        .agg(cells=("cell_id", "nunique"), sequence_length_mean=("sequence_length", "mean"),
             sequence_length_min=("sequence_length", "min"), sequence_length_max=("sequence_length", "max"),
             qv_observed_fraction_mean=("qv_observed_fraction", "mean"),
             qv_cycle_observed_fraction_mean=("qv_cycle_observed_fraction", "mean"),
             protocol_endpoint_missing_fraction_mean=("protocol_endpoint_missing_fraction", "mean")))
    coverage_summary.to_csv(metrics_root / "experiments" / "input_coverage_summary.csv", index=False)

    logs = []
    for seed in (42, 123, 777):
        path = exp_root / "objective_full" / f"seed_{seed}" / "training_log.csv"
        log = pd.read_csv(path)
        log["seed"] = seed
        logs.append(log)
    training = pd.concat(logs, ignore_index=True)
    training.to_csv(metrics_root / "experiments" / "training_loss_diagnostics.csv", index=False)
    loss_rows = []
    loss_cols = ["total", "trajectory", "survival", "masked", "next"]
    for (seed, fold), group in training.groupby(["seed", "fold"]):
        group = group.sort_values("epoch")
        record = {"seed": int(seed), "fold": int(fold), "parameter_count": int(group.parameter_count.iloc[0])}
        for col in loss_cols:
            record[f"{col}_first_epoch"] = float(group[col].iloc[0])
            record[f"{col}_last_epoch"] = float(group[col].iloc[-1])
        loss_rows.append(record)
    pd.DataFrame(loss_rows).to_csv(metrics_root / "experiments" / "training_loss_fold_summary.csv", index=False)
    print("Point-error diagnostics (seed-averaged event predictions):")
    print(pd.DataFrame(summary).round(3).to_string(index=False))
    print("Input coverage by landmark:")
    print(coverage_summary.round(3).to_string(index=False))
    print("Training loss fold summary written for", len(loss_rows), "seed-folds")


if __name__ == "__main__":
    run()
