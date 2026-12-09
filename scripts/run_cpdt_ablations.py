"""Run controlled CPDT objective/feature ablations on the fixed cell folds."""
from __future__ import annotations
import json
import logging
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_cpdt_rul import LANDMARKS, build_samples, concordance_index, fit_fold

ABLATIONS = {
    "trajectory_only": {"trajectory_weight": 1., "survival_weight": 0., "drop_features": ()},
    "survival_only": {"trajectory_weight": 0., "survival_weight": .15, "drop_features": ()},
    "without_curve_features": {"trajectory_weight": 1., "survival_weight": .15,
        "drop_features": ("q_at_2.0v_ah", "q_at_2.2v_ah", "q_at_2.4v_ah", "q_at_2.6v_ah",
            "q_at_2.8v_ah", "q_at_3.0v_ah", "q_at_3.2v_ah", "q_at_3.4v_ah", "q_at_3.6v_ah",
            "qv_curve_span_ah", "qv_curve_slope_mean", "qv_curve_curvature_mean", "dq_dv_peak_v",
            "dq_dv_peak_ah_per_v", "dq_dv_area", "dv_dq_peak_ah", "dv_dq_peak_v_per_ah", "dv_dq_area")},
    "without_protocol_features": {"trajectory_weight": 1., "survival_weight": .15,
        "drop_features": ("protocol_rate_1_c", "protocol_knee_pct", "protocol_rate_2_c",
            "protocol_mean_rate_c", "protocol_peak_rate_c")},
    "without_stage_proxy": {"trajectory_weight": 1., "survival_weight": .15,
        "drop_features": ("degradation_stage_slope_ratio", "degradation_stage_slope_change")},
}


def run(epochs: int = 75, seed: int = 42) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    data = ROOT / "dataset" / "processed"
    cycles = pd.read_csv(data / "matr_cycle_features_published_124.csv")
    targets = pd.read_csv(data / "matr_targets_published_124.csv")
    survival = pd.read_csv(data / "ssl_deepsurv" / "matr_survival_targets.csv")
    cycles = cycles[(cycles.record_valid == 1) & (cycles.cycle_index > 1)]
    frame, deltas, future_q, masks = build_samples(cycles, targets, survival)
    manifest = json.loads((ROOT / "results" / "metrics" / "cpdt_rul" / "split_manifest.json").read_text(encoding="utf-8"))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rows = []
    for name, cfg in ABLATIONS.items():
        logging.info("Ablation %s on %s", name, device)
        oof = np.full(len(frame), np.nan)
        for fold_no, fold in enumerate(manifest, 1):
            train_cells, test_cells = set(fold["train_cells"]), set(fold["test_cells"])
            tr = np.flatnonzero(frame.cell_id.isin(train_cells).to_numpy())
            te = np.flatnonzero(frame.cell_id.isin(test_cells).to_numpy())
            pred, _ = fit_fold(frame, deltas, future_q, masks, tr, te,
                epochs=epochs, seed=seed + fold_no, device=device, **cfg)
            oof[te] = pred
        frame["ablation_prediction"] = oof
        for landmark, subset in frame.groupby("landmark"):
            event_rows = subset[(subset.event == 1) & np.isfinite(subset.ablation_prediction)]
            cindex, pairs = concordance_index(subset.remaining_observed.to_numpy(float),
                subset.event.to_numpy(int), subset.ablation_prediction.to_numpy(float))
            y = event_rows.remaining_observed.to_numpy(float)
            p = event_rows.ablation_prediction.to_numpy(float)
            rows.append({"ablation": name, "landmark": int(landmark), "n_event_cells": len(y),
                "n_censored_cells": int((subset.event == 0).sum()), "mae": mean_absolute_error(y,p),
                "rmse": mean_squared_error(y,p)**.5, "r2": r2_score(y,p),
                "harrell_c_index_all_cells": cindex, "comparable_pairs": pairs,
                "epochs": epochs, "seed": seed, "split": "same 5-fold GroupKFold(cell_id) manifest"})
    path = ROOT / "results" / "metrics" / "cpdt_rul" / "cpdt_rul_ablation_metrics.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=75)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.epochs, args.seed)
