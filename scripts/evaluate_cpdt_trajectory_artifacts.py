"""Evaluate saved alternative trajectory checkpoints without retraining."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from cpdt_trajectory_alternatives import (MonotoneTrajectoryAlternative,
                                          TrajectoryAlternativeConfig)
from train_cpdt_rul import build_samples, feature_columns_for


def run() -> None:
    data = ROOT / "dataset" / "processed"
    cycles = pd.read_csv(data / "matr_cycle_features_published_124.csv")
    targets = pd.read_csv(data / "matr_targets_published_124.csv")
    survival = pd.read_csv(data / "ssl_deepsurv" / "matr_survival_targets.csv")
    cycles = cycles[(cycles.record_valid.eq(1)) & (cycles.cycle_index.gt(1))].copy()
    frame, deltas, future_q, masks = build_samples(cycles, targets, survival)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    output_root = ROOT / "results" / "metrics" / "cpdt_rul" / "trajectory_alternatives"
    for model_dir in sorted(p for p in (ROOT / "models" / "matr" / "cpdt_rul_trajectory_alternatives").iterdir() if p.is_dir()):
        seed_dirs = sorted(p for p in model_dir.iterdir() if p.is_dir())
        for seed_dir in seed_dirs:
            seed = int(seed_dir.name.split("_")[-1])
            out = output_root / model_dir.name / seed_dir.name
            manifest = json.loads((out / "split_manifest.json").read_text(encoding="utf-8"))
            oof_rul = np.full(len(frame), np.nan); oof_sigma = np.full(len(frame), np.nan)
            oof_capacity = np.full_like(future_q, np.nan, dtype=np.float32)
            for fold_info in manifest:
                fold = int(fold_info["fold"])
                test_ids = set(fold_info["test_cells"])
                idx = np.flatnonzero(frame.cell_id.astype(str).isin(test_ids).to_numpy())
                checkpoint = torch.load(seed_dir / f"fold_{fold}.pt", map_location="cpu", weights_only=False)
                config = TrajectoryAlternativeConfig(**checkpoint["config"])
                model = MonotoneTrajectoryAlternative(config).to(device)
                model.load_state_dict(checkpoint["state_dict"]); model.eval()
                columns = checkpoint["feature_columns"]
                values = frame.iloc[idx][columns]
                x = checkpoint["scaler"].transform(checkpoint["imputer"].transform(values)).astype(np.float32)
                x_t = torch.tensor(x, device=device)
                q0_t = torch.tensor(frame.iloc[idx].q0_ah.to_numpy(np.float32), device=device)
                d_t = torch.tensor(deltas[idx], device=device)
                with torch.no_grad():
                    pred, sigma = model.predicted_rul(x_t, q0_t)
                    pred_q = model.capacity_trajectory(x_t, q0_t, d_t)
                oof_rul[idx] = pred.cpu().numpy(); oof_sigma[idx] = sigma.cpu().numpy()
                oof_capacity[idx] = pred_q.cpu().numpy()
            records, metric_rows = [], []
            for row_i, row in enumerate(frame.itertuples(index=False)):
                valid = masks[row_i].astype(bool) & np.isfinite(future_q[row_i])
                for point in np.flatnonzero(valid):
                    records.append({"cell_id": str(row.cell_id), "landmark": int(row.landmark),
                        "event": int(row.event), "fold": int(next(f["fold"] for f in manifest if str(row.cell_id) in set(f["test_cells"]))),
                        "future_step": int(point), "delta_cycles": float(deltas[row_i, point]),
                        "observed_capacity_ah": float(future_q[row_i, point]),
                        "predicted_capacity_ah": float(oof_capacity[row_i, point])})
            trajectory = pd.DataFrame(records)
            trajectory["absolute_error_ah"] = (trajectory.predicted_capacity_ah - trajectory.observed_capacity_ah).abs()
            trajectory["squared_error_ah"] = (trajectory.predicted_capacity_ah - trajectory.observed_capacity_ah) ** 2
            bins = [(0,100),(100,300),(300,600),(600,1000),(1000,2000),(2000,5000)]
            for landmark, group in trajectory.groupby("landmark"):
                for low, high in bins:
                    subset = group[group.delta_cycles.ge(low) & group.delta_cycles.lt(high)]
                    if subset.empty: continue
                    metric_rows.append({"model": model_dir.name, "seed": seed, "landmark": int(landmark),
                        "horizon_min_cycles": low, "horizon_max_cycles_exclusive": high,
                        "n_observations": len(subset),
                        "capacity_mae_ah": float(subset.absolute_error_ah.mean()),
                        "capacity_rmse_ah": float(np.sqrt(subset.squared_error_ah.mean())),
                        "event_observations": int(subset.event.sum()),
                        "censored_observations": int(subset.event.eq(0).sum())})
            for landmark, ids in frame.groupby("landmark").groups.items():
                idx = np.asarray(list(ids), dtype=int)
                pred = oof_capacity[idx]
                valid = masks[idx].astype(bool)
                increases = ((np.diff(pred, axis=1) > 1e-6) & valid[:,1:] & valid[:,:-1]).sum()
                metric_rows.append({"model":model_dir.name,"seed":seed,"landmark":int(landmark),
                    "horizon_min_cycles":-1,"horizon_max_cycles_exclusive":-1,
                    "n_observations":int(valid.sum()),"capacity_mae_ah":np.nan,"capacity_rmse_ah":np.nan,
                    "event_observations":np.nan,"censored_observations":np.nan,
                    "monotonicity_increases":int(increases)})
            trajectory.to_csv(out / "trajectory_oof_predictions.csv", index=False)
            pd.DataFrame(metric_rows).to_csv(out / "trajectory_forecast_metrics.csv", index=False)
            print(f"evaluated trajectory forecasts: {model_dir.name}/{seed_dir.name}; rows={len(trajectory)}")


if __name__ == "__main__":
    run()
