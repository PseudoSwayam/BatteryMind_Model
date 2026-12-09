"""Summarize matched single-seed multi-view ablations and fold results."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_cpdt_rul import concordance_index  # noqa: E402


def run():
    root = ROOT / "results" / "metrics" / "cpdt_rul" / "experiments"
    rows, fold_rows = [], []
    for exp_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        seed_dir = exp_dir / "seed_42"
        pred_path = seed_dir / "oof_predictions.csv"
        metric_path = seed_dir / "oof_metrics.csv"
        required = [seed_dir / "fold_runtime.csv", seed_dir / "fold_metrics.csv"]
        if (not pred_path.exists() or not metric_path.exists()
                or any(not path.exists() for path in required)
                or exp_dir.name == "smoke_views_v2"):
            continue
        config = pd.read_json(seed_dir / "config.json", typ="series") if (seed_dir / "config.json").exists() else pd.Series(dtype=object)
        metrics = pd.read_csv(metric_path)
        predictions = pd.read_csv(pred_path)
        runtime = pd.read_csv(seed_dir / "fold_runtime.csv")
        fold_point = pd.read_csv(seed_dir / "fold_metrics.csv")
        for r in metrics.itertuples(index=False):
            name = exp_dir.name
            subset = predictions[predictions.landmark.eq(r.landmark)]
            fold_c = []
            for fold, grp in subset.groupby("fold"):
                cidx, pairs = concordance_index(grp.remaining_observed.to_numpy(float),
                                                 grp.event.to_numpy(int),
                                                 grp.multiview_oof_rul.to_numpy(float))
                fm = fold_point[(fold_point.fold == fold) & (fold_point.landmark == r.landmark)]
                fold_c.append({"fold": int(fold), "c_index": cidx, "comparable_pairs": pairs,
                               "mae": float(fm.mae.iloc[0]) if not fm.empty else np.nan,
                               "n_events": int(fm.n_event_cells.iloc[0]) if not fm.empty else 0,
                               "n_censored": int(fm.n_censored_cells.iloc[0]) if not fm.empty else 0})
            for item in fold_c:
                fold_rows.append({"experiment": name, "seed": 42, "landmark": int(r.landmark), **item})
            f = pd.DataFrame(fold_c)
            rows.append({"experiment": name, "seed": 42, "epochs": int(r.epochs),
                "landmark": int(r.landmark), "n_event_cells": int(r.n_event_cells),
                "n_censored_cells": int(r.n_censored_cells), "mae_oof": float(r.mae),
                "rmse_oof": float(r.rmse), "r2_oof": float(r.r2),
                "c_index_oof": float(r.harrell_c_index_all_cells),
                "fold_mae_mean": float(f.mae.mean()), "fold_mae_sd": float(f.mae.std()),
                "fold_c_index_mean": float(f.c_index.mean()), "fold_c_index_sd": float(f.c_index.std()),
                "training_seconds": float(runtime.duration_seconds.sum()),
                "parameter_count": int(runtime.parameter_count.iloc[0])})
    summary = pd.DataFrame(rows)
    baseline = pd.read_csv(ROOT / "results" / "metrics" / "cpdt_rul" / "same_fold_point_baselines.csv")
    best = baseline.sort_values("mae").groupby("landmark", as_index=False).first()
    summary = summary.merge(best[["landmark", "model", "mae", "rmse", "r2", "harrell_c_index_all_cells"]],
                            on="landmark", how="left")
    summary = summary.rename(columns={"model":"best_matched_tree", "mae":"baseline_mae",
        "rmse":"baseline_rmse", "r2":"baseline_r2", "harrell_c_index_all_cells":"baseline_c_index"})
    summary["mae_delta_vs_baseline"] = summary.mae_oof - summary.baseline_mae
    out = ROOT / "results" / "metrics" / "cpdt_rul" / "experiments"
    summary.to_csv(out / "ablation_summary.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(out / "per_fold_metrics.csv", index=False)
    print(summary.sort_values(["experiment", "landmark"]).to_string(index=False))
    return summary


if __name__ == "__main__": run()
