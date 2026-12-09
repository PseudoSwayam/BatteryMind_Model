"""Merge trajectory screening results with matched saved RUL references."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def run() -> pd.DataFrame:
    root = ROOT / "results" / "metrics" / "cpdt_rul"
    alt_root = root / "trajectory_alternatives"
    candidates = []
    for path in sorted(alt_root.glob("*/*/oof_metrics.csv")):
        candidates.append(pd.read_csv(path))
    if not candidates:
        raise FileNotFoundError("No completed alternative trajectory metrics found")
    alternatives = pd.concat(candidates, ignore_index=True)
    trees = pd.read_csv(root / "same_fold_point_baselines.csv")
    best_tree = (trees.sort_values("mae").groupby("landmark", as_index=False).first()
                 [["landmark", "model", "mae", "rmse", "r2", "harrell_c_index_all_cells"]]
                 .rename(columns={"model":"best_tree", "mae":"tree_mae", "rmse":"tree_rmse",
                                  "r2":"tree_r2", "harrell_c_index_all_cells":"tree_c_index"}))
    baseline_cpdt = pd.read_csv(root / "cpdt_rul_oof_metrics.csv")
    baseline_cpdt = baseline_cpdt[["landmark", "mae", "rmse", "r2", "harrell_c_index_all_cells"]]
    baseline_cpdt = baseline_cpdt.rename(columns={"mae":"baseline_cpdt_mae", "rmse":"baseline_cpdt_rmse",
        "r2":"baseline_cpdt_r2", "harrell_c_index_all_cells":"baseline_cpdt_c_index"})
    mv_rows = []
    for seed in (42, 123, 777):
        file = root / "multiview" / f"seed_{seed}" / "oof_metrics.csv"
        if file.exists():
            df = pd.read_csv(file); df["seed"] = seed; mv_rows.append(df)
    multiview = pd.concat(mv_rows, ignore_index=True).groupby("landmark", as_index=False).agg(
        multiview_mae_mean=("mae", "mean"), multiview_mae_sd=("mae", "std"),
        multiview_c_index_mean=("harrell_c_index_all_cells", "mean"),
        multiview_c_index_sd=("harrell_c_index_all_cells", "std"))
    merged = alternatives.merge(best_tree, on="landmark", how="left")
    merged = merged.merge(baseline_cpdt, on="landmark", how="left").merge(multiview, on="landmark", how="left")
    merged["delta_mae_vs_best_tree"] = merged.mae - merged.tree_mae
    merged["delta_mae_vs_baseline_cpdt"] = merged.mae - merged.baseline_cpdt_mae
    merged.to_csv(alt_root / "trajectory_comparison.csv", index=False)
    best = merged.sort_values("mae").groupby("landmark", as_index=False).first()
    best.to_csv(alt_root / "best_alternative_by_landmark.csv", index=False)
    print(merged.sort_values(["family", "observation_likelihood", "landmark"])
          [["family", "observation_likelihood", "landmark", "n_event_cells", "n_censored_cells",
            "mae", "rmse", "r2", "mean_bias", "predicted_actual_slope", "harrell_c_index_all_cells",
            "tree_mae", "baseline_cpdt_mae", "multiview_mae_mean", "delta_mae_vs_best_tree"]]
          .round(4).to_string(index=False))
    return merged


if __name__ == "__main__":
    run()
