"""Combine seed-level multi-view OOF metrics against matched baselines."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "metrics" / "cpdt_rul"
MULTI = BASE / "multiview"


def run():
    files = sorted(MULTI.glob("seed_*/oof_metrics.csv"))
    if not files:
        raise FileNotFoundError("No seed-level multi-view metrics were found")
    all_runs = pd.concat([pd.read_csv(p).assign(run_seed=int(p.parent.name.split("_")[-1])) for p in files], ignore_index=True)
    summary = all_runs.groupby("landmark").agg(
        seeds=("run_seed", "nunique"), n_event_cells=("n_event_cells", "mean"),
        n_censored_cells=("n_censored_cells", "mean"),
        mae_mean=("mae", "mean"), mae_sd=("mae", "std"),
        rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
        r2_mean=("r2", "mean"), r2_sd=("r2", "std"),
        c_index_mean=("harrell_c_index_all_cells", "mean"), c_index_sd=("harrell_c_index_all_cells", "std"),
    ).reset_index()
    summary.to_csv(MULTI / "seed_summary.csv", index=False)
    baselines = pd.read_csv(BASE / "same_fold_point_baselines.csv")
    best = baselines.sort_values("mae").groupby("landmark", as_index=False).first()
    compare = summary.merge(best[["landmark", "model", "mae", "rmse", "r2", "harrell_c_index_all_cells"]],
                            on="landmark", how="left")
    compare = compare.rename(columns={"model":"best_point_baseline", "mae":"baseline_mae",
                                     "rmse":"baseline_rmse", "r2":"baseline_r2",
                                     "harrell_c_index_all_cells":"baseline_c_index"})
    compare["mean_mae_delta_vs_baseline"] = compare.mae_mean - compare.baseline_mae
    compare.to_csv(MULTI / "baseline_comparison.csv", index=False)
    print(compare.to_string(index=False))
    return compare


if __name__ == "__main__": run()
