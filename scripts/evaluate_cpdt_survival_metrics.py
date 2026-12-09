"""Evaluate saved OOF AFT distributions with training-fold IPCW metrics."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from survival_metrics import (CensoringKaplanMeier, integrated_brier_score,
    ipcw_brier_score, ipcw_cumulative_dynamic_auc, ipcw_observed_survival, uno_c_index)
from train_cpdt_rul import build_samples

HORIZONS = np.asarray([25., 50., 100., 150., 200., 300., 400.])


def _survival_curve(mean: np.ndarray, scale: np.ndarray, horizons: np.ndarray) -> np.ndarray:
    return np.clip(1.0 - ndtr((horizons[None, :] - mean[:, None]) / np.maximum(scale[:, None], 1e-6)), 0., 1.)


def run() -> None:
    processed = ROOT / "dataset" / "processed"
    cycles = pd.read_csv(processed / "matr_cycle_features_published_124.csv")
    targets = pd.read_csv(processed / "matr_targets_published_124.csv")
    survival = pd.read_csv(processed / "ssl_deepsurv" / "matr_survival_targets.csv")
    cycles = cycles[(cycles.record_valid.eq(1)) & (cycles.cycle_index.gt(1))].copy()
    frame, _, _, _ = build_samples(cycles, targets, survival)
    root = ROOT / "results" / "metrics" / "cpdt_rul" / "trajectory_alternatives"
    fold_rows, point_rows = [], []
    for model_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for pred_path in sorted(model_dir.glob("seed_*/oof_predictions.csv")):
            seed_dir = pred_path.parent
            preds = pd.read_csv(pred_path)
            manifest = json.loads((seed_dir / "split_manifest.json").read_text(encoding="utf-8"))
            fold_for_cell = {str(cell): int(info["fold"]) for info in manifest for cell in info["test_cells"]}
            preds["fold"] = preds.cell_id.astype(str).map(fold_for_cell)
            if preds.fold.isna().any():
                raise ValueError(f"{model_dir.name}/{seed_dir.name}: OOF manifest misses prediction cells")
            for fold_info in manifest:
                fold = int(fold_info["fold"])
                train_ids = set(fold_info["train_cells"]); test_ids = set(fold_info["test_cells"])
                for landmark in sorted(preds.landmark.unique()):
                    test = preds[(preds.fold.eq(fold)) & preds.landmark.eq(landmark)].copy()
                    train = frame[frame.cell_id.astype(str).isin(train_ids) & frame.landmark.eq(landmark)]
                    if test.empty or train.empty:
                        continue
                    km = CensoringKaplanMeier.fit(train.remaining_observed.to_numpy(float), train.event.to_numpy(int))
                    t = test.remaining_observed.to_numpy(float); e = test.event.to_numpy(int)
                    mean = test.predicted_rul.to_numpy(float); sigma = test.predicted_life_sigma.to_numpy(float)
                    survival_matrix = _survival_curve(mean, sigma, HORIZONS)
                    risk = -mean
                    uno, uno_weight, uno_pairs = uno_c_index(t, e, risk, km)
                    auc_values, brier_values = [], []
                    for col, horizon in enumerate(HORIZONS):
                        brier, brier_n = ipcw_brier_score(t, e, survival_matrix[:, col], horizon, km)
                        auc, auc_pairs = ipcw_cumulative_dynamic_auc(t, e, 1-survival_matrix[:, col], horizon, km)
                        observed_s, calibration_n = ipcw_observed_survival(t, e, horizon, km)
                        supported = np.isfinite(brier)
                        if supported:
                            brier_values.append((float(horizon), brier, brier_n))
                        if np.isfinite(auc): auc_values.append(auc)
                        fold_rows.append({"model":model_dir.name,"seed":int(seed_dir.name.split("_")[-1]),
                            "fold":fold,"landmark":int(landmark),"horizon_cycles":float(horizon),
                            "test_cells":len(test),"test_events":int(e.sum()),"test_censored":int((e==0).sum()),
                            "train_cells_for_censor_km":len(train),
                            "train_events_for_censor_km":int(train.event.sum()),
                            "train_censored_for_censor_km":int((train.event==0).sum()),
                            "train_G_horizon":float(km.survival(horizon)),
                            "uno_c_index":uno,
                            "uno_comparable_pairs":uno_pairs,"uno_total_pair_weight":uno_weight,
                            "time_dependent_auc":auc,"time_dependent_auc_pairs":auc_pairs,
                            "ipcw_brier_score":brier,"brier_known_status_count":brier_n,
                            "predicted_mean_survival":float(survival_matrix[:,col].mean()),
                            "ipcw_observed_survival":observed_s,
                            "survival_calibration_gap":float(survival_matrix[:,col].mean()-observed_s)
                                if np.isfinite(observed_s) else np.nan,
                            "calibration_known_status_count":calibration_n})
                    ibs, details = integrated_brier_score(t,e,survival_matrix,HORIZONS,km)
                    point_rows.append({"model":model_dir.name,"seed":int(seed_dir.name.split("_")[-1]),
                        "fold":fold,"landmark":int(landmark),"test_cells":len(test),
                        "test_events":int(e.sum()),"test_censored":int((e==0).sum()),
                        "harrell_c_index":__import__("train_cpdt_rul").concordance_index(t,e,mean)[0],
                        "uno_c_index":uno,"uno_comparable_pairs":uno_pairs,
                        "integrated_brier_score":ibs,"ibs_status":details["status"],
                        "ibs_horizon_min":details.get("horizon_min"),"ibs_horizon_max":details.get("horizon_max"),
                        "supported_brier_horizons":len(details.get("supported_horizons",[])),
                        "mean_supported_brier":float(np.mean([v[1] for v in brier_values])) if brier_values else np.nan,
                        "mean_supported_td_auc":float(np.mean(auc_values)) if auc_values else np.nan})
            print(f"survival metrics evaluated: {model_dir.name}/{seed_dir.name}")
    details = pd.DataFrame(fold_rows); points = pd.DataFrame(point_rows)
    details.to_csv(root / "survival_metrics_by_fold_horizon.csv", index=False)
    points.to_csv(root / "survival_metrics_by_fold.csv", index=False)
    summary = points.groupby(["model","landmark"], as_index=False).agg(
        fold_seed_runs=("fold","size"),folds=("fold","nunique"),seeds=("seed","nunique"),
        test_cells_mean=("test_cells","mean"),events_mean=("test_events","mean"),
        censored_mean=("test_censored","mean"),harrell_c_mean=("harrell_c_index","mean"),
        uno_c_mean=("uno_c_index","mean"),uno_c_sd=("uno_c_index","std"),
        ibs_mean=("integrated_brier_score","mean"),ibs_sd=("integrated_brier_score","std"),
        supported_horizons_mean=("supported_brier_horizons","mean"),
        mean_brier=("mean_supported_brier","mean"),mean_td_auc=("mean_supported_td_auc","mean"))
    summary.to_csv(root / "survival_metrics_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    run()
