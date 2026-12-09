"""Same-fold, event-cell point-baseline comparison for CPDT-RUL."""
from __future__ import annotations
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_cpdt_rul import LANDMARKS, build_samples, concordance_index


def run() -> None:
    data = ROOT / "dataset" / "processed"
    cycles = pd.read_csv(data / "matr_cycle_features_published_124.csv")
    targets = pd.read_csv(data / "matr_targets_published_124.csv")
    survival = pd.read_csv(data / "ssl_deepsurv" / "matr_survival_targets.csv")
    cycles = cycles[(cycles.record_valid == 1) & (cycles.cycle_index > 1)]
    frame, _, _, _ = build_samples(cycles, targets, survival)
    excluded = {"cell_id", "batch_id", "landmark", "q0_ah", "remaining_observed", "event",
                "absolute_end_cycle", "eol_cycle"}
    features = [c for c in frame if c not in excluded]
    models = {
        "Ridge": lambda: Ridge(alpha=10.0),
        "RandomForest": lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
            max_features=.8, random_state=42, n_jobs=-1),
        "ExtraTrees": lambda: ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2,
            max_features=.8, random_state=42, n_jobs=-1),
        "CatBoost": lambda: CatBoostRegressor(iterations=250, depth=3, learning_rate=.03,
            loss_function="RMSE", verbose=False, random_seed=42, thread_count=4),
        "XGBoost": lambda: xgb.XGBRegressor(n_estimators=250, max_depth=2, learning_rate=.03,
            min_child_weight=3, reg_lambda=10, tree_method="hist", device="cpu",
            objective="reg:squarederror", n_jobs=4, random_state=42, verbosity=0),
    }
    rows = []
    manifest = json.loads((ROOT / "results" / "metrics" / "cpdt_rul" / "split_manifest.json").read_text(encoding="utf-8"))
    for landmark in LANDMARKS:
        subset = frame[frame.landmark == landmark].reset_index(drop=True)
        eligible = subset[subset.event == 1].reset_index(drop=True)
        predictions = {name: np.full(len(eligible), np.nan) for name in models}
        risk_predictions = {name: np.full(len(subset), np.nan) for name in models}
        for fold in manifest:
            train_cells, test_cells = set(fold["train_cells"]), set(fold["test_cells"])
            train = np.flatnonzero(eligible.cell_id.isin(train_cells).to_numpy())
            test = np.flatnonzero(eligible.cell_id.isin(test_cells).to_numpy())
            test_all = np.flatnonzero(subset.cell_id.isin(test_cells).to_numpy())
            if not len(train) or not len(test):
                continue
            train_x = eligible.iloc[train][features]
            test_x = eligible.iloc[test][features]
            test_all_x = subset.iloc[test_all][features]
            imp = SimpleImputer(strategy="median", keep_empty_features=True)
            train_x = imp.fit_transform(train_x); test_x = imp.transform(test_x); test_all_x = imp.transform(test_all_x)
            low, high = np.quantile(train_x, [.01, .99], axis=0)
            train_x = np.clip(train_x, low, high)
            test_x = np.clip(test_x, low, high); test_all_x = np.clip(test_all_x, low, high)
            scaler = StandardScaler().fit(train_x)
            for name, make in models.items():
                xtr, xte = (scaler.transform(train_x), scaler.transform(test_x)) if name == "Ridge" else (train_x, test_x)
                model = make()
                model.fit(xtr, eligible.iloc[train].remaining_observed.to_numpy())
                predictions[name][test] = model.predict(xte)
                x_all = scaler.transform(test_all_x) if name == "Ridge" else test_all_x
                risk_predictions[name][test_all] = model.predict(x_all)
        actual = eligible.remaining_observed.to_numpy()
        time_all = subset.remaining_observed.to_numpy(float)
        event_all = subset.event.to_numpy(int)
        for name, pred in predictions.items():
            cindex, pairs = concordance_index(time_all, event_all, risk_predictions[name])
            rows.append({"model": name, "dataset": "MATR published124", "landmark": landmark,
                "split": "5-fold GroupKFold(cell_id), event-only point supervision",
                "mae": mean_absolute_error(actual, pred),
                "rmse": mean_squared_error(actual, pred) ** .5,
                "r2": r2_score(actual, pred), "n_event_cells": len(actual),
                "harrell_c_index_all_cells": cindex, "comparable_pairs": pairs,
                "n_censored_cells": int((event_all == 0).sum())})
    path = ROOT / "results" / "metrics" / "cpdt_rul" / "same_fold_point_baselines.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    cpdt = pd.read_csv(path.parent / "cpdt_rul_oof_metrics.csv")
    combined = pd.concat([pd.DataFrame(rows), cpdt], ignore_index=True, sort=False)
    combined.to_csv(path.parent / "cpdt_rul_same_fold_comparison.csv", index=False)
    print(combined[["model", "landmark", "mae", "rmse", "r2", "n_event_cells"]].to_string(index=False))


if __name__ == "__main__":
    run()
