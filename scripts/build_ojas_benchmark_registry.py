"""Build a versioned, row-auditable matched-fold point-RUL benchmark.

The benchmark exports fresh OOF predictions for baseline regressors using the
canonical CPDT cell fold manifest. Existing output files are never overwritten.
The runner intentionally separates pooled OOF metrics from fold-level spread.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_cpdt_rul import LANDMARKS, build_samples, concordance_index, feature_columns_for

REGISTRY_VERSION = "ojas_point_rul_v1"
SEED = 42
CONFIGS: dict[str, dict[str, Any]] = {
    "Ridge": {"alpha": 10.0},
    "RandomForest": {"n_estimators": 300, "min_samples_leaf": 2, "max_features": .8, "random_state": SEED, "n_jobs": -1},
    "ExtraTrees": {"n_estimators": 300, "min_samples_leaf": 2, "max_features": .8, "random_state": SEED, "n_jobs": -1},
    "CatBoost": {"iterations": 250, "depth": 3, "learning_rate": .03, "loss_function": "RMSE", "verbose": False, "random_seed": SEED, "thread_count": 4},
    "XGBoost": {"n_estimators": 250, "max_depth": 2, "learning_rate": .03, "min_child_weight": 3, "reg_lambda": 10, "tree_method": "hist", "device": "cpu", "objective": "reg:squarederror", "n_jobs": 4, "random_state": SEED, "verbosity": 0},
}


def _make_model(name: str):
    config = CONFIGS[name]
    if name == "Ridge": return Ridge(**config)
    if name == "RandomForest": return RandomForestRegressor(**config)
    if name == "ExtraTrees": return ExtraTreesRegressor(**config)
    if name == "CatBoost": return CatBoostRegressor(**config)
    if name == "XGBoost": return xgb.XGBRegressor(**config)
    raise KeyError(name)


def _metrics(actual: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    return {"mae": float(mean_absolute_error(actual, prediction)),
            "rmse": float(mean_squared_error(actual, prediction) ** .5),
            "r2": float(r2_score(actual, prediction)) if len(actual) > 1 else float("nan"),
            "mean_bias": float(np.mean(prediction - actual)),
            "median_absolute_error": float(np.median(np.abs(prediction - actual)))}


def _load_data():
    processed = ROOT / "dataset" / "processed"
    cycles = pd.read_csv(processed / "matr_cycle_features_published_124.csv", low_memory=False)
    targets = pd.read_csv(processed / "matr_targets_published_124.csv")
    survival = pd.read_csv(processed / "ssl_deepsurv" / "matr_survival_targets.csv")
    cycles = cycles[(cycles.record_valid.eq(1)) & (cycles.cycle_index.gt(1))].copy()
    return build_samples(cycles, targets, survival)[0]


def _baseline_oof(frame: pd.DataFrame, manifest: list[dict[str, Any]], manifest_id: str):
    features = feature_columns_for(frame)
    prediction_rows: list[dict[str, Any]] = []
    fold_metric_rows: list[dict[str, Any]] = []
    for landmark in LANDMARKS:
        subset = frame[frame.landmark.eq(landmark)].reset_index(drop=True)
        oof = {name: np.full(len(subset), np.nan) for name in CONFIGS}
        fold_for = np.full(len(subset), -1, dtype=int)
        for split in manifest:
            fold = int(split["fold"])
            train_cells, test_cells = set(split["train_cells"]), set(split["test_cells"])
            event = subset[subset.event.eq(1)].reset_index(drop=True)
            train_rows = np.flatnonzero(event.cell_id.astype(str).isin(train_cells).to_numpy())
            test_rows = np.flatnonzero(subset.cell_id.astype(str).isin(test_cells).to_numpy())
            if not len(train_rows) or not len(test_rows):
                continue
            train_x = event.iloc[train_rows][features]
            test_x = subset.iloc[test_rows][features]
            imputer = SimpleImputer(strategy="median", keep_empty_features=True)
            train_x = imputer.fit_transform(train_x)
            test_x = imputer.transform(test_x)
            low, high = np.quantile(train_x, [.01, .99], axis=0)
            train_x = np.clip(train_x, low, high)
            test_x = np.clip(test_x, low, high)
            scaler = StandardScaler().fit(train_x)
            fold_for[test_rows] = fold
            y_train = event.iloc[train_rows].remaining_observed.to_numpy(float)
            for name in CONFIGS:
                model = _make_model(name)
                xtr, xte = ((scaler.transform(train_x), scaler.transform(test_x))
                            if name == "Ridge" else (train_x, test_x))
                model.fit(xtr, y_train)
                oof[name][test_rows] = model.predict(xte)
        if (fold_for < 1).any():
            missing = subset.loc[fold_for < 1, "cell_id"].astype(str).tolist()
            raise RuntimeError(f"OOF fold assignment missing at landmark {landmark}: {missing[:5]}")
        event_mask = subset.event.eq(1).to_numpy()
        for name, values in oof.items():
            if not np.isfinite(values).all():
                raise RuntimeError(f"Incomplete {name} OOF predictions at landmark {landmark}")
            for fold in sorted(set(fold_for)):
                idx = (fold_for == fold) & event_mask
                fold_metric_rows.append({"model": name, "landmark": int(landmark), "fold": int(fold),
                    "test_event_cells": int(idx.sum()), "test_censored_cells": int(((fold_for == fold) & ~event_mask).sum()),
                    **_metrics(subset.loc[idx, "remaining_observed"].to_numpy(float), values[idx])})
            for row, pred, fold in zip(subset.itertuples(index=False), values, fold_for):
                prediction_rows.append({"model": name, "dataset": "MATR published124", "cohort": "canonical published-124",
                    "target": "remaining cycles after landmark; observed events only for point loss",
                    "landmark": int(landmark), "cell_id": str(row.cell_id), "batch_id": str(row.batch_id),
                    "fold": int(fold), "event": int(row.event), "censored": int(not bool(row.event)),
                    "remaining_observed": float(row.remaining_observed), "predicted_rul": float(pred),
                    "absolute_error_event_only": float(abs(pred-row.remaining_observed)) if row.event else np.nan,
                    "seed": SEED, "split_type": "5-fold GroupKFold cell_id",
                    "fold_manifest_id": manifest_id, "feature_schema_version": "train_cpdt_rul.feature_columns_for",
                    "training_config": json.dumps(CONFIGS[name], sort_keys=True),
                    "training_population": "event cells only; no fabricated censored labels"})
    pred_df = pd.DataFrame(prediction_rows)
    fold_df = pd.DataFrame(fold_metric_rows)
    pooled_rows = []
    for (model, landmark), part in pred_df.groupby(["model", "landmark"], sort=True):
        event = part[part.event.eq(1)]
        all_data = part.sort_values("cell_id")
        cindex, comparable = concordance_index(all_data.remaining_observed.to_numpy(float),
                                               all_data.event.to_numpy(int), all_data.predicted_rul.to_numpy(float))
        fm = fold_df[(fold_df.model.eq(model)) & (fold_df.landmark.eq(landmark))]
        point = _metrics(event.remaining_observed.to_numpy(float), event.predicted_rul.to_numpy(float))
        pooled_rows.append({"model": model, "dataset": "MATR published124", "cohort": "canonical published-124",
            "target": "point RUL after landmark (event-only); risk ranking on all cells",
            "landmark": int(landmark), "eligible_cells": int(len(part)), "event_cells": int(len(event)),
            "censored_cells": int(part.event.eq(0).sum()), "split_type": "5-fold GroupKFold cell_id",
            "fold_manifest_id": manifest_id, "seed": SEED, "folds": 5,
            "training_population": "event cells only for point regression",
            "oof_prediction_artifact": "baseline_oof_predictions.csv", "metric_basis": "pooled OOF; cell is the evaluation unit",
            **point, "mean_fold_mae": float(fm.mae.mean()), "sd_fold_mae": float(fm.mae.std(ddof=1)),
            "mean_fold_rmse": float(fm.rmse.mean()), "sd_fold_rmse": float(fm.rmse.std(ddof=1)),
            "harrell_c_index_all_cells": float(cindex), "comparable_pairs": int(comparable),
            "configuration": json.dumps(CONFIGS[model], sort_keys=True)})
    return pred_df, fold_df, pd.DataFrame(pooled_rows)


def build_registry(output_dir: Path | None = None, *, train_baselines: bool = True) -> pd.DataFrame:
    frame = _load_data()
    source_manifest_path = ROOT / "results" / "metrics" / "cpdt_rul" / "split_manifest.json"
    manifest_bytes = source_manifest_path.read_bytes()
    manifest_id = hashlib.sha256(manifest_bytes).hexdigest()[:16]
    manifest = json.loads(manifest_bytes)
    output_dir = output_dir or ROOT / "results" / "metrics" / "ojas_benchmark" / "v1"
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite benchmark registry output: {output_dir}")

    baseline_predictions = baseline_folds = baseline_summary = pd.DataFrame()
    if train_baselines:
        baseline_predictions, baseline_folds, baseline_summary = _baseline_oof(frame, manifest, manifest_id)
        baseline_predictions.to_csv(output_dir / "baseline_oof_predictions.csv", index=False)
        baseline_folds.to_csv(output_dir / "baseline_fold_metrics.csv", index=False)

    entries: list[dict[str, Any]] = []
    if train_baselines:
        entries.extend(baseline_summary.to_dict("records"))
    cpdt_path = ROOT / "results" / "metrics" / "cpdt_rul" / "cpdt_rul_oof_predictions.csv"
    cpdt = pd.read_csv(cpdt_path)
    cpdt["fold"] = cpdt.cell_id.astype(str).map({str(c): int(f["fold"]) for f in manifest for c in f["test_cells"]})
    entries.extend(_summarize_prediction_table(cpdt, "predicted_rul", "CPDT-RUL_joint", manifest_id,
        "results/metrics/cpdt_rul/cpdt_rul_oof_predictions.csv", "trajectory + censor-aware AFT; seed/epochs in OOF metadata"))

    for model_name, pattern in (("multiview_reference", "trajectory_alternatives/multiview_reference/seed_*/oof_predictions.csv"),
                                ("power_law__gaussian", "trajectory_alternatives/power_law__gaussian/seed_*/oof_predictions.csv")):
        for path in sorted((ROOT / "results" / "metrics" / "cpdt_rul").glob(pattern)):
            pred = pd.read_csv(path)
            if "fold" not in pred:
                pred["fold"] = pred.cell_id.astype(str).map({str(c): int(f["fold"]) for f in manifest for c in f["test_cells"]})
            seed = int(path.parent.name.split("_")[-1])
            name = f"MultiView_CPDT_seed_{seed}" if model_name == "multiview_reference" else f"CPDT_{model_name}_seed_{seed}"
            entries.extend(_summarize_prediction_table(pred, "predicted_rul", name, manifest_id,
                str(path.relative_to(ROOT)), "experimental; same cell manifest; see per-seed config metadata", seed=seed))

    registry = pd.DataFrame(entries)
    registry.insert(0, "registry_version", REGISTRY_VERSION)
    registry["model_version"] = registry.model.astype(str) + "_seed_" + registry.seed.astype(str)
    registry.to_csv(output_dir / "model_benchmark_registry.csv", index=False)
    if train_baselines:
        baseline_summary.to_csv(output_dir / "baseline_pooled_summary.csv", index=False)
    if (ROOT / "results/metrics/cpdt_rul/trajectory_alternatives/survival_metrics_by_fold.csv").exists():
        pd.read_csv(ROOT / "results/metrics/cpdt_rul/trajectory_alternatives/survival_metrics_by_fold.csv").to_csv(output_dir / "survival_fold_registry.csv", index=False)
        pd.read_csv(ROOT / "results/metrics/cpdt_rul/trajectory_alternatives/survival_metrics_summary.csv").to_csv(output_dir / "survival_summary_registry.csv", index=False)
    provenance = {"registry_version": REGISTRY_VERSION, "dataset": "MATR published124",
        "cells": int(frame.cell_id.nunique()), "events": 43, "right_censored": 81,
        "eol_threshold_ah": .88, "manifest_id": manifest_id,
        "manifest_path": "results/metrics/cpdt_rul/split_manifest.json", "seed": SEED,
        "metric_basis": "pooled out-of-fold point metrics, event-only point evaluation; survival metrics in separate tables",
        "point_regression_training_policy": "exact event labels only; censored cells receive no point target",
        "versions": {"numpy": np.__version__, "pandas": pd.__version__},
        "baseline_rerun": bool(train_baselines)}
    (output_dir / "registry_manifest.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(registry[["model", "landmark", "event_cells", "mae", "rmse", "r2", "mean_fold_mae", "sd_fold_mae"]].to_string(index=False))
    return registry


def _summarize_prediction_table(pred: pd.DataFrame, pred_col: str, model: str, manifest_id: str,
                                source: str, config: str, seed: int = 42) -> list[dict[str, Any]]:
    required = {"cell_id", "landmark", "event", "remaining_observed", pred_col}
    if required - set(pred.columns):
        raise ValueError(f"{source} missing columns {sorted(required-set(pred.columns))}")
    rows = []
    for landmark, part in pred.groupby("landmark", sort=True):
        event = part[part.event.eq(1)]
        vals = _metrics(event.remaining_observed.to_numpy(float), event[pred_col].to_numpy(float))
        all_rows = part.sort_values("cell_id")
        ci, comparable = concordance_index(all_rows.remaining_observed.to_numpy(float), all_rows.event.to_numpy(int),
                                           all_rows[pred_col].to_numpy(float))
        fold_errors = []
        if "fold" in event:
            for _, fold_data in event.groupby("fold"):
                if len(fold_data): fold_errors.append(_metrics(fold_data.remaining_observed.to_numpy(float), fold_data[pred_col].to_numpy(float))["mae"])
        rows.append({"model": model, "dataset": "MATR published124", "cohort": "canonical published-124",
            "target": "remaining cycles after landmark; point errors on observed EOL cells only",
            "landmark": int(landmark), "eligible_cells": int(part.cell_id.nunique()),
            "event_cells": int(len(event)), "censored_cells": int(part.event.eq(0).sum()),
            "split_type": "5-fold GroupKFold cell_id", "fold_manifest_id": manifest_id,
            "seed": seed, "folds": int(part.fold.nunique()) if "fold" in part else 5,
            "training_population": "saved training configuration; censored cells not assigned exact point labels",
            "oof_prediction_artifact": source, "metric_basis": "pooled OOF over cells; fold spread reported separately",
            **vals, "mean_fold_mae": float(np.mean(fold_errors)) if fold_errors else np.nan,
            "sd_fold_mae": float(np.std(fold_errors, ddof=1)) if len(fold_errors)>1 else np.nan,
            "harrell_c_index_all_cells": float(ci), "comparable_pairs": int(comparable),
            "configuration": config})
    return rows


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--skip-baseline-rerun", action="store_true")
    args = parser.parse_args()
    build_registry(args.output_dir, train_baselines=not args.skip_baseline_rerun)
