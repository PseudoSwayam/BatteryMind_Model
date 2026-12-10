"""Matched-fold ablation of historical change-point / stage features."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from degradation_stage import STAGE_FEATURES, historical_stage_features
from train_cpdt_rul import LANDMARKS, build_samples, feature_columns_for


def run() -> pd.DataFrame:
    processed = ROOT / "dataset" / "processed"
    cycles = pd.read_csv(processed / "matr_cycle_features_published_124.csv", low_memory=False)
    targets = pd.read_csv(processed / "matr_targets_published_124.csv")
    survival = pd.read_csv(processed / "ssl_deepsurv" / "matr_survival_targets.csv")
    cycles = cycles[(cycles.record_valid.eq(1)) & (cycles.cycle_index.gt(1))].copy()
    frame, _, _, _ = build_samples(cycles, targets, survival)
    frame = frame.reset_index(drop=True)
    features = feature_columns_for(frame)
    history_by_cell = {str(k): v for k, v in cycles.groupby("cell_id", sort=False)}
    stage = [historical_stage_features(history_by_cell[str(r.cell_id)], int(r.landmark))
             for r in frame[["cell_id", "landmark"]].itertuples(index=False)]
    stage_frame = pd.DataFrame(stage, index=frame.index)
    frame = pd.concat([frame, stage_frame], axis=1)
    manifest = json.loads((ROOT / "results/metrics/cpdt_rul/split_manifest.json").read_text(encoding="utf-8"))
    results = []
    for landmark in LANDMARKS:
        part = frame[frame.landmark.eq(landmark)].reset_index(drop=True)
        event = part[part.event.eq(1)].reset_index(drop=True)
        prediction = {"base": np.full(len(event), np.nan), "base_plus_stage": np.full(len(event), np.nan),
                      "stage_only": np.full(len(event), np.nan)}
        for fold, split in enumerate(manifest):
            train_cells, test_cells = set(split["train_cells"]), set(split["test_cells"])
            tr = np.flatnonzero(event.cell_id.astype(str).isin(train_cells).to_numpy())
            te = np.flatnonzero(event.cell_id.astype(str).isin(test_cells).to_numpy())
            if not len(tr) or not len(te):
                continue
            matrices = {
                "base": (event.iloc[tr][features], event.iloc[te][features]),
                "base_plus_stage": (event.iloc[tr][features + STAGE_FEATURES], event.iloc[te][features + STAGE_FEATURES]),
                "stage_only": (event.iloc[tr][STAGE_FEATURES], event.iloc[te][STAGE_FEATURES]),
            }
            for name, (train_x, test_x) in matrices.items():
                imputer = SimpleImputer(strategy="median", keep_empty_features=True)
                xtr, xte = imputer.fit_transform(train_x), imputer.transform(test_x)
                model = ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2,
                    max_features=.8, random_state=42 + fold, n_jobs=-1)
                model.fit(xtr, event.iloc[tr].remaining_observed.to_numpy(float))
                prediction[name][te] = model.predict(xte)
        actual = event.remaining_observed.to_numpy(float)
        for name, pred in prediction.items():
            results.append({"model": name, "landmark": int(landmark), "mae": mean_absolute_error(actual, pred),
                "rmse": mean_squared_error(actual, pred) ** .5, "r2": r2_score(actual, pred),
                "n_event_cells": len(actual), "split": "same 5-fold GroupKFold cell manifests",
                "features": "existing tabular" if name == "base" else "existing tabular + landmark-only stage" if name == "base_plus_stage" else "landmark-only stage"})
    result = pd.DataFrame(results)
    out = ROOT / "results/metrics/cpdt_rul/stage_features"
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / "stage_feature_ablation.csv", index=False)
    print(result.to_string(index=False))
    return result


if __name__ == "__main__":
    run()
