"""Nested cell-wise screening of multi-view CPDT loss weights.

Weight selection uses only an inner grouped validation split within each outer
training fold. Outer test cells are touched only by the final selected model.
The small search is exploratory and is not a universal optimum.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_cpdt_multiview import make_sequences, train_fold  # noqa: E402
from train_cpdt_rul import build_samples, concordance_index  # noqa: E402

WEIGHT_GRID = [
    {"trajectory":1.,"survival":.05,"masked":.025,"next":.025},
    {"trajectory":1.,"survival":.15,"masked":.05,"next":.05},
    {"trajectory":1.,"survival":.30,"masked":.025,"next":.025},
]


def run(seed: int = 42, tuning_epochs: int = 10, final_epochs: int = 30):
    data = ROOT / "dataset" / "processed"
    cycles = pd.read_csv(data / "matr_cycle_features_published_124.csv", low_memory=False)
    cycles = cycles[(cycles.record_valid == 1) & (cycles.cycle_index > 1)].copy()
    targets = pd.read_csv(data / "matr_targets_published_124.csv")
    survival = pd.read_csv(data / "ssl_deepsurv" / "matr_survival_targets.csv")
    frame, deltas, future_q, future_mask = build_samples(cycles, targets, survival)
    arrays = (*make_sequences(frame, cycles), deltas, future_q, future_mask)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    groups = frame.cell_id.to_numpy()
    oof = np.full(len(frame), np.nan); fold_assignment = np.full(len(frame), -1)
    tuning, fold_manifests, logs, predictions = [], [], [], []
    for fold, (outer_train, outer_test) in enumerate(GroupKFold(5).split(frame, groups=groups), 1):
        unique_train_cells = frame.iloc[outer_train].cell_id.to_numpy()
        inner = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed + fold)
        inner_train_rel, inner_val_rel = next(inner.split(outer_train, groups=unique_train_cells))
        inner_train, inner_val = outer_train[inner_train_rel], outer_train[inner_val_rel]
        candidate_scores = []
        for cand_idx, weights in enumerate(WEIGHT_GRID):
            pred, hist, _ = train_fold(frame, arrays, inner_train, inner_val,
                epochs=tuning_epochs, seed=seed + fold * 100 + cand_idx, device=device,
                view_enabled=(True, True, True), loss_weights=weights)
            validation = frame.iloc[inner_val].copy(); validation["pred"] = pred
            per_landmark = []
            for _, g in validation[validation.event.eq(1)].groupby("landmark"):
                per_landmark.append(mean_absolute_error(g.remaining_observed, g.pred))
            macro_mae = float(np.mean(per_landmark)) if per_landmark else float("inf")
            candidate_scores.append(macro_mae)
            tuning.append({"outer_fold":fold,"candidate":cand_idx,"weights":json.dumps(weights),
                           "inner_train_cells":frame.iloc[inner_train].cell_id.nunique(),
                           "inner_validation_cells":frame.iloc[inner_val].cell_id.nunique(),
                           "inner_validation_event_cells":validation.loc[validation.event.eq(1),"cell_id"].nunique(),
                           "macro_landmark_event_mae":macro_mae,"tuning_epochs":tuning_epochs})
        selected_idx = int(np.argmin(candidate_scores)); selected = WEIGHT_GRID[selected_idx]
        model_path = ROOT / "models" / "matr" / "cpdt_rul_multiview" / "experiments" / "nested_weight_tuning" / f"seed_{seed}" / f"fold_{fold}.pt"
        pred, history, runtime = train_fold(frame, arrays, outer_train, outer_test,
            epochs=final_epochs, seed=seed+fold, device=device, save_path=model_path,
            view_enabled=(True,True,True), loss_weights=selected)
        oof[outer_test] = pred; fold_assignment[outer_test] = fold
        logs.extend([{"fold":fold,"selected_weights":json.dumps(selected),**row} for row in history])
        fold_manifests.append({"fold":fold,"train_cells":sorted(frame.iloc[outer_train].cell_id.unique()),
            "test_cells":sorted(frame.iloc[outer_test].cell_id.unique()),
            "inner_train_cells":sorted(frame.iloc[inner_train].cell_id.unique()),
            "inner_validation_cells":sorted(frame.iloc[inner_val].cell_id.unique()),
            "selected_candidate":selected_idx,"selected_weights":selected,
            "candidate_validation_mae":candidate_scores,"final_fit_seconds":runtime["duration_seconds"]})
        test_frame=frame.iloc[outer_test].copy(); test_frame["prediction"]=pred; test_frame["fold"]=fold
        predictions.append(test_frame[["cell_id","batch_id","landmark","event","remaining_observed","prediction","fold"]])
        print(f"fold {fold}: selected weights={selected}, inner macro MAE={candidate_scores[selected_idx]:.2f}",flush=True)
    frame=frame.copy(); frame["prediction"]=oof; frame["fold"]=fold_assignment
    metric_rows=[]
    for landmark, group in frame.groupby("landmark"):
        events=group[group.event.eq(1)]; y=events.remaining_observed.to_numpy(float); p=events.prediction.to_numpy(float)
        cidx,pairs=concordance_index(group.remaining_observed.to_numpy(float),group.event.to_numpy(int),group.prediction.to_numpy(float))
        metric_rows.append({"landmark":int(landmark),"n_event_cells":len(y),"n_censored_cells":int(group.event.eq(0).sum()),
            "mae":mean_absolute_error(y,p),"rmse":mean_squared_error(y,p)**.5,"r2":r2_score(y,p),
            "harrell_c_index_all_cells":cidx,"comparable_pairs":pairs,"seed":seed,
            "tuning_epochs":tuning_epochs,"final_epochs":final_epochs})
    out=ROOT/"results"/"metrics"/"cpdt_rul"/"experiments"/"nested_weight_tuning"/f"seed_{seed}"
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(metric_rows).to_csv(out/"oof_metrics.csv",index=False)
    frame[["cell_id","batch_id","landmark","event","remaining_observed","prediction","fold"]].to_csv(out/"oof_predictions.csv",index=False)
    pd.DataFrame(tuning).to_csv(out/"inner_weight_search.csv",index=False)
    pd.DataFrame(logs).to_csv(out/"training_log.csv",index=False)
    (out/"split_manifest.json").write_text(json.dumps(fold_manifests,indent=2),encoding="utf-8")
    (out/"config.json").write_text(json.dumps({"seed":seed,"tuning_epochs":tuning_epochs,"final_epochs":final_epochs,
        "candidate_weights":WEIGHT_GRID,"selection":"lowest mean landmark event-only MAE on inner GroupShuffleSplit cell groups",
        "outer_split":"5-fold GroupKFold(cell_id)"},indent=2),encoding="utf-8")
    print(pd.DataFrame(metric_rows).to_string(index=False))


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(); p.add_argument("--seed",type=int,default=42); p.add_argument("--tuning-epochs",type=int,default=10); p.add_argument("--final-epochs",type=int,default=30)
    a=p.parse_args();run(a.seed,a.tuning_epochs,a.final_epochs)
