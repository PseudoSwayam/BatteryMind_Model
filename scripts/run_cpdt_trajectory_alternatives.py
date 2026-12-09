"""Matched cell-wise screen for CPDT trajectory and observation models.

Outputs are versioned under `results/metrics/cpdt_rul/trajectory_alternatives/`
and `models/matr/cpdt_rul_trajectory_alternatives/`; baseline artifacts are not
modified. Candidate selection is not performed on outer-fold test metrics.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from cpdt_rul import gaussian_aft_nll
from cpdt_trajectory_alternatives import (MonotoneTrajectoryAlternative,
    TrajectoryAlternativeConfig, trajectory_objective)
from train_cpdt_rul import (LANDMARKS, build_samples, concordance_index,
    feature_columns_for)


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def run_one(frame: pd.DataFrame, deltas: np.ndarray, future_q: np.ndarray,
            masks: np.ndarray, family: str, likelihood: str, epochs: int,
            seed: int, device: torch.device) -> None:
    name = f"{family}__{likelihood}"
    output = ROOT / "results" / "metrics" / "cpdt_rul" / "trajectory_alternatives" / name / f"seed_{seed}"
    model_output = ROOT / "models" / "matr" / "cpdt_rul_trajectory_alternatives" / name / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=True); model_output.mkdir(parents=True, exist_ok=True)
    features = feature_columns_for(frame)
    oof_rul = np.full(len(frame), np.nan); oof_sigma = np.full(len(frame), np.nan)
    folds, fold_metrics, logs = [], [], []
    splitter = GroupKFold(n_splits=5)
    groups = frame.cell_id.to_numpy()
    for fold, (train_idx, test_idx) in enumerate(splitter.split(frame, groups=groups), 1):
        set_seed(seed + fold)
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        scaler = StandardScaler()
        x_train = scaler.fit_transform(imputer.fit_transform(frame.iloc[train_idx][features])).astype(np.float32)
        x_test = scaler.transform(imputer.transform(frame.iloc[test_idx][features])).astype(np.float32)
        config = TrajectoryAlternativeConfig(input_dim=x_train.shape[1], family=family,
                                               observation_likelihood=likelihood)
        model = MonotoneTrajectoryAlternative(config).to(device)
        parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-3)
        train = frame.iloc[train_idx]
        tensors = [torch.from_numpy(x_train),
                   torch.tensor(train.q0_ah.to_numpy(np.float32)),
                   torch.tensor(deltas[train_idx], dtype=torch.float32),
                   torch.tensor(future_q[train_idx], dtype=torch.float32),
                   torch.tensor(masks[train_idx], dtype=torch.float32),
                   torch.tensor(train.remaining_observed.to_numpy(np.float32)),
                   torch.tensor(train.event.to_numpy(np.float32))]
        loader = DataLoader(TensorDataset(*tensors), batch_size=min(64, len(train_idx)),
                            shuffle=True, num_workers=0, pin_memory=device.type == "cuda")
        start = time.perf_counter()
        for epoch in range(epochs):
            model.train(); epoch_values = []
            for batch in loader:
                batch = [item.to(device, non_blocking=True) for item in batch]
                optimizer.zero_grad(set_to_none=True)
                loss, parts = trajectory_objective(model, *batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss in {name}, fold {fold}, epoch {epoch+1}")
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
                epoch_values.append(parts)
            logs.append({"family": family, "likelihood": likelihood, "seed": seed,
                         "fold": fold, "epoch": epoch + 1,
                         **{key: float(np.mean([x[key] for x in epoch_values])) for key in epoch_values[0]}})
        runtime = time.perf_counter() - start
        model.eval()
        with torch.no_grad():
            test_x = torch.tensor(x_test, dtype=torch.float32, device=device)
            q0 = torch.tensor(frame.iloc[test_idx].q0_ah.to_numpy(np.float32), device=device)
            pred, sigma = model.predicted_rul(test_x, q0)
            oof_rul[test_idx] = pred.cpu().numpy(); oof_sigma[test_idx] = sigma.cpu().numpy()
        fold_cells = set(frame.iloc[test_idx].cell_id.astype(str))
        train_cells = set(frame.iloc[train_idx].cell_id.astype(str))
        if fold_cells & train_cells:
            raise AssertionError("cell leakage in GroupKFold")
        folds.append({"fold": fold, "train_cells": sorted(train_cells), "test_cells": sorted(fold_cells)})
        for landmark in LANDMARKS:
            subset = frame.iloc[test_idx]
            subset = subset[subset.landmark.eq(landmark)]
            ev = subset[subset.event.eq(1)]
            if ev.empty: continue
            prediction = oof_rul[ev.index]
            actual = ev.remaining_observed.to_numpy(float)
            cidx, pairs = concordance_index(subset.remaining_observed.to_numpy(float),
                subset.event.to_numpy(int), oof_rul[subset.index])
            fold_metrics.append({"model": name, "family": family, "observation_likelihood": likelihood,
                "seed": seed, "fold": fold, "landmark": landmark,
                "n_event_cells": int(len(ev)), "n_censored_cells": int((subset.event.eq(0)).sum()),
                "mae": float(mean_absolute_error(actual, prediction)),
                "rmse": float(mean_squared_error(actual, prediction) ** .5),
                "r2": float(r2_score(actual, prediction)) if len(actual)>1 else np.nan,
                "mean_bias": float(np.mean(prediction-actual)), "c_index": float(cidx),
                "comparable_pairs": int(pairs), "parameter_count": parameter_count,
                "training_seconds": runtime})
        torch.save({"state_dict": model.cpu().state_dict(), "config": config.__dict__,
                    "feature_columns": features, "imputer": imputer, "scaler": scaler,
                    "seed": seed, "fold": fold, "epochs": epochs}, model_output / f"fold_{fold}.pt")
        print(f"{name} seed={seed} fold={fold}/5 complete", flush=True)
    reference_path = ROOT / "results" / "metrics" / "cpdt_rul" / "split_manifest.json"
    if reference_path.is_file():
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
        for candidate_fold, reference_fold in zip(folds, reference):
            if candidate_fold["train_cells"] != reference_fold["train_cells"] or candidate_fold["test_cells"] != reference_fold["test_cells"]:
                raise AssertionError(f"{name}: split differs from saved CPDT baseline fold {candidate_fold['fold']}")
    frame_out = frame.copy()
    frame_out["predicted_rul"] = oof_rul; frame_out["predicted_life_sigma"] = oof_sigma
    frame_out.to_csv(output / "oof_predictions.csv", index=False)
    metrics_df = pd.DataFrame(fold_metrics)
    metrics_df.to_csv(output / "fold_metrics.csv", index=False)
    summary = []
    for landmark, subset in frame_out.groupby("landmark"):
        ev = subset[(subset.event.eq(1)) & np.isfinite(subset.predicted_rul)]
        cidx, pairs = concordance_index(subset.remaining_observed.to_numpy(float), subset.event.to_numpy(int),
                                        subset.predicted_rul.to_numpy(float))
        summary.append({"model": name, "family": family, "observation_likelihood": likelihood,
            "seed": seed, "epochs": epochs, "landmark": int(landmark),
            "n_event_cells": int(len(ev)), "n_censored_cells": int((subset.event.eq(0)).sum()),
            "mae": float(mean_absolute_error(ev.remaining_observed, ev.predicted_rul)),
            "rmse": float(mean_squared_error(ev.remaining_observed, ev.predicted_rul)**.5),
            "r2": float(r2_score(ev.remaining_observed, ev.predicted_rul)) if len(ev)>1 else np.nan,
            "mean_bias": float((ev.predicted_rul-ev.remaining_observed).mean()),
            "predicted_actual_slope": float(np.polyfit(ev.remaining_observed, ev.predicted_rul, 1)[0]) if len(ev)>1 else np.nan,
            "harrell_c_index_all_cells": float(cidx), "comparable_pairs": int(pairs)})
    pd.DataFrame(summary).to_csv(output / "oof_metrics.csv", index=False)
    pd.DataFrame(logs).to_csv(output / "training_log.csv", index=False)
    (output / "split_manifest.json").write_text(json.dumps(folds, indent=2), encoding="utf-8")
    (output / "metadata.json").write_text(json.dumps({"dataset":"MATR canonical published124",
        "cells":int(frame.cell_id.nunique()),"events":int(frame[frame.event.eq(1)].cell_id.nunique()),
        "censored":int(frame[frame.event.eq(0)].cell_id.nunique()),"split":"5-fold GroupKFold(cell_id)",
        "seed":seed,"epochs":epochs,"device":str(device),"family":family,
        "observation_likelihood":likelihood,"feature_columns":features,
        "rul_cap_cycles":config.max_rul_cycles,
        "note":"experimental candidate; no hyperparameter selection on outer OOF results"},indent=2),encoding="utf-8")
    print(pd.DataFrame(summary).round(4).to_string(index=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--families", default="sqrt_linear,power_law")
    parser.add_argument("--likelihoods", default="gaussian,student_t,heteroscedastic_gaussian")
    args = parser.parse_args()
    data = ROOT / "dataset" / "processed"
    cycles = pd.read_csv(data / "matr_cycle_features_published_124.csv")
    targets = pd.read_csv(data / "matr_targets_published_124.csv")
    survival = pd.read_csv(data / "ssl_deepsurv" / "matr_survival_targets.csv")
    cycles = cycles[(cycles.record_valid.eq(1)) & (cycles.cycle_index.gt(1))].copy()
    frame, deltas, future_q, masks = build_samples(cycles, targets, survival)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda": print("Training device:", torch.cuda.get_device_name(0), flush=True)
    for family in args.families.split(","):
        for likelihood in args.likelihoods.split(","):
            run_one(frame, deltas, future_q, masks, family, likelihood,
                    args.epochs, args.seed, device)


if __name__ == "__main__":
    main()
