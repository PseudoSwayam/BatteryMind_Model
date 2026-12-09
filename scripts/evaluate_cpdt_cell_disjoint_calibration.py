"""Exploratory, cell-disjoint split-conformal evaluation for MATR CPDT-RUL.

Only completed EOL cells provide exact point-RUL residuals. Censored cells are
kept in model fitting and the split manifests, but are never assigned exact
RUL labels for conformal calibration or point-error coverage.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from conformal_rul import finite_sample_absolute_quantile, interval_score
from train_cpdt_rul import build_samples, fit_fold, metrics


def run(epochs: int = 60, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    processed = ROOT / "dataset" / "processed"
    cycles = pd.read_csv(processed / "matr_cycle_features_published_124.csv", low_memory=False)
    targets = pd.read_csv(processed / "matr_targets_published_124.csv")
    survival = pd.read_csv(processed / "ssl_deepsurv" / "matr_survival_targets.csv")
    cycles = cycles[(cycles.record_valid.eq(1)) & (cycles.cycle_index.gt(1))].copy()
    frame, deltas, future_q, masks = build_samples(cycles, targets, survival)

    cell_table = survival[["cell_id", "event"]].drop_duplicates("cell_id").reset_index(drop=True)
    first_split = StratifiedShuffleSplit(n_splits=1, test_size=.20, random_state=seed)
    train_cal_pos, test_pos = next(first_split.split(cell_table.cell_id, cell_table.event))
    train_cal = cell_table.iloc[train_cal_pos].reset_index(drop=True)
    second_split = StratifiedShuffleSplit(n_splits=1, test_size=.25, random_state=seed + 1)
    train_pos, calibration_pos = next(second_split.split(train_cal.cell_id, train_cal.event))
    train_cells = set(train_cal.iloc[train_pos].cell_id.astype(str))
    calibration_cells = set(train_cal.iloc[calibration_pos].cell_id.astype(str))
    test_cells = set(cell_table.iloc[test_pos].cell_id.astype(str))
    if train_cells & calibration_cells or train_cells & test_cells or calibration_cells & test_cells:
        raise AssertionError("cell identities overlap across train/calibration/test")

    train_idx = np.flatnonzero(frame.cell_id.astype(str).isin(train_cells).to_numpy())
    holdout_idx = np.flatnonzero(frame.cell_id.astype(str).isin(calibration_cells | test_cells).to_numpy())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    output = ROOT / "results" / "metrics" / "cpdt_rul" / "cell_disjoint_calibration"
    artifact = ROOT / "models" / "matr" / "cpdt_rul_uncertainty" / f"cell_disjoint_seed_{seed}.pt"
    predictions, details = fit_fold(frame, deltas, future_q, masks, train_idx, holdout_idx,
                                    epochs=epochs, seed=seed, device=device, artifact_path=artifact)
    heldout = frame.iloc[holdout_idx].copy().reset_index(drop=True)
    heldout["predicted_rul"] = predictions
    heldout["predicted_life_sigma"] = details["predicted_sigma"]
    heldout["partition"] = np.where(heldout.cell_id.astype(str).isin(calibration_cells), "calibration", "test")
    heldout["absolute_error_event_only"] = np.where(
        heldout.event.eq(1), np.abs(heldout.predicted_rul - heldout.remaining_observed), np.nan)

    rows: list[dict[str, object]] = []
    for landmark, part in heldout.groupby("landmark", sort=True):
        cal = part[(part.partition == "calibration") & (part.event == 1)]
        test = part[(part.partition == "test") & (part.event == 1)]
        residuals = (cal.predicted_rul - cal.remaining_observed).to_numpy(float)
        for coverage in (.80, .90):
            q, n_cal, supported = finite_sample_absolute_quantile(residuals, coverage)
            record: dict[str, object] = {
                "landmark": int(landmark), "nominal_coverage": coverage,
                "calibration_event_cells": n_cal, "test_event_cells": int(len(test)),
                "calibration_censored_cells": int(((part.partition == "calibration") & (part.event == 0)).sum()),
                "test_censored_cells": int(((part.partition == "test") & (part.event == 0)).sum()),
                "half_width_cycles": q if supported else np.nan,
                "calibration_supported": bool(supported), "status": "supported" if supported else "insufficient_event_calibration_cells",
                "empirical_coverage": np.nan, "mean_width_cycles": np.nan,
                "median_width_cycles": np.nan, "mean_interval_score": np.nan,
            }
            if supported and len(test):
                actual = test.remaining_observed.to_numpy(float)
                pred = test.predicted_rul.to_numpy(float)
                lower, upper = pred - q, pred + q
                record["empirical_coverage"] = float(np.mean((actual >= lower) & (actual <= upper)))
                record["mean_width_cycles"] = float(np.mean(upper - lower))
                record["median_width_cycles"] = float(np.median(upper - lower))
                record["mean_interval_score"] = float(np.mean(interval_score(actual, lower, upper, 1. - coverage)))
            rows.append(record)

    metrics_rows: list[dict[str, object]] = []
    for landmark, part in heldout[heldout.partition.eq("test")].groupby("landmark", sort=True):
        event = part[part.event.eq(1)]
        values = metrics(event.remaining_observed.to_numpy(float), event.predicted_rul.to_numpy(float)) if len(event) else {}
        metrics_rows.append({"landmark": int(landmark), "test_cells": int(part.cell_id.nunique()),
                             "test_event_cells": int(len(event)), "test_censored_cells": int((part.event == 0).sum()), **values})

    calibration = pd.DataFrame(rows)
    test_metrics = pd.DataFrame(metrics_rows)
    output.mkdir(parents=True, exist_ok=True)
    calibration.to_csv(output / "conformal_metrics.csv", index=False)
    test_metrics.to_csv(output / "heldout_point_metrics.csv", index=False)
    heldout.to_csv(output / "calibration_test_predictions.csv", index=False)
    manifest = {"seed": seed, "epochs": epochs, "device": str(device),
                "train_cells": sorted(train_cells), "calibration_cells": sorted(calibration_cells),
                "test_cells": sorted(test_cells), "train_event_cells": int(cell_table[cell_table.cell_id.astype(str).isin(train_cells)].event.sum()),
                "calibration_event_cells": int(cell_table[cell_table.cell_id.astype(str).isin(calibration_cells)].event.sum()),
                "test_event_cells": int(cell_table[cell_table.cell_id.astype(str).isin(test_cells)].event.sum()),
                "target_policy": "exact event-only RUL residuals; censored cells contribute to training but not point-RUL calibration"}
    (output / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(calibration.to_string(index=False))
    print(f"Saved cell-disjoint calibration outputs to {output}")
    return calibration, test_metrics


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(epochs=args.epochs, seed=args.seed)
