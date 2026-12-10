"""Fit and evaluate cell-disjoint MATR feature-space OOD detection.

Synthetic perturbations below are software stress cases, not empirical battery
fault detection. The untouched cell split measures the detector's false-alarm
rate on observed in-cohort data only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from ood_detection import MahalanobisOOD
from train_cpdt_rul import LANDMARKS, build_samples, feature_columns_for


def run(seed: int = 42) -> pd.DataFrame:
    processed = ROOT / "dataset" / "processed"
    cycles = pd.read_csv(processed / "matr_cycle_features_published_124.csv", low_memory=False)
    targets = pd.read_csv(processed / "matr_targets_published_124.csv")
    survival = pd.read_csv(processed / "ssl_deepsurv" / "matr_survival_targets.csv")
    cycles = cycles[(cycles.record_valid.eq(1)) & (cycles.cycle_index.gt(1))].copy()
    frame, _, _, _ = build_samples(cycles, targets, survival)
    cells = survival[["cell_id", "event"]].drop_duplicates("cell_id").reset_index(drop=True)
    first = StratifiedShuffleSplit(n_splits=1, test_size=.15, random_state=seed)
    rest_idx, test_idx = next(first.split(cells.cell_id, cells.event))
    rest = cells.iloc[rest_idx].reset_index(drop=True)
    second = StratifiedShuffleSplit(n_splits=1, test_size=.1765, random_state=seed + 1)
    train_pos, calibration_pos = next(second.split(rest.cell_id, rest.event))
    train_cells = set(rest.iloc[train_pos].cell_id.astype(str))
    cal_cells = set(rest.iloc[calibration_pos].cell_id.astype(str))
    test_cells = set(cells.iloc[test_idx].cell_id.astype(str))
    if train_cells & cal_cells or train_cells & test_cells or cal_cells & test_cells:
        raise AssertionError("cell leakage in OOD splits")

    artifact: dict[str, object] = {"seed": seed, "quantile": .95, "landmarks": {}}
    rows: list[dict[str, object]] = []
    feature_cols = feature_columns_for(frame)
    for landmark in LANDMARKS:
        part = frame[frame.landmark.eq(landmark)].copy()
        train = part[part.cell_id.astype(str).isin(train_cells)]
        cal = part[part.cell_id.astype(str).isin(cal_cells)]
        test = part[part.cell_id.astype(str).isin(test_cells)]
        if min(len(train), len(cal), len(test)) < 3:
            continue
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        scaler = StandardScaler()
        train_x = scaler.fit_transform(imputer.fit_transform(train[feature_cols]))
        cal_x = scaler.transform(imputer.transform(cal[feature_cols]))
        test_x = scaler.transform(imputer.transform(test[feature_cols]))
        detector = MahalanobisOOD.fit(train_x, cal_x, .95)
        scores = detector.score(test_x)
        flags = scores > detector.threshold
        # Controlled, deliberately strong multivariate shift; this probes
        # detector mechanics and is not a physical fault simulation.
        corrupted = test_x + 5.0
        corrupt_scores = detector.score(corrupted)
        corrupt_flags = corrupt_scores > detector.threshold
        rows.append({"landmark": int(landmark), "train_cells": len(train),
                     "calibration_cells": len(cal), "test_cells": len(test),
                     "calibration_event_cells": int(cal.event.sum()),
                     "test_event_cells": int(test.event.sum()),
                     "threshold_q95": detector.threshold,
                     "test_in_cohort_flag_rate": float(flags.mean()),
                     "test_in_cohort_mean_score": float(scores.mean()),
                     "synthetic_shift_detection_rate": float(corrupt_flags.mean()),
                     "synthetic_case": "+5 source-training SD on every transformed feature",
                     "interpretation": "in-cohort false alarms and synthetic feature-shift sensitivity only"})
        artifact["landmarks"][int(landmark)] = {"feature_columns": feature_cols,
            "imputer": imputer, "scaler": scaler, "detector": detector}
    output = ROOT / "results" / "metrics" / "cpdt_rul" / "ood"
    output.mkdir(parents=True, exist_ok=True)
    report = pd.DataFrame(rows)
    report.to_csv(output / "ood_evaluation.csv", index=False)
    manifest = {"seed": seed, "train_cells": sorted(train_cells),
                "calibration_cells": sorted(cal_cells), "test_cells": sorted(test_cells),
                "threshold": "95th finite-sample Mahalanobis distance among disjoint calibration cells",
                "limits": ["124-cell cohort only", "synthetic shift tests are not real fault validation",
                           "all EOL events are from June 2017; cross-batch event generalisation is not tested"]}
    (output / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    model_dir = ROOT / "models" / "matr" / "cpdt_rul_uncertainty"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_dir / "ood_cell_disjoint.joblib")
    print(report.to_string(index=False))
    return report


if __name__ == "__main__":
    run()
