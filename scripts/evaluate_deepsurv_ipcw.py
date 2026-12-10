"""Fold-training-only Uno C-index evaluation for DeepSurv OOF risk scores."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from survival_metrics import CensoringKaplanMeier, uno_c_index
from train_cpdt_rul import concordance_index


def run() -> pd.DataFrame:
    result_dir = ROOT / "results" / "metrics" / "self_supervised_deepsurv"
    predictions = pd.read_csv(result_dir / "oof_survival_predictions.csv")
    targets = pd.read_csv(ROOT / "dataset" / "processed" / "ssl_deepsurv" / "matr_survival_targets.csv")
    if predictions.cell_id.duplicated().any() or not set(predictions.cell_id) == set(targets.cell_id):
        raise ValueError("DeepSurv OOF cells do not exactly match the survival target cohort")
    if not np.allclose(predictions.time, targets.set_index("cell_id").loc[predictions.cell_id, "time"]):
        raise ValueError("DeepSurv OOF time labels differ from canonical target table")
    if not np.array_equal(predictions.event.to_numpy(int), targets.set_index("cell_id").loc[predictions.cell_id, "event"].to_numpy(int)):
        raise ValueError("DeepSurv OOF event labels differ from canonical target table")
    rows = []
    for fold, test in predictions.groupby("fold", sort=True):
        test_ids = set(test.cell_id.astype(str))
        train = targets[~targets.cell_id.astype(str).isin(test_ids)]
        km = CensoringKaplanMeier.fit(train.time.to_numpy(float), train.event.to_numpy(int))
        score, weight, pairs = uno_c_index(test.time.to_numpy(float), test.event.to_numpy(int),
                                           test.risk_score.to_numpy(float), km)
        harrell, harrell_pairs = concordance_index(test.time.to_numpy(float), test.event.to_numpy(int),
                                                    -test.risk_score.to_numpy(float))
        rows.append({"fold":int(fold),"train_cells":len(train),"train_events":int(train.event.sum()),
            "train_censored":int((train.event==0).sum()),"test_cells":len(test),
            "test_events":int(test.event.sum()),"test_censored":int((test.event==0).sum()),
            "harrell_c_index":harrell,"harrell_comparable_pairs":harrell_pairs,
            "uno_ipcw_c_index":score,"uno_comparable_pairs":pairs,"uno_pair_weight":weight,
            "censor_km_training_only":True,"absolute_survival_available":False})
    frame = pd.DataFrame(rows)
    frame.to_csv(result_dir / "uno_c_index_by_fold.csv", index=False)
    summary = pd.DataFrame([{"folds":len(frame),"cells":int(frame.test_cells.sum()),
        "events":int(frame.test_events.sum()),"censored":int(frame.test_censored.sum()),
        "harrell_fold_mean":float(frame.harrell_c_index.mean()),
        "uno_fold_mean":float(frame.uno_ipcw_c_index.mean()),
        "uno_fold_sd":float(frame.uno_ipcw_c_index.std()),
        "uno_comparable_pairs":int(frame.uno_comparable_pairs.sum()),
        "status":"ranking-only; no fold-training baseline hazard predictions saved"}])
    summary.to_csv(result_dir / "uno_c_index_summary.csv", index=False)
    print(frame.round(4).to_string(index=False))
    print(summary.round(4).to_string(index=False))
    return frame


if __name__ == "__main__":
    run()
