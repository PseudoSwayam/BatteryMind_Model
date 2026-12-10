"""Audit the stored CPDT-RUL cohort, folds, and OOF metric reproduction."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset" / "processed"
RESULTS = ROOT / "results" / "metrics" / "cpdt_rul"


def run() -> Path:
    cycle = pd.read_csv(DATA / "matr_cycle_features_published_124.csv", low_memory=False)
    targets = pd.read_csv(DATA / "matr_targets_published_124.csv", low_memory=False)
    oof = pd.read_csv(RESULTS / "cpdt_rul_oof_predictions.csv")
    stored = pd.read_csv(RESULTS / "cpdt_rul_oof_metrics.csv")
    splits = json.loads((RESULTS / "split_manifest.json").read_text(encoding="utf-8"))

    valid = cycle[(cycle.record_valid == 1) & (cycle.cycle_index > 1)]
    cohort = targets.groupby(["cell_id", "batch_id"], as_index=False).agg(
        event=("rul_censored", lambda x: int(not bool(x.iloc[0]))),
        max_cycle=("cycle_index", "max"),
    )
    event_by_batch = cohort.groupby("batch_id").agg(cells=("cell_id", "size"), events=("event", "sum"))

    overlaps = []
    for split in splits:
        overlap = sorted(set(split["train_cells"]) & set(split["test_cells"]))
        if overlap:
            overlaps.append({"fold": split["fold"], "cells": overlap})
    if overlaps:
        raise AssertionError(f"Cell leakage in saved split manifest: {overlaps}")

    computed = []
    for landmark, group in oof.groupby("landmark", sort=True):
        event_rows = group[(group.event == 1) & group.predicted_rul.notna()]
        y = event_rows.remaining_observed.to_numpy(float)
        p = event_rows.predicted_rul.to_numpy(float)
        if len(y) < 2:
            continue
        computed.append({"landmark": int(landmark), "n_events": len(y),
                         "mae": float(mean_absolute_error(y, p)),
                         "rmse": float(mean_squared_error(y, p) ** .5),
                         "r2": float(r2_score(y, p)),
                         "censored": int((group.event == 0).sum())})

    lines = ["# CPDT-RUL baseline and cohort audit", "",
             "## Data cohort", "",
             f"- Published-124 targets: {cohort.cell_id.nunique()} cells; {int(cohort.event.sum())} observed EOL; {int((cohort.event == 0).sum())} right-censored.",
             f"- Valid cycle rows after excluding invalid and cycle-1 placeholder records: {len(valid):,}.",
             "- EOL definition: 0.88 Ah (80% of 1.1 Ah nominal capacity), per the audited MATR cohort.",
             "- Raw 140-row extraction is not included in this audit.", "",
             "### Batch/event composition", "",
             "| Batch | Cells | Observed EOL | Censored |", "|---|---:|---:|---:|"]
    for batch, row in event_by_batch.iterrows():
        lines.append(f"| {batch} | {int(row.cells)} | {int(row.events)} | {int(row.cells-row.events)} |")
    lines += ["", "## Baseline reproduction", "",
              f"- Saved OOF prediction rows: {len(oof):,}; saved fold assignments: {len(splits)}.",
              f"- Cell overlap across train/test assignments: {sum(len(x['test_cells']) for x in splits)} test-cell assignments checked; none found.",
              "- Stored CPDT metrics were recomputed from the saved OOF predictions. Values below are rounded for readability.",
              "", "| Landmark | Event cells | Censored | MAE | RMSE | R² | Stored MAE | Stored RMSE | Stored R² |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    stored_idx = stored.set_index("landmark")
    for row in computed:
        s = stored_idx.loc[row["landmark"]]
        lines.append(f"| {row['landmark']} | {row['n_events']} | {row['censored']} | {row['mae']:.4f} | {row['rmse']:.4f} | {row['r2']:.4f} | {float(s.mae):.4f} | {float(s.rmse):.4f} | {float(s.r2):.4f} |")
        if not (np.isclose(row["mae"], float(s.mae), atol=1e-5)
                and np.isclose(row["rmse"], float(s.rmse), atol=1e-5)
                and np.isclose(row["r2"], float(s.r2), atol=1e-5)):
            raise AssertionError(f"Stored OOF metrics do not reproduce at landmark {row['landmark']}")
    lines += ["", "## Interpretation", "",
              "The current CPDT baseline is reproducible from its saved OOF rows, but its point MAE is worse than matched point baselines at 50–200 cycles. The 400-cycle result is modestly better than matched Extra Trees on point MAE, while CatBoost has a higher C-index. No overall superiority is established.",
              "", "MATR observed EOL events occur only in the June 2017 batch; cell-wise cross-validation therefore does not establish out-of-batch event generalisation. See the versioned experiment outputs and limitations report.", ""]
    out = ROOT / "docs" / "CPDT_RUL_AUDIT.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(run())
