"""Recalculate real-data survival metrics for the MATR CNN-LSTM + DeepSurv.

Uses the saved cell-wise out-of-fold predictions and checks them against the
MATR target table generated from the raw v7.3 batch files. R-squared is not
reported because DeepSurv emits relative log-hazard scores, not cycle-life
predictions, and most cells are right-censored.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics" / "self_supervised_deepsurv"
TARGET_PATH = (
    ROOT / "dataset" / "processed" / "ssl_deepsurv" / "matr_survival_targets.csv"
)
OUT_METRICS = ROOT / "results" / "metrics" / "matr_hybrid_real_data_evaluation.csv"
OUT_REPORT = ROOT / "results" / "reports" / "matr_hybrid_real_data_evaluation.md"


def harrell_c_index(
    time: np.ndarray, event: np.ndarray, risk: np.ndarray
) -> tuple[float, int]:
    """Harrell's C-index with higher risk meaning shorter survival."""
    comparable = 0
    concordant = 0.0
    for i in range(len(time)):
        for j in range(i + 1, len(time)):
            if event[i] == 1 and time[i] < time[j]:
                early, late = i, j
            elif event[j] == 1 and time[j] < time[i]:
                early, late = j, i
            else:
                continue
            comparable += 1
            if risk[early] > risk[late]:
                concordant += 1.0
            elif risk[early] == risk[late]:
                concordant += 0.5
    return (concordant / comparable if comparable else float("nan"), comparable)


def main() -> None:
    predictions = pd.read_csv(METRICS / "oof_survival_predictions.csv")
    targets = pd.read_csv(TARGET_PATH)
    required = {"cell_id", "time", "event", "risk_score", "fold"}
    if not required.issubset(predictions.columns):
        raise ValueError(
            "OOF prediction file is missing columns: "
            f"{required - set(predictions.columns)}"
        )
    if predictions.cell_id.duplicated().any() or targets.cell_id.duplicated().any():
        raise ValueError(
            "Cell IDs must be unique in the OOF predictions and target table."
        )

    joined = predictions.merge(
        targets[["cell_id", "time", "event"]],
        on="cell_id",
        how="outer",
        suffixes=("_pred", "_source"),
        indicator=True,
        validate="one_to_one",
    )
    if not joined._merge.eq("both").all():
        raise ValueError(
            "OOF predictions and real MATR targets have different cell IDs."
        )
    if not np.allclose(joined.time_pred, joined.time_source) or not np.array_equal(
        joined.event_pred.to_numpy(dtype=int), joined.event_source.to_numpy(dtype=int)
    ):
        raise ValueError(
            "Saved OOF targets do not match the extracted MATR target table."
        )
    if not np.isfinite(joined.risk_score).all():
        raise ValueError("OOF risk scores contain non-finite values.")

    time = joined.time_source.to_numpy(dtype=float)
    event = joined.event_source.to_numpy(dtype=int)
    risk = joined.risk_score.to_numpy(dtype=float)
    c_index, n_comparable = harrell_c_index(time, event, risk)
    rng = np.random.default_rng(20261124)
    boot = []
    for _ in range(5000):
        idx = rng.integers(0, len(joined), size=len(joined))
        score, _ = harrell_c_index(time[idx], event[idx], risk[idx])
        if np.isfinite(score):
            boot.append(score)
    ci_low, ci_high = np.quantile(boot, [0.025, 0.975])

    rows = []
    for fold, frame in joined.groupby("fold", sort=True):
        score, pairs = harrell_c_index(
            frame.time_source.to_numpy(dtype=float),
            frame.event_source.to_numpy(dtype=int),
            frame.risk_score.to_numpy(dtype=float),
        )
        rows.append(
            {
                "scope": f"fold_{int(fold)}",
                "n_cells": len(frame),
                "n_events": int(frame.event_source.sum()),
                "n_censored": int((frame.event_source == 0).sum()),
                "harrell_c_index": score,
                "comparable_pairs": pairs,
                "r2": np.nan,
                "r2_status": "not applicable: relative risk output; censored outcomes",
            }
        )
    rows.append(
        {
            "scope": "pooled_oof",
            "n_cells": len(joined),
            "n_events": int(event.sum()),
            "n_censored": int((event == 0).sum()),
            "harrell_c_index": c_index,
            "comparable_pairs": n_comparable,
            "r2": np.nan,
            "r2_status": "not applicable: relative risk output; censored outcomes",
        }
    )
    result = pd.DataFrame(rows)
    OUT_METRICS.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT_METRICS, index=False)
    report = f"""# MATR CNN-LSTM + DeepSurv: real-data evaluation

## Evaluation

- Dataset: MATR Severson canonical cohort; targets verified cell-by-cell against
  `{TARGET_PATH.relative_to(ROOT)}`.
- Predictions: saved five-fold cell-wise out-of-fold risk scores from
  `{(METRICS / "oof_survival_predictions.csv").relative_to(ROOT)}`.
- Cells: **{len(joined)}** ({int(event.sum())} observed EOL events,
  {int((event == 0).sum())} right-censored).
- EOL label: first measured discharge capacity below 0.88 Ah; censored cells
  use their maximum observed cycle.
- Primary survival metric: Harrell C-index **{c_index:.4f}** over
  **{n_comparable:,}** comparable cell pairs.
- Cell-bootstrap 95% interval for OOF C-index:
  **[{ci_low:.4f}, {ci_high:.4f}]** (5,000 resamples). This reflects sampling
  uncertainty conditional on saved predictions, not model-refitting variability.
- R²: **not applicable**. DeepSurv outputs relative log-hazard scores, not
  predicted cycles-to-EOL, and 81 outcomes are censored. Applying R² to risk
  scores would be misleading. MAE/RMSE/MAPE for cycle-life predictions are
  likewise unavailable from this model output.

## Interpretation and limits

This is an evaluation on real MATR labels with held-out-cell predictions, not a
training-set fit. C-index measures ranking, not the accuracy of a cycle-life
point estimate or a calibrated survival probability. The 43 observed EOL
events all come from the June 2017 batch; the May and April batches are
censored. Therefore this cell-wise cross-validation does not establish
generalization to a held-out batch or charging domain.

The bootstrap interval resamples cells from pooled OOF predictions and does not
account for model-refitting uncertainty. Per-fold C-index and comparable-pair
counts are in `{OUT_METRICS.relative_to(ROOT)}`.
"""
    OUT_REPORT.write_text(report, encoding="utf-8")
    print(report)
    print(f"Metrics CSV: {OUT_METRICS}")
    print(f"Report: {OUT_REPORT}")


if __name__ == "__main__":
    main()
