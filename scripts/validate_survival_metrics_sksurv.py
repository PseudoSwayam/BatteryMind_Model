"""Cross-check saved fold-level survival metrics with scikit-survival.

The comparison uses the same training-fold censoring distribution. Outputs are
written to a new versioned directory and never replace the original metrics.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sksurv.metrics import brier_score, concordance_index_ipcw, integrated_brier_score
from sksurv.util import Surv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from survival_metrics import CensoringKaplanMeier, ipcw_brier_score, integrated_brier_score as local_ibs, uno_c_index

OUT = ROOT / "results/metrics/ojas_benchmark/v1/sksurv_crosscheck_v2"
HORIZONS = np.asarray([25., 50., 100., 150., 200., 300., 400.])


def _survival_curve(mean: np.ndarray, scale: np.ndarray, horizons: np.ndarray) -> np.ndarray:
    from scipy.special import ndtr
    return np.clip(1. - ndtr((horizons[None, :] - mean[:, None]) / np.maximum(scale[:, None], 1e-6)), 1e-8, 1.)


def run() -> pd.DataFrame:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    pred_root = ROOT / "results/metrics/cpdt_rul/trajectory_alternatives"
    rows: list[dict[str, object]] = []
    for path in sorted(pred_root.glob("*/seed_*/oof_predictions.csv")):
        model = path.parents[1].name
        pred = pd.read_csv(path)
        manifest_path = path.parent / "split_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        fold_map = {str(cell): int(fold["fold"]) for fold in manifest for cell in fold["test_cells"]}
        pred["fold"] = pred.cell_id.astype(str).map(fold_map)
        if pred.fold.isna().any():
            raise ValueError(f"Manifest mapping failed for {path}")
        for fold in manifest:
            fold_id = int(fold["fold"])
            train_ids = set(map(str, fold["train_cells"]))
            test = pred[pred.fold.eq(fold_id)]
            for landmark, part in test.groupby("landmark", sort=True):
                train_pred = pred[pred.cell_id.astype(str).isin(train_ids) & pred.landmark.eq(landmark)]
                if part.empty or train_pred.empty:
                    continue
                y_train = Surv.from_arrays(train_pred.event.to_numpy(bool), train_pred.remaining_observed.to_numpy(float))
                y_test = Surv.from_arrays(part.event.to_numpy(bool), part.remaining_observed.to_numpy(float))
                t = part.remaining_observed.to_numpy(float)
                e = part.event.to_numpy(int)
                risk = -part.predicted_rul.to_numpy(float)
                km = CensoringKaplanMeier.fit(train_pred.remaining_observed.to_numpy(float), train_pred.event.to_numpy(int))
                local_uno, _, local_pairs = uno_c_index(t, e, risk, km)
                # scikit-survival defaults to no truncation; report its result and the
                # local implementation using the same support rule (G(t-) >= .05).
                try:
                    sk_uno = concordance_index_ipcw(y_train, y_test, risk)[0]
                except ValueError as exc:
                    sk_uno, uno_note = np.nan, str(exc)
                else:
                    uno_note = ""
                mean = part.predicted_rul.to_numpy(float)
                sigma = part.predicted_life_sigma.to_numpy(float)
                surv = _survival_curve(mean, sigma, HORIZONS)
                # scikit-survival requires evaluation times to lie strictly inside
                # the held-out follow-up range. Remaining-life horizons are often
                # all above 400 cycles, so derive a small common grid per fold.
                low = float(np.min(t)) + 1e-6
                high = float(np.max(t)) - 1e-6
                if high > low:
                    candidates = np.linspace(low, high, num=min(7, max(2, len(t) // 3)))
                    supported = [float(h) for h in candidates if float(km.survival(h)) >= .05]
                else:
                    supported = []
                local_scores, sk_scores = [], []
                if len(supported) >= 2:
                    supported_a = np.asarray(supported)
                    matrix = _survival_curve(mean, sigma, supported_a)
                    try:
                        _, scores = brier_score(y_train, y_test, matrix, supported_a)
                        sk_scores = list(map(float, scores))
                    except ValueError:
                        sk_scores = []
                    for idx, h in enumerate(supported_a):
                        score, _ = ipcw_brier_score(t, e, matrix[:, idx], float(h), km)
                        local_scores.append(float(score))
                    local_integrated, _ = local_ibs(t, e, matrix, supported_a, km)
                    try:
                        sk_integrated = float(integrated_brier_score(y_train, y_test, matrix, supported_a))
                    except ValueError:
                        sk_integrated = np.nan
                else:
                    local_integrated = sk_integrated = np.nan
                for i, h in enumerate(supported[:min(len(sk_scores), len(local_scores))]):
                    rows.append({"model": model, "seed": int(path.parent.name.split("_")[-1]), "fold": fold_id,
                        "landmark": int(landmark), "horizon": float(h), "metric": "Brier",
                        "local": local_scores[i], "scikit_survival": sk_scores[i],
                        "absolute_difference": abs(local_scores[i] - sk_scores[i]),
                        "support_n": int(len(part)), "note": "training-fold censor KM; same test cells"})
                rows.append({"model": model, "seed": int(path.parent.name.split("_")[-1]), "fold": fold_id,
                    "landmark": int(landmark), "horizon": np.nan, "metric": "Uno C-index",
                    "local": local_uno, "scikit_survival": sk_uno,
                    "absolute_difference": abs(local_uno-sk_uno) if np.isfinite(sk_uno) else np.nan,
                    "support_n": local_pairs, "note": "untruncated IPCW; " + uno_note})
                rows.append({"model": model, "seed": int(path.parent.name.split("_")[-1]), "fold": fold_id,
                    "landmark": int(landmark), "horizon": np.nan, "metric": "Integrated Brier",
                    "local": local_integrated, "scikit_survival": sk_integrated,
                    "absolute_difference": abs(local_integrated-sk_integrated) if np.isfinite(sk_integrated) else np.nan,
                    "support_n": int(len(part)), "note": "common supported horizons, training-fold censor KM"})
    result = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=False)
    result.to_csv(OUT / "metric_comparison.csv", index=False)
    summary = result.groupby("metric", as_index=False).agg(rows=("absolute_difference", "count"),
        mean_absolute_difference=("absolute_difference", "mean"), max_absolute_difference=("absolute_difference", "max"))
    summary.to_csv(OUT / "metric_comparison_summary.csv", index=False)
    (OUT / "validation_manifest.json").write_text(json.dumps({"library": "scikit-survival", "version": __import__("sksurv").__version__,
        "training_fold_censoring": True, "test_cells_disjoint_from_fold_training": True,
        "outputs": "Independent cross-check of saved trajectory-alternative OOF folds; does not replace original reports."}, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    return result


if __name__ == "__main__":
    run()
