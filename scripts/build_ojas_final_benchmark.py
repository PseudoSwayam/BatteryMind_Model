"""Build a matched-cell comparison from saved OOF artifacts (no model fitting)."""
from __future__ import annotations

import hashlib
import json
import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "results/metrics/ojas_benchmark/v1"
CPDT = ROOT / "results/metrics/cpdt_rul"
OUT = ROOT / "results/metrics/ojas_benchmark/final_v1"
MANIFEST_ID = "d7d12c4a2cb60356"


def manifest_folds() -> dict[str, int]:
    manifest = json.loads((CPDT / "split_manifest.json").read_text(encoding="utf-8"))
    mapping: dict[str, int] = {}
    for entry in manifest:
        for cell in entry["test_cells"]:
            if cell in mapping:
                raise ValueError(f"Cell occurs in multiple test folds: {cell}")
            mapping[cell] = int(entry["fold"])
    if len(mapping) != 124:
        raise ValueError(f"Expected 124 test-cell assignments, got {len(mapping)}")
    return mapping


def normalize(frame: pd.DataFrame, *, model: str, family: str, seed: int | None,
              source: str, folds: dict[str, int], manifest: str = MANIFEST_ID) -> pd.DataFrame:
    required = {"cell_id", "landmark", "event", "remaining_observed", "predicted_rul"}
    if missing := required - set(frame.columns):
        raise ValueError(f"{source} lacks required columns: {sorted(missing)}")
    out = pd.DataFrame({
        "model": model, "model_family": family,
        "cell_id": frame.cell_id.astype(str),
        "batch_id": frame.get("batch_id", frame.cell_id.astype(str).str.split(":").str[0]).astype(str),
        "landmark": pd.to_numeric(frame.landmark, errors="raise").astype(int),
        "event": pd.to_numeric(frame.event, errors="raise").astype(int),
        "actual_rul": pd.to_numeric(frame.remaining_observed, errors="coerce"),
        "predicted_rul": pd.to_numeric(frame.predicted_rul, errors="coerce"),
        "fold": pd.to_numeric(frame["fold"], errors="coerce") if "fold" in frame else frame.cell_id.astype(str).map(folds),
        "seed": seed, "source_artifact": source,
        "fold_manifest_id": manifest,
    })
    if out.duplicated(["model", "landmark", "cell_id", "seed"]).any():
        raise ValueError(f"Duplicate cell prediction in {source} for {model}")
    if out.fold.isna().any() or set(out.fold.astype(int)) - {1, 2, 3, 4, 5}:
        raise ValueError(f"Invalid/missing fold assignments for {model}")
    if not out.event.isin([0, 1]).all() or not np.isfinite(out.predicted_rul).all():
        raise ValueError(f"Invalid event or prediction values in {source}")
    out["fold"] = out.fold.astype(int)
    out["seed"] = seed
    out.loc[out.event.eq(0), "actual_rul"] = np.nan
    return out


def collect(folds: dict[str, int]) -> pd.DataFrame:
    records = []
    baseline = pd.read_csv(V1 / "baseline_oof_predictions.csv")
    for model, group in baseline.groupby("model", sort=True):
        records.append(normalize(group, model=model, family="tabular_baseline", seed=42,
                                 source="v1/baseline_oof_predictions.csv", folds=folds))
    cpdt = pd.read_csv(CPDT / "cpdt_rul_oof_predictions.csv")
    records.append(normalize(cpdt, model="CPDT-RUL joint", family="trajectory_survival",
                             seed=42, source="cpdt_rul/cpdt_rul_oof_predictions.csv", folds=folds))
    alternatives = CPDT / "trajectory_alternatives"
    for path in sorted(alternatives.glob("**/oof_predictions.csv")):
        parts = path.relative_to(alternatives).parts
        if parts[0] == "multiview_reference":
            seed = int(parts[1].removeprefix("seed_"))
            frame = pd.read_csv(path)
            records.append(normalize(frame, model=f"Multi-view seed {seed}", family="multiview",
                                     seed=seed, source=path.relative_to(ROOT).as_posix(), folds=folds))
        else:
            family = parts[0].replace("__", " / ")
            seed = int(parts[1].removeprefix("seed_"))
            frame = pd.read_csv(path)
            records.append(normalize(frame, model=f"Trajectory alternative: {family}",
                                     family="trajectory_alternative", seed=seed,
                                     source=path.relative_to(ROOT).as_posix(), folds=folds))
    hybrid_path = V1 / "claim_audit_v3/oof_predictions.csv"
    hybrid = pd.read_csv(hybrid_path)
    for name, group in hybrid.groupby("model", sort=True):
        frame = group.rename(columns={"actual_rul": "remaining_observed"}).copy()
        frame["event"] = 1
        records.append(normalize(frame, model=name, family="physics_protocol_hybrid", seed=42,
                                 source="v1/claim_audit_v3/oof_predictions.csv", folds=folds))
    stage_path = V1 / "stage_replication/oof_predictions.csv"
    stage = pd.read_csv(stage_path)
    for (name, seed), group in stage.groupby(["model", "seed"], sort=True):
        frame = group.rename(columns={"actual_rul": "remaining_observed"}).copy()
        frame["event"] = 1
        records.append(normalize(frame, model=f"Stage ExtraTrees {name}, seed {seed}",
                                 family="stage_feature_experiment", seed=int(seed),
                                 source="v1/stage_replication/oof_predictions.csv", folds=folds))
    combined = pd.concat(records, ignore_index=True)
    if combined.fold_manifest_id.ne(MANIFEST_ID).any():
        raise ValueError("One or more artifacts do not reference the canonical fold manifest")
    # Check cross-artifact label, event, and fold agreement for every matched cell/landmark.
    for landmark, rows in combined.groupby("landmark"):
        for col in ("event", "fold", "actual_rul"):
            distinct = rows.groupby("cell_id")[col].nunique(dropna=False)
            if (distinct > 1).any():
                raise ValueError(f"{col} mismatch across artifacts at landmark {landmark}")
    return combined


def metrics(frame: pd.DataFrame) -> dict[str, Any]:
    event = frame[frame.event.eq(1)].dropna(subset=["actual_rul", "predicted_rul"])
    y, pred = event.actual_rul.to_numpy(float), event.predicted_rul.to_numpy(float)
    fold_mae = event.assign(abs_error=np.abs(y - pred)).groupby("fold").abs_error.mean()
    fold_rmse = event.assign(sq_error=(y - pred) ** 2).groupby("fold").sq_error.mean().pow(.5)
    return {
        "eligible_cells": int(frame.cell_id.nunique()), "event_cells": int(event.cell_id.nunique()),
        "censored_cells": int(frame.loc[frame.event.eq(0), "cell_id"].nunique()),
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(mean_squared_error(y, pred) ** .5),
        "r2": float(r2_score(y, pred)) if len(y) > 1 else None,
        "mean_bias_pred_minus_actual": float(np.mean(pred-y)),
        "median_absolute_error": float(np.median(np.abs(pred-y))),
        "mean_fold_mae": float(fold_mae.mean()), "sd_fold_mae": float(fold_mae.std(ddof=1)),
        "mean_fold_rmse": float(fold_rmse.mean()), "sd_fold_rmse": float(fold_rmse.std(ddof=1)),
    }


def paired_bootstrap(a: pd.DataFrame, b: pd.DataFrame, rng: np.random.Generator,
                     iterations: int = 10000) -> dict[str, Any]:
    joined = a[a.event.eq(1)][["cell_id", "actual_rul", "predicted_rul"]].merge(
        b[b.event.eq(1)][["cell_id", "actual_rul", "predicted_rul"]],
        on="cell_id", suffixes=("_candidate", "_baseline"), validate="one_to_one")
    if len(joined) < 2 or not np.allclose(joined.actual_rul_candidate, joined.actual_rul_baseline):
        raise ValueError("Paired bootstrap cells/targets do not align")
    ec = np.abs(joined.predicted_rul_candidate - joined.actual_rul_candidate).to_numpy()
    eb = np.abs(joined.predicted_rul_baseline - joined.actual_rul_baseline).to_numpy()
    indices = rng.integers(0, len(joined), (iterations, len(joined)))
    reduction = (eb[indices].mean(axis=1) - ec[indices].mean(axis=1))
    baseline_mae = float(eb.mean())
    return {"candidate": str(a.model.iloc[0]), "baseline": str(b.model.iloc[0]),
            "n_paired_cells": int(len(joined)), "observed_mae_reduction_cycles": float(eb.mean()-ec.mean()),
            "relative_mae_reduction_percent": float(100*(eb.mean()-ec.mean())/baseline_mae),
            "bootstrap_95pct_reduction_cycles": [float(x) for x in np.quantile(reduction, [.025,.975])],
            "bootstrap_95pct_relative_reduction_percent": [float(x) for x in np.quantile(100*reduction/baseline_mae,[.025,.975])],
            "bootstrap_iterations": iterations, "seed": 20261209}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(OUT),
                        help="New versioned output directory; it must not already exist.")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=False)
    folds = manifest_folds()
    predictions = collect(folds)
    predictions.to_csv(output_dir / "canonical_oof_predictions.csv", index=False)
    summaries=[]
    for (model, family, seed, landmark), group in predictions.groupby(
            ["model", "model_family", "seed", "landmark"], dropna=False, sort=True):
        row={"model":model,"model_family":family,"seed":seed,"landmark":int(landmark),
             "fold_manifest_id":MANIFEST_ID,"split":"5-fold GroupKFold by cell_id",
             "metric_basis":"pooled OOF; event-only point metrics; censored cells have no point target",
             "source_artifact":";".join(sorted(group.source_artifact.unique()))}
        row.update(metrics(group))
        summaries.append(row)
    summary=pd.DataFrame(summaries)
    summary.to_csv(output_dir / "canonical_model_comparison.csv", index=False)
    # Key planned paired comparisons use the same observed-event cells and folds.
    rng=np.random.default_rng(20261209)
    boot=[]
    baseline=summary[summary.model_family.eq("tabular_baseline")]
    for landmark, candidates in [(int(x),g) for x,g in predictions.groupby("landmark")]:
        models=baseline[baseline.landmark.eq(landmark)].sort_values("mae")
        if models.empty: continue
        winner=models.iloc[0]["model"]
        b=predictions[(predictions.model.eq(winner)) & predictions.landmark.eq(landmark) & predictions.seed.eq(42)]
        for candidate in predictions[(predictions.family if False else predictions.model_family.isin(
                ["trajectory_survival","multiview","physics_protocol_hybrid"])) & predictions.landmark.eq(landmark)] .model.unique():
            group=predictions[(predictions.model.eq(candidate)) & predictions.landmark.eq(landmark)]
            # Bootstrap each seed independently; never pool repeated predictions as independent cells.
            for seed, a in group.groupby("seed", dropna=False):
                boot.append({"landmark":landmark,"baseline_model":winner,**paired_bootstrap(a,b,rng)})
    pd.DataFrame(boot).to_csv(output_dir / "paired_cell_bootstrap.csv", index=False)
    # Diagnose whether trajectory error is dominated by systematic bias/range compression.
    diagnostics=[]
    for landmark, group in predictions[predictions.model.eq("CPDT-RUL joint")].groupby("landmark"):
        event=group[group.event.eq(1)].dropna(subset=["actual_rul"])
        y=event.actual_rul.to_numpy(float); p=event.predicted_rul.to_numpy(float)
        diagnostics.append({"landmark":int(landmark),"n_event_cells":len(event),
            "actual_mean":float(y.mean()),"predicted_mean":float(p.mean()),
            "prediction_bias":float((p-y).mean()),"actual_sd":float(y.std(ddof=1)),
            "prediction_sd":float(p.std(ddof=1)),"prediction_to_actual_sd_ratio":float(p.std(ddof=1)/y.std(ddof=1)),
            "predicted_vs_actual_slope":float(np.polyfit(y,p,1)[0]),
            "actual_min":float(y.min()),"actual_max":float(y.max()),
            "predicted_min":float(p.min()),"predicted_max":float(p.max()),
            "mae":float(mean_absolute_error(y,p)),"rmse":float(mean_squared_error(y,p)**.5)})
    pd.DataFrame(diagnostics).to_csv(output_dir / "cpdt_point_diagnostics.csv", index=False)
    manifest={"benchmark_version":"ojas_canonical_oof_final_v1","cohort":"MATR published124",
        "cells":124,"observed_eol_events":43,"right_censored":81,"eol_threshold_ah":0.88,
        "cycle_1_zero_capacity_placeholder":"excluded from valid cycle targets",
        "split_manifest_id":MANIFEST_ID,"fold_manifest_sha256":hashlib.sha256((CPDT/"split_manifest.json").read_bytes()).hexdigest(),
        "split":"5-fold GroupKFold by cell_id","point_metrics":"event-only; censored cells have no fabricated point RUL",
        "source_predictions":"precomputed out-of-fold artifacts only; no models retrained by this script",
        "prediction_rows":int(len(predictions)),"model_configuration_rows":int(len(summary)),
        "note":"OOF table retains censored records for cohort accounting; point metrics are observed-event only."}
    (output_dir/"benchmark_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps({"output":str(output_dir),"prediction_rows":len(predictions),"summary_rows":len(summary),
        "paired_comparisons":len(boot),"cpdt_diagnostics":diagnostics},indent=2))


if __name__ == "__main__":
    main()
