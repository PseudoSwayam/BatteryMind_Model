"""Create the dashboard's compact, repository-relative evidence snapshot."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parents[1] / "src" / "data" / "projectData.json"


def records(path: str) -> list[dict[str, Any]]:
    frame = pd.read_csv(ROOT / path)
    frame = frame.astype(object).where(pd.notna(frame), None)
    return frame.to_dict(orient="records")


def safe_records(path: str, **filters: Any) -> list[dict[str, Any]]:
    rows = records(path)
    return [r for r in rows if all(r.get(k) in values for k, values in filters.items())]


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main() -> None:
    inventory = records("results/reports/data_inventory.csv")
    inventory = [r for r in inventory if r.get("observations") not in (None, "")]

    nasa_scores = records("results/metrics/nasa_model_comparison.csv")
    matr_soh = records("results/metrics/final_baseline_matr_soh_metrics.csv")
    matr_rul = records("results/metrics/final_baseline_matr_rul_metrics.csv")
    early = records("results/metrics/published_124_early_life_metrics.csv")
    hybrid = records("results/metrics/physics_protocol_hybrid/hybrid_model_metrics.csv")
    cross = records("results/metrics/cross_dataset_results.csv")
    anomaly = records("results/metrics/anomaly_comparison_final.csv")
    sensor = records("results/metrics/sensortrust_fault_metrics.csv")
    model_comparison = records("results/metrics/model_comparison.csv")
    shap = records("results/metrics/shap_feature_comparison.csv")

    train_log = pd.read_csv(ROOT / "results/metrics/self_supervised_deepsurv/training_log.csv")
    train_log = train_log.where(pd.notna(train_log), None)
    train_series = []
    for (phase, epoch), group in train_log.groupby(["phase", "epoch"], dropna=True):
        row: dict[str, Any] = {"phase": str(phase), "epoch": int(epoch), "folds": int(group.fold.nunique())}
        for col in ("train_masked_mse", "train_cox_npll"):
            vals = pd.to_numeric(group[col], errors="coerce").dropna()
            row[col] = float(vals.mean()) if len(vals) else None
        train_series.append(row)

    deep_surv = json.loads((ROOT / "results/metrics/self_supervised_deepsurv/run_summary.json").read_text(encoding="utf-8"))
    matr_summary = json.loads((ROOT / "models/matr/physics_protocol_hybrid/metadata.json").read_text(encoding="utf-8"))
    target = pd.read_csv(ROOT / "dataset/processed/ssl_deepsurv/matr_survival_targets.csv")

    hybrid_preds = pd.read_csv(ROOT / "results/predictions/matr_hybrid_physics_point_heads_oof.csv")
    example = hybrid_preds[
        (hybrid_preds.landmark_cycle == 100)
        & (hybrid_preds.model == "PhysicsProtocol_Ridge_PointHead")
        & (hybrid_preds.prediction_target == "remaining_cycles")
    ].iloc[0].to_dict()
    point_example = {
        "cell_id": str(example["cell_id"]),
        "landmark_cycle": int(example["landmark_cycle"]),
        "fold": int(example["fold"]),
        "actual_remaining_cycles": float(example["remaining_lower"]),
        "oof_predicted_remaining_cycles": float(example["oof_prediction"]),
        "label": "Actual held-out OOF prediction; one cell example",
    }

    catboost_row = hybrid_preds[
        (hybrid_preds.landmark_cycle == 100)
        & (hybrid_preds.model == "PhysicsProtocol_Catboost_PointHead")
        & (hybrid_preds.prediction_target == "remaining_cycles")
    ].iloc[0].to_dict()
    catboost_example = {
        "cell_id": str(catboost_row["cell_id"]),
        "landmark_cycle": int(catboost_row["landmark_cycle"]),
        "fold": int(catboost_row["fold"]),
        "actual_remaining_cycles": float(catboost_row["remaining_lower"]),
        "oof_predicted_remaining_cycles": float(catboost_row["oof_prediction"]),
        "label": "Actual held-out OOF prediction; one cell example",
    }

    soh_predictions = pd.read_csv(ROOT / "results/predictions/matr_hybrid_soh_oof.csv")
    soh_row = soh_predictions.iloc[0].to_dict()
    soh_example = {
        "cell_id": str(soh_row["cell_id"]), "cycle_index": int(soh_row["cycle_index"]),
        "fold": int(soh_row["fold"]), "actual_soh_percent": float(soh_row["soh_percent"]),
        "oof_predicted_soh_percent": float(soh_row["oof_predicted_soh_percent"]),
        "label": "Actual held-out OOF prediction; one cycle example",
    }

    aft_predictions = pd.read_csv(ROOT / "results/predictions/matr_hybrid_aft_landmark_oof.csv")
    aft_row = aft_predictions[aft_predictions.landmark_cycle == 50].iloc[0].to_dict()
    aft_example = {
        "cell_id": str(aft_row["cell_id"]), "landmark_cycle": int(aft_row["landmark_cycle"]),
        "fold": int(aft_row["fold"]), "actual_time": float(aft_row["target_time"]),
        "event": int(aft_row["event"]), "predicted_total_life": float(aft_row["oof_predicted_total_life_cycles"]),
        "label": "Actual held-out OOF survival prediction; event/censor status retained",
    }

    ssl_preds = records("results/metrics/self_supervised_deepsurv/oof_survival_predictions.csv")
    ssl_example = ssl_preds[0] if ssl_preds else {}

    datasets = [
        {
            "id": "matr-severson",
            "name": "MATR · Severson 2019",
            "family": "Primary research cohort",
            "origin": "Three MATLAB v7.3/HDF5 batches: May 2017, June 2017, April 2018.",
            "rawCells": 140,
            "canonicalCells": 124,
            "rawCycleRecords": 114738,
            "processedRows": 99322,
            "validCycles": 99198,
            "events": 43,
            "censored": 81,
            "features": 84,
            "targets": ["SoH (%)", "RUL (cycles)", "total cycle life", "event/censor indicator"],
            "status": "Trained and evaluated",
            "note": "Raw extraction has 140 source rows; the published canonical cohort is 124. Validation reports no missing summary fields, but 46 empty sample cycles in the May source batch. All 43 observed EOL events are in the June 2017 batch.",
            "source": "results/reports/matr_data_validation.md; dataset/processed/matr_cycle_features_published_124.csv; dataset/processed/ssl_deepsurv/matr_survival_targets.csv",
            "schema": [
                ["cycle_index", "integer", "Observed cycle position", "Input"],
                ["discharge_capacity_ah", "continuous · Ah", "Measured discharge capacity; source for the MATR SoH/EOL target", "Input/target source"],
                ["voltage/current/temperature", "continuous", "Measured per-cycle summaries and intra-cycle curves", "Input"],
                ["internal_resistance", "continuous · source units", "Available diagnostic measurement; not synthesized", "Input where present"],
                ["Q(V) at voltage bins", "continuous · Ah", "Discharge capacity at sampled voltage levels", "Derived feature"],
                ["soh_percent", "continuous · %", "Discharge capacity relative to documented nominal reference", "Target"],
                ["rul_cycles / event", "integer + binary", "Remaining life and observed/censored event labels", "Target"],
            ],
        },
        {
            "id": "nasa",
            "name": "NASA Ames battery aging",
            "family": "Development benchmark",
            "origin": "NASA Ames Prognostics Center of Excellence MATLAB aging records.",
            "rawCells": 4,
            "canonicalCells": 4,
            "rawCycleRecords": 636,
            "processedRows": 636,
            "validCycles": 636,
            "events": None,
            "censored": None,
            "features": 18,
            "targets": ["discharge capacity", "SoH (%)", "RUL (cycles)"],
            "status": "Trained and evaluated",
            "note": "The main evaluation subset uses B0005, B0006, B0007, and B0018. The inventory records six missing values for B0018. Grouping is leave-one-battery-out. NASA definitions remain separate from MATR.",
            "source": "results/metrics/nasa_model_comparison.csv; src/batterymind.py; src/phase2_pipeline.py",
            "schema": [
                ["cycle_index", "integer", "Cycle position", "Input"],
                ["voltage/current/temperature", "continuous", "Measured signals and cycle summaries", "Input"],
                ["charge/discharge duration", "continuous · seconds", "Operation timing summaries", "Input"],
                ["discharge_capacity_ah", "continuous · Ah", "Measured capacity; source for SoH and EOL targets", "Target source / RUL input"],
                ["soh_percent / rul_cycles", "continuous", "Capacity health and remaining cycles under NASA project definition", "Targets"],
            ],
        },
        {
            "id": "mendeley",
            "name": "Mendeley · industrial LFP 40 Ah",
            "family": "Supplementary data",
            "origin": "One pack sequence distributed as a 3,000-cycle CSV and supporting documentation.",
            "rawCells": 1,
            "canonicalCells": 1,
            "rawCycleRecords": 3000,
            "processedRows": 3000,
            "validCycles": 3000,
            "events": None,
            "censored": None,
            "features": 17,
            "targets": ["SoH (%)", "RUL (cycles)"],
            "status": "Supplementary SoH models trained; RUL skipped",
            "note": "RUL labels are cycle-count-derived and leak cycle number; no supervised RUL score is reported. One experiment-informed pack is not independent sensor-fault validation.",
            "source": "results/reports/data_inventory.csv; results/metrics/model_comparison.csv; dataset/processed/mendeley_cycle_features.csv",
            "schema": [
                ["CycleNumber", "integer", "Recorded cycle position", "Input"],
                ["Capacity(Ah), Voltage, Current, Temperature", "continuous", "Pack-level sequence readings", "Input"],
                ["Cell1_V … Cell8_V", "continuous · V", "Eight cell voltages in a single pack", "Input"],
                ["SOH(%)", "continuous · %", "Source-provided capacity-derived health", "Target"],
                ["RUL(cycles)", "integer", "Source label directly derived from cycle count", "Excluded: leakage"],
            ],
        },
        {
            "id": "matr-2018",
            "name": "MATR · 2018 diagnostics",
            "family": "Exploratory diagnostic data",
            "origin": "Three schema-specific MATLAB diagnostic/variable-charge files.",
            "rawCells": None,
            "canonicalCells": None,
            "rawCycleRecords": None,
            "processedRows": None,
            "validCycles": None,
            "events": None,
            "censored": None,
            "features": None,
            "targets": ["Diagnostic labels where present"],
            "status": "Inspected; not included in unified training",
            "note": "Different schema and protocols. The repository does not establish a comparable supervised cohort, so no combined score is presented.",
            "source": "results/reports/data_inventory.csv",
            "schema": [["File-specific diagnostic fields", "mixed / schema-specific", "Require per-file parsing and label audit", "Exploratory only"]],
        },
    ]

    payload = {
        "generatedFrom": "repository CSV/JSON artifacts; see project-knowledge.md",
        "project": {
            "name": "BatteryMind",
            "subtitle": "Battery health · lifetime · evidence-aware monitoring",
            "description": "A research proof of concept that compares battery SoH/RUL baselines, explores self-supervised survival representation learning, and evaluates protocol-aware MATR hybrids.",
            "cohort": "Offline research · cell-grouped evaluation",
            "hardware": "NVIDIA GeForce RTX 5060 · CUDA ordinal cuda:0",
            "stats": [
                {"label": "Research datasets", "value": "4", "detail": "NASA · MATR 2019 · MATR diagnostics · Mendeley"},
                {"label": "Canonical MATR cells", "value": "124", "detail": "43 observed EOL · 81 right-censored"},
                {"label": "Baseline regressors", "value": "6", "detail": "Linear · Ridge · RF · Extra Trees · CatBoost · XGBoost"},
                {"label": "Novel hybrid families", "value": "2", "detail": "Self-supervised CNN-LSTM/DeepSurv · physics/protocol"},
            ],
        },
        "datasets": datasets,
        "nasaScores": nasa_scores,
        "matrSohScores": matr_soh,
        "matrRulScores": matr_rul,
        "earlyLifeScores": early,
        "hybridScores": hybrid,
        "crossDatasetScores": cross,
        "anomalyScores": anomaly,
        "sensorTrustScores": sensor,
        "legacyModelStatus": model_comparison,
        "shap": shap,
        "trainingSeries": train_series,
        "deepSurvSummary": deep_surv,
        "physicsHybridMetadata": matr_summary,
        "survivalTargetCounts": {"cells": int(len(target)), "events": int(target.event.sum()), "censored": int((target.event == 0).sum())},
        "pointExample": point_example,
        "catboostExample": catboost_example,
        "sohExample": soh_example,
        "aftExample": aft_example,
        "survivalExample": ssl_example,
        "sources": [
            {"label": "Project runbook", "path": "README.md"},
            {"label": "Baseline training pipeline", "path": "src/phase2_pipeline.py"},
            {"label": "NASA/Mendeley parsers and experiments", "path": "src/batterymind.py"},
            {"label": "Severson parser", "path": "src/matr_loader.py"},
            {"label": "Published cohort selection", "path": "src/matr_integrity.py"},
            {"label": "Self-supervised architecture and training", "path": "scripts/train_matr_ssl_deepsurv.py"},
            {"label": "Physics/protocol hybrid", "path": "scripts/train_matr_physics_hybrid.py"},
            {"label": "Final validation and reports", "path": "scripts/run_final_validation.py"},
            {"label": "Model score artifacts", "path": "results/metrics/"},
            {"label": "Dataset audit", "path": "results/reports/data_inventory.csv"},
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(json_safe(payload), indent=2, allow_nan=False), encoding="utf-8")
    print(f"Wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
