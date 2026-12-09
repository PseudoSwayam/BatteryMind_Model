"""Recover fold-held-out AFT spread from saved multi-view checkpoints.

No training occurs. Fold-specific normalizers and model weights are used to
recompute each cell's OOF survival location and scale for IPCW evaluation.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from cpdt_multiview import MultiViewConfig, MultiViewCPDTRUL
from train_cpdt_multiview import apply_normalizers, make_sequences
from train_cpdt_rul import build_samples


def run() -> None:
    processed = ROOT / "dataset" / "processed"
    cycles = pd.read_csv(processed / "matr_cycle_features_published_124.csv", low_memory=False)
    targets = pd.read_csv(processed / "matr_targets_published_124.csv")
    survival = pd.read_csv(processed / "ssl_deepsurv" / "matr_survival_targets.csv")
    cycles = cycles[(cycles.record_valid.eq(1)) & (cycles.cycle_index.gt(1))].copy()
    frame, deltas, future_q, future_mask = build_samples(cycles, targets, survival)
    arrays = (*make_sequences(frame, cycles), deltas, future_q, future_mask)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    metrics_root = ROOT / "results" / "metrics" / "cpdt_rul"
    for seed in (42, 123, 777):
        source = metrics_root / "experiments" / "objective_full" / f"seed_{seed}"
        manifest = json.loads((source / "split_manifest.json").read_text(encoding="utf-8"))
        means = np.full(len(frame), np.nan); scales = np.full(len(frame), np.nan); folds = np.full(len(frame), -1)
        for info in manifest:
            fold = int(info["fold"])
            train_ids, test_ids = set(info["train_cells"]), set(info["test_cells"])
            train_idx = np.flatnonzero(frame.cell_id.astype(str).isin(train_ids).to_numpy())
            test_idx = np.flatnonzero(frame.cell_id.astype(str).isin(test_ids).to_numpy())
            ckpt_path = ROOT / "models" / "matr" / "cpdt_rul_multiview" / "experiments" / "objective_full" / f"seed_{seed}" / f"fold_{fold}.pt"
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model = MultiViewCPDTRUL(MultiViewConfig(**ckpt["config"])).to(device)
            model.load_state_dict(ckpt["state_dict"]); model.eval()
            scaled = apply_normalizers(arrays[:6], ckpt["normalizers"], train_idx)
            inputs = tuple(torch.tensor(scaled[i][test_idx], dtype=torch.bool if i in (3,4) else torch.float32, device=device)
                           for i in range(5))
            q0 = torch.tensor(frame.iloc[test_idx].q0_ah.to_numpy(np.float32), device=device)
            with torch.no_grad():
                m, s = model.predicted_rul(inputs, q0)
            means[test_idx], scales[test_idx], folds[test_idx] = m.cpu().numpy(), s.cpu().numpy(), fold
        output = frame[["cell_id","batch_id","landmark","event","remaining_observed"]].copy()
        output["predicted_rul"] = means; output["predicted_life_sigma"] = scales; output["fold"] = folds
        if output[["predicted_rul","predicted_life_sigma"]].isna().any().any():
            raise ValueError(f"Missing OOF AFT outputs in seed {seed}")
        output_dir = metrics_root / "trajectory_alternatives" / "multiview_reference" / f"seed_{seed}"
        output_dir.mkdir(parents=True, exist_ok=True)
        output.to_csv(output_dir / "oof_predictions.csv", index=False)
        (output_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        # Saved point predictions must match recomputation from the fold models.
        saved = pd.read_csv(source / "oof_predictions.csv")
        diff = np.abs(output.predicted_rul.to_numpy() - saved.multiview_oof_rul.to_numpy())
        if not np.allclose(diff, 0.0, atol=2e-3, rtol=2e-4):
            raise AssertionError(f"Recovered OOF RUL differs from saved predictions for seed {seed}; max={diff.max()}")
        print(f"seed {seed}: recovered {len(output)} OOF location/scale rows; saved point-prediction parity max error={diff.max():.6g}")


if __name__ == "__main__":
    run()
