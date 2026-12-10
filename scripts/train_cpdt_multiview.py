"""Train a compact multi-view CPDT candidate with cell-grouped OOF evaluation.

The experiment uses only published-124 cycle features through each landmark.
It is intentionally separate from the baseline CPDT artifact and never
overwrites the baseline results.
"""
from __future__ import annotations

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
from cpdt_multiview import MultiViewConfig, MultiViewCPDTRUL, masked_reconstruction_loss, next_cycle_loss  # noqa: E402
from cpdt_rul import gaussian_aft_nll  # noqa: E402
from train_cpdt_rul import build_samples, concordance_index  # noqa: E402

TEMPORAL = ["discharge_capacity_ah", "discharge_voltage_mean", "discharge_voltage_std",
            "discharge_current_mean", "discharge_current_std", "discharge_temperature_mean",
            "discharge_temperature_std", "charge_duration_time_units",
            "discharge_duration_time_units", "internal_resistance"]
CURVES = [f"q_at_{v:.1f}v_ah" for v in np.arange(2., 3.61, .2)]
OPERATING = ["protocol_rate_1_c", "protocol_knee_pct", "protocol_rate_2_c",
             "protocol_mean_rate_c", "protocol_peak_rate_c"]


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def make_sequences(frame: pd.DataFrame, cycles: pd.DataFrame) -> tuple[np.ndarray, ...]:
    max_len = int(frame.landmark.max())
    n, dt, dq = len(frame), len(TEMPORAL), len(CURVES)
    temporal = np.full((n, max_len, dt), np.nan, np.float32)
    curves = np.full((n, max_len, dq), np.nan, np.float32)
    valid = np.zeros((n, max_len), bool)
    histories = {str(cell): rows.sort_values("cycle_index") for cell, rows in cycles.groupby("cell_id", sort=False)}
    for i, rec in enumerate(frame.itertuples(index=False)):
        hist = histories[str(rec.cell_id)]
        hist = hist[(hist.cycle_index <= int(rec.landmark)) & (hist.record_valid == 1)]
        hist = hist.tail(max_len)
        length = len(hist)
        if not length: continue
        temporal[i, :length] = hist[TEMPORAL].to_numpy(np.float32)
        curves[i, :length] = hist[CURVES].to_numpy(np.float32)
        valid[i, :length] = True
    operating = frame[OPERATING].to_numpy(np.float32)
    next_target = np.full((n, max_len), np.nan, np.float32)
    next_mask = np.zeros((n, max_len), bool)
    for i in range(n):
        n_valid = int(valid[i].sum())
        if n_valid > 1:
            next_target[i, :n_valid-1] = temporal[i, 1:n_valid, 0]
            next_mask[i, :n_valid-1] = True
    return temporal, curves, operating, valid, next_target, next_mask


def fit_normalizers(temporal: np.ndarray, curves: np.ndarray, operating: np.ndarray,
                    valid: np.ndarray, train_idx: np.ndarray):
    tvals = temporal[train_idx][valid[train_idx]]
    cvals = curves[train_idx][valid[train_idx]].reshape(-1, curves.shape[-1])
    t_imputer, c_imputer = SimpleImputer(strategy="median"), SimpleImputer(strategy="median")
    t_scaler, c_scaler = StandardScaler(), StandardScaler()
    t_scaler.fit(t_imputer.fit_transform(tvals)); c_scaler.fit(c_imputer.fit_transform(cvals))
    op_imputer, op_scaler = SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()
    op_scaler.fit(op_imputer.fit_transform(operating[train_idx]))
    return (t_imputer, t_scaler, c_imputer, c_scaler, op_imputer, op_scaler)


def apply_normalizers(arrays, transformers, train_idx):
    temporal, curves, operating, valid, next_target, next_mask = arrays
    ti, ts, ci, cs, oi, os = transformers
    out_t = np.zeros_like(temporal); out_c = np.zeros_like(curves)
    for idx in range(len(temporal)):
        length = int(valid[idx].sum())
        if length:
            out_t[idx, :length] = ts.transform(ti.transform(temporal[idx, :length]))
            out_c[idx, :length] = cs.transform(ci.transform(curves[idx, :length]))
    out_op = os.transform(oi.transform(operating)).astype(np.float32)
    # Next-cycle targets are standardized capacity at t+1, using training-only parameters.
    next_target = np.nan_to_num(next_target, nan=0.).astype(np.float32)
    next_target = (next_target - float(ts.mean_[0])) / float(ts.scale_[0])
    return (out_t, out_c, out_op, valid, np.isfinite(curves), next_target, next_mask)


def train_fold(frame, arrays, train_idx, test_idx, *, epochs: int, seed: int,
               device: torch.device, save_path: Path | None = None,
               view_enabled: tuple[bool, bool, bool] = (True, True, True),
               loss_weights: dict[str, float] | None = None):
    seed_all(seed)
    loss_weights = loss_weights or {"trajectory":1., "survival":.15, "masked":.05, "next":.05}
    transforms = fit_normalizers(*arrays[:4], train_idx)
    t, c, op, valid, c_mask, next_y, next_mask = apply_normalizers(arrays[:6], transforms, train_idx)
    # Curves are considered observed only when finite and in a valid cycle.
    c_mask &= valid[:, :, None]
    tensors = [torch.tensor(t[train_idx]), torch.tensor(c[train_idx]), torch.tensor(op[train_idx]),
               torch.tensor(valid[train_idx]), torch.tensor(c_mask[train_idx]),
               torch.tensor(frame.iloc[train_idx].q0_ah.to_numpy(np.float32)),
               torch.tensor(arrays[6][train_idx]), torch.tensor(arrays[7][train_idx]),
               torch.tensor(arrays[8][train_idx]), torch.tensor(frame.iloc[train_idx].remaining_observed.to_numpy(np.float32)),
               torch.tensor(frame.iloc[train_idx].event.to_numpy(np.float32)), torch.tensor(next_y[train_idx]),
               torch.tensor(next_mask[train_idx])]
    loader = DataLoader(TensorDataset(*tensors), batch_size=32, shuffle=True, num_workers=0,
                        pin_memory=device.type == "cuda")
    model = MultiViewCPDTRUL(MultiViewConfig(len(TEMPORAL), len(CURVES), len(OPERATING))).to(device)
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=2e-3)
    started = time.perf_counter()
    logs = []
    for epoch in range(epochs):
        model.train(); sums = {k: 0. for k in ("total", "trajectory", "survival", "masked", "next")}; batches = 0
        for batch in loader:
            (bt, bc, bo, bm, bcurve_valid, q0, deltas, future_q, future_mask,
             observed_time, event, next_yb, next_mb) = [x.to(device, non_blocking=True) for x in batch]
            random_mask = (torch.rand_like(bc) < .15) & bcurve_valid
            corrupted = bc.masked_fill(random_mask, 0.)
            observed = bcurve_valid & ~random_mask
            optimizer.zero_grad(set_to_none=True)
            out = model(bt, corrupted, bo, bm, observed, view_enabled=view_enabled)
            d = deltas.clamp_min(0.) / 100.
            q_pred = (q0[:, None] / 1.1 - out["rate_sqrt"][:, None] * torch.sqrt(d)
                      - out["rate_linear"][:, None] * d).clamp_min(0.) * 1.1
            residual = (q_pred - future_q) / 1.1
            maskf = future_mask.to(residual.dtype)
            traj_each = (torch.nn.functional.huber_loss(residual, torch.zeros_like(residual), reduction="none", delta=.02)*maskf).sum(1)/maskf.sum(1).clamp_min(1.)
            trajectory_loss = traj_each.mean()
            drop = (q0 / 1.1 - .8).clamp_min(0.)
            a, b = out["rate_sqrt"], out["rate_linear"]
            u = 2*drop/(a + torch.sqrt(a.square()+4*b*drop).clamp_min(1e-8))
            life = 100*u.square()
            survival_loss = gaussian_aft_nll(life, out["life_sigma"], observed_time, event).mean()
            valid_curve = bcurve_valid & bm.unsqueeze(-1)
            masked_loss = masked_reconstruction_loss(out["curve_reconstruction"], bc, random_mask, valid_curve)
            next_loss = next_cycle_loss(out["next_cycle_capacity"], next_yb, next_mb)
            total = (loss_weights.get("trajectory", 0.)*trajectory_loss
                     + loss_weights.get("survival", 0.)*survival_loss
                     + loss_weights.get("masked", 0.)*masked_loss
                     + loss_weights.get("next", 0.)*next_loss)
            if not torch.isfinite(total): raise FloatingPointError(f"Nonfinite loss in fold epoch {epoch+1}")
            total.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 3.); optimizer.step()
            for k, v in zip(sums, [total, trajectory_loss, survival_loss, masked_loss, next_loss]): sums[k] += float(v.detach())
            batches += 1
        logs.append({"fold_seed": seed, "epoch": epoch+1, "parameter_count":parameter_count,
                     **{k: v/max(1,batches) for k,v in sums.items()}})
    model.eval()
    test_inputs = tuple(torch.tensor(x[test_idx], dtype=torch.float32, device=device) for x in (t,c,op,valid,c_mask))
    with torch.no_grad():
        pred, _ = model.predicted_rul(test_inputs, torch.tensor(frame.iloc[test_idx].q0_ah.to_numpy(np.float32),device=device))
    duration_seconds = time.perf_counter() - started
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.cpu().state_dict(), "config": model.config.__dict__,
                    "normalizers": transforms, "seed": seed, "epochs": epochs,
                    "view_enabled":view_enabled,"loss_weights":loss_weights,
                    "parameter_count":parameter_count}, save_path)
    return pred.cpu().numpy(), logs, {"parameter_count":parameter_count,"duration_seconds":duration_seconds}


def run(epochs: int = 30, seed: int = 42, *, experiment_name: str = "full_auxiliary",
        view_enabled: tuple[bool, bool, bool] = (True, True, True),
        loss_weights: dict[str, float] | None = None):
    data = ROOT / "dataset" / "processed"
    cycles = pd.read_csv(data / "matr_cycle_features_published_124.csv", low_memory=False)
    cycles = cycles[(cycles.record_valid == 1) & (cycles.cycle_index > 1)].copy()
    targets = pd.read_csv(data / "matr_targets_published_124.csv")
    survival = pd.read_csv(data / "ssl_deepsurv" / "matr_survival_targets.csv")
    frame, deltas, future_q, future_mask = build_samples(cycles, targets, survival)
    arrays = (*make_sequences(frame, cycles), deltas, future_q, future_mask)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Multi-view CPDT: {len(frame)} landmark samples, {frame.cell_id.nunique()} cells, device={device}")
    if device.type == "cuda": print("GPU:", torch.cuda.get_device_name(0))
    oof = np.full(len(frame), np.nan); fold_ids = np.full(len(frame), -1)
    fold_manifest, logs, fold_metric_rows, fold_runtime = [], [], [], []
    for fold, (tr, te) in enumerate(GroupKFold(5).split(frame, groups=frame.cell_id), 1):
        path = ROOT / "models" / "matr" / "cpdt_rul_multiview" / "experiments" / experiment_name / f"seed_{seed}" / f"fold_{fold}.pt"
        pred, history, runtime = train_fold(frame, arrays, tr, te, epochs=epochs, seed=seed+fold,
                                   device=device, save_path=path, view_enabled=view_enabled,
                                   loss_weights=loss_weights)
        oof[te] = pred; fold_ids[te] = fold; logs.extend([{"fold":fold, **x} for x in history])
        fold_runtime.append({"fold":fold,"seed":seed,"duration_seconds":runtime["duration_seconds"],
                             "parameter_count":runtime["parameter_count"],"train_cells":frame.iloc[tr].cell_id.nunique(),
                             "test_cells":frame.iloc[te].cell_id.nunique()})
        test_rows = frame.iloc[te].copy(); test_rows["prediction"] = pred; test_rows["fold"] = fold
        for landmark, group in test_rows.groupby("landmark"):
            event_rows = group[group.event.eq(1)]
            y=event_rows.remaining_observed.to_numpy(float); p=event_rows.prediction.to_numpy(float)
            fold_metric_rows.append({"experiment":experiment_name,"seed":seed,"fold":fold,"landmark":int(landmark),
                "n_event_cells":len(y),"n_censored_cells":int(group.event.eq(0).sum()),
                "mae":mean_absolute_error(y,p) if len(y) else np.nan,
                "rmse":mean_squared_error(y,p)**.5 if len(y) else np.nan,
                "r2":r2_score(y,p) if len(y)>1 else np.nan})
        train_cells = set(frame.iloc[tr].cell_id); test_cells = set(frame.iloc[te].cell_id)
        if train_cells & test_cells: raise AssertionError("Cell leakage across fold")
        fold_manifest.append({"fold":fold,"train_cells":sorted(train_cells),"test_cells":sorted(test_cells)})
        print(f"fold {fold}/5 complete; held-out cells={len(test_cells)}")
    frame = frame.copy(); frame["multiview_oof_rul"] = oof; frame["fold"] = fold_ids
    out_dir = ROOT / "results" / "metrics" / "cpdt_rul" / "experiments" / experiment_name / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    frame[["cell_id","batch_id","landmark","event","remaining_observed","multiview_oof_rul","fold"]].to_csv(out_dir/"oof_predictions.csv",index=False)
    pd.DataFrame(logs).to_csv(out_dir/"training_log.csv",index=False)
    pd.DataFrame(fold_metric_rows).to_csv(out_dir/"fold_metrics.csv",index=False)
    pd.DataFrame(fold_runtime).to_csv(out_dir/"fold_runtime.csv",index=False)
    (out_dir/"config.json").write_text(json.dumps({"experiment":experiment_name,"seed":seed,"epochs":epochs,
        "view_enabled":{"temporal":view_enabled[0],"curve":view_enabled[1],"operating":view_enabled[2]},
        "loss_weights":loss_weights or {"trajectory":1.,"survival":.15,"masked":.05,"next":.05},
        "temporal_features":TEMPORAL,"curve_features":CURVES,"operating_features":OPERATING,
        "split":"5-fold GroupKFold(cell_id)"},indent=2),encoding="utf-8")
    (out_dir/"split_manifest.json").write_text(json.dumps(fold_manifest,indent=2),encoding="utf-8")
    metric_rows=[]
    for landmark, group in frame.groupby("landmark",sort=True):
        ev=group[(group.event==1)&group.multiview_oof_rul.notna()]
        cidx,pairs=concordance_index(group.remaining_observed.to_numpy(float),group.event.to_numpy(int),group.multiview_oof_rul.to_numpy(float))
        y=ev.remaining_observed.to_numpy(float); p=ev.multiview_oof_rul.to_numpy(float)
        metric_rows.append({"model":"CPDT-RUL_multiview_candidate","landmark":int(landmark),"n_event_cells":len(y),
            "n_censored_cells":int((group.event==0).sum()),"mae":mean_absolute_error(y,p),
            "rmse":mean_squared_error(y,p)**.5,"r2":r2_score(y,p) if len(y)>1 else np.nan,
            "harrell_c_index_all_cells":cidx,"comparable_pairs":pairs,"seed":seed,"epochs":epochs})
    metrics=pd.DataFrame(metric_rows); metrics.to_csv(out_dir/"oof_metrics.csv",index=False)
    print(metrics.to_string(index=False))
    return metrics


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument("--epochs",type=int,default=30); parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--experiment",default="full_auxiliary")
    parser.add_argument("--views",default="temporal,curve,operating",help="comma-separated subset of temporal,curve,operating; use 'none' for intercept-only")
    parser.add_argument("--trajectory-weight",type=float,default=1.)
    parser.add_argument("--survival-weight",type=float,default=.15)
    parser.add_argument("--masked-weight",type=float,default=.05)
    parser.add_argument("--next-weight",type=float,default=.05)
    args=parser.parse_args()
    selected=set() if args.views.strip().lower()=="none" else set(args.views.split(","))
    unknown=selected-{"temporal","curve","operating"}
    if unknown: parser.error(f"unknown views: {sorted(unknown)}")
    weights={"trajectory":args.trajectory_weight,"survival":args.survival_weight,"masked":args.masked_weight,"next":args.next_weight}
    if any(value<0 for value in weights.values()): parser.error("loss weights must be nonnegative")
    run(args.epochs,args.seed,experiment_name=args.experiment,
        view_enabled=("temporal" in selected,"curve" in selected,"operating" in selected),loss_weights=weights)
