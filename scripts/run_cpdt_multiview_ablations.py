"""Run controlled single-seed screening ablations on saved cell folds.

Existing three-seed full-model runs are preserved. This runner creates fresh,
versioned results for the per-view and objective ablation matrices.
"""
from __future__ import annotations

import gc

import torch

from train_cpdt_multiview import run

SEED = 42
EPOCHS = 30


def run_all():
    view_configs = {
        "views_none": (False, False, False),
        "views_temporal": (True, False, False),
        "views_curve": (False, True, False),
        "views_operating": (False, False, True),
        "views_temporal_curve": (True, True, False),
        "views_temporal_operating": (True, False, True),
        "views_curve_operating": (False, True, True),
        "views_all_v2": (True, True, True),
    }
    full_view = (True, True, True)
    objectives = {
        "objective_trajectory_only": {"trajectory":1.,"survival":0.,"masked":0.,"next":0.},
        "objective_trajectory_survival": {"trajectory":1.,"survival":.15,"masked":0.,"next":0.},
        "objective_trajectory_masked": {"trajectory":1.,"survival":0.,"masked":.05,"next":0.},
        "objective_trajectory_next": {"trajectory":1.,"survival":0.,"masked":0.,"next":.05},
        "objective_trajectory_both_aux": {"trajectory":1.,"survival":0.,"masked":.05,"next":.05},
        "objective_full": {"trajectory":1.,"survival":.15,"masked":.05,"next":.05},
    }
    runs = [(name, views, {"trajectory":1.,"survival":.15,"masked":.05,"next":.05})
            for name, views in view_configs.items()]
    runs.extend((name, full_view, weights) for name, weights in objectives.items())
    for index, (name, views, weights) in enumerate(runs, 1):
        print(f"\n[{index}/{len(runs)}] experiment={name} views={views} weights={weights}", flush=True)
        run(EPOCHS, SEED, experiment_name=name, view_enabled=views, loss_weights=weights)
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()


if __name__ == "__main__":
    run_all()
