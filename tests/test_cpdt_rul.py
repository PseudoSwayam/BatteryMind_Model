import sys
import unittest
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cpdt_rul import (  # noqa: E402
    CPDTConfig,
    CPDTRUL,
    first_threshold_crossing,
    gaussian_aft_nll,
    remaining_life_from_crossing,
)
sys.path.insert(0, str(ROOT / "scripts"))
from train_cpdt_rul import feature_columns_for, landmark_features  # noqa: E402
from cpdt_multiview import (  # noqa: E402
    MultiViewConfig,
    MultiViewCPDTRUL,
    masked_reconstruction_loss,
    next_cycle_loss,
)


class CPDTRULTests(unittest.TestCase):
    def test_latent_capacity_is_monotone_but_observations_need_not_be(self):
        model = CPDTRUL(CPDTConfig(input_dim=4))
        with torch.no_grad():
            q = model.capacity_trajectory(
                torch.zeros(2, 4), torch.tensor([1.08, 1.02]),
                torch.tensor([[0., 20., 40.], [0., 20., 40.]])
            )
        self.assertTrue(torch.all(q[:, 1:] <= q[:, :-1]))
        noisy_observations = torch.tensor([1.08, 1.04, 1.05, 0.99])
        self.assertGreater(float(noisy_observations[2]), float(noisy_observations[1]))

    def test_event_and_censor_use_distinct_likelihood_terms(self):
        life = torch.tensor([100.0, 100.0])
        sigma = torch.tensor([10.0, 10.0])
        # A censoring time before the predicted mean should only assert that
        # survival exceeded that lower bound, not penalize it as an event.
        time = torch.tensor([100.0, 70.0])
        event = torch.tensor([1.0, 0.0])
        loss = gaussian_aft_nll(life, sigma, time, event)
        self.assertTrue(torch.isfinite(loss).all())
        self.assertLess(float(loss[1]), float(loss[0]))

    def test_crossing_interpolates_first_crossing_and_preserves_no_crossing(self):
        self.assertAlmostEqual(first_threshold_crossing([10, 20, 30], [1.0, .9, .7], .8), 25.0)
        self.assertEqual(first_threshold_crossing([10, 20], [.95, .9], .8), None)
        self.assertEqual(first_threshold_crossing([10, 20], [.7, .6], .8), 10.0)

    def test_rul_handles_crossing_status_and_dataset_thresholds(self):
        self.assertEqual(remaining_life_from_crossing(50, 80), 30)
        self.assertIsNone(remaining_life_from_crossing(50, None))
        model_matr = CPDTRUL(CPDTConfig(input_dim=2, nominal_capacity_ah=1.1, eol_fraction=.8))
        model_nasa = CPDTRUL(CPDTConfig(input_dim=2, nominal_capacity_ah=2.0, eol_fraction=.7))
        self.assertAlmostEqual(model_matr.config.nominal_capacity_ah * model_matr.config.eol_fraction, .88)
        self.assertAlmostEqual(model_nasa.config.nominal_capacity_ah * model_nasa.config.eol_fraction, 1.4)

    def test_cycle_features_are_robust_and_landmark_truncated(self):
        rows = []
        for cycle in range(1, 121):
            rows.append({"cycle_index": cycle, "record_valid": int(cycle > 1),
                "discharge_capacity_ah": 1.08 - .0002 * cycle + (.002 if cycle % 7 == 0 else 0),
                "policy_readable": "4.8C(60%)-3.6C",
                **{f"q_at_{v:.1f}v_ah": 1.07 - .08 * (v - 2.) for v in np.arange(2., 3.61, .2)}})
        history = __import__("pandas").DataFrame(rows)
        before = landmark_features(history, 50)
        changed = history.copy()
        changed.loc[changed.cycle_index > 50, "discharge_capacity_ah"] = 0.1
        after = landmark_features(changed, 50)
        self.assertIsNotNone(before)
        for key in ("capacity_at_landmark_ah", "capacity_slope_all_history",
                    "dq_dv_peak_ah_per_v", "protocol_mean_rate_c"):
            self.assertAlmostEqual(before[0][key], after[0][key])
        self.assertTrue(np.isfinite(before[0]["dq_dv_peak_ah_per_v"]))
        self.assertTrue(np.isfinite(before[0]["dv_dq_peak_v_per_ah"]))

    def test_feature_schema_excludes_labels_and_oof_predictions(self):
        frame = __import__("pandas").DataFrame(columns=["capacity_at_landmark_ah", "cell_id", "event",
            "remaining_observed", "absolute_end_cycle", "oof_predicted_rul", "ablation_prediction"])
        self.assertEqual(feature_columns_for(frame), ["capacity_at_landmark_ah"])

    def test_sensor_archive_never_substitutes_earlier_cycle(self):
        from api.main import sensor_archive_cycle
        self.assertEqual(sensor_archive_cycle(50, 100), 50)
        self.assertEqual(sensor_archive_cycle(100, 100), 100)
        self.assertIsNone(sensor_archive_cycle(150, 100))
        self.assertIsNone(sensor_archive_cycle(400, 100))

    def test_missing_sensor_evidence_routes_to_verification(self):
        from decision_engine import decide
        self.assertEqual(decide(None, prediction=25, uncertainty_calibrated=False, target="rul"), "VERIFY")

    def test_multiview_encoders_fuse_masked_histories(self):
        model = MultiViewCPDTRUL(MultiViewConfig(temporal_dim=5, curve_points=9, operating_dim=4))
        temporal = torch.randn(3, 6, 5)
        curves = torch.randn(3, 6, 9)
        operating = torch.randn(3, 4)
        valid = torch.tensor([[1,1,1,1,0,0], [1,1,1,0,0,0], [1,1,1,1,1,1]], dtype=torch.bool)
        curve_mask = valid.unsqueeze(-1).expand_as(curves)
        params = model(temporal, curves, operating, valid, curve_mask)
        self.assertEqual(params["rate_sqrt"].shape, (3,))
        self.assertEqual(params["curve_reconstruction"].shape, (3, 6, 9))
        self.assertTrue(torch.all(params["rate_sqrt"] > 0))
        q = model.capacity_trajectory((temporal, curves, operating, valid, curve_mask),
                                      torch.tensor([1.08, 1.05, 1.02]),
                                      torch.tensor([[0., 25., 50.]]*3))
        self.assertTrue(torch.all(q[:, 1:] <= q[:, :-1]))

    def test_unobserved_qv_curves_do_not_affect_fused_rul_parameters(self):
        torch.manual_seed(17)
        model = MultiViewCPDTRUL(MultiViewConfig(temporal_dim=5, curve_points=9, operating_dim=4))
        model.eval()
        temporal = torch.randn(2, 5, 5)
        operating = torch.randn(2, 4)
        valid = torch.ones(2, 5, dtype=torch.bool)
        curve_mask = torch.zeros(2, 5, 9, dtype=torch.bool)
        first_curves = torch.zeros(2, 5, 9)
        second_curves = torch.full((2, 5, 9), 123.0)
        with torch.no_grad():
            first = model(temporal, first_curves, operating, valid, curve_mask)
            second = model(temporal, second_curves, operating, valid, curve_mask)
        self.assertTrue(torch.allclose(first["rate_sqrt"], second["rate_sqrt"]))
        self.assertTrue(torch.allclose(first["rate_linear"], second["rate_linear"]))
        self.assertTrue(torch.allclose(first["life_sigma"], second["life_sigma"]))

    def test_auxiliary_losses_only_score_valid_masked_targets(self):
        pred = torch.tensor([[1., 2., 3.]])
        target = torch.tensor([[0., 0., 99.]])
        masked = torch.tensor([[1, 0, 1]], dtype=torch.bool)
        valid = torch.tensor([[1, 1, 0]], dtype=torch.bool)
        self.assertAlmostEqual(float(masked_reconstruction_loss(pred, target, masked, valid)), 0.5)
        self.assertEqual(float(next_cycle_loss(pred, target, torch.zeros_like(valid))), 0.)


if __name__ == "__main__":
    unittest.main()
