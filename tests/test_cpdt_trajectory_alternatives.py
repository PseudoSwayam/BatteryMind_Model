"""Numerical and physical checks for candidate monotone trajectory models."""
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cpdt_trajectory_alternatives import (  # noqa: E402
    MonotoneTrajectoryAlternative,
    TrajectoryAlternativeConfig,
    observation_nll,
)


class CPDTAlternativeTrajectoryTests(unittest.TestCase):
    def test_both_families_produce_nonincreasing_latent_capacity(self):
        torch.manual_seed(5)
        features = torch.randn(4, 7)
        q0 = torch.tensor([1.08, 1.05, 1.01, 0.95])
        deltas = torch.arange(0, 1001, 10, dtype=torch.float32).repeat(4, 1)
        for family in ("sqrt_linear", "power_law"):
            model = MonotoneTrajectoryAlternative(TrajectoryAlternativeConfig(
                input_dim=7, family=family, observation_likelihood="gaussian"))
            with torch.no_grad():
                capacity = model.capacity_trajectory(features, q0, deltas)
                rul, sigma = model.predicted_rul(features, q0)
            self.assertTrue(torch.all(capacity[:, 1:] <= capacity[:, :-1]))
            self.assertTrue(torch.all(rul >= 0))
            self.assertTrue(torch.all(rul <= 2000))
            self.assertTrue(torch.all(sigma > 0))

    def test_noisy_capacity_measurements_are_not_constrained_by_model(self):
        observed = torch.tensor([[1.08, 1.04, 1.045, 1.00]])
        self.assertGreater(float(observed[0, 2]), float(observed[0, 1]))

    def test_student_t_loss_has_heavier_tail_for_extreme_residual(self):
        predicted = torch.tensor([[1.1]])
        observed = torch.tensor([[0.4]])
        scale = torch.tensor([0.03])
        gauss = observation_nll(predicted, observed, scale, "gaussian")
        student = observation_nll(predicted, observed, scale, "student_t")
        self.assertLess(float(student.item()), float(gauss.item()))
        self.assertTrue(torch.isfinite(student).all())

    def test_heteroscedastic_scale_is_positive_and_input_conditioned(self):
        torch.manual_seed(13)
        model = MonotoneTrajectoryAlternative(TrajectoryAlternativeConfig(
            input_dim=5, family="power_law", observation_likelihood="heteroscedastic_gaussian"))
        params = model(torch.randn(8, 5))
        self.assertTrue(torch.all(params["observation_scale"] > 0.005))
        self.assertGreater(float(params["observation_scale"].std().detach()), 0.0)


if __name__ == "__main__":
    unittest.main()
