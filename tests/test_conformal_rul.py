import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from conformal_rul import finite_sample_absolute_quantile, interval_score  # noqa: E402


class ConformalRULTests(unittest.TestCase):
    def test_finite_sample_quantile_uses_correct_order_statistic(self):
        q, n, supported = finite_sample_absolute_quantile(np.array([1., 2., 3., 4.]), .8)
        self.assertEqual(n, 4)
        self.assertTrue(supported)
        self.assertEqual(q, 4.)

    def test_90_percent_is_unavailable_for_tiny_calibration_sample(self):
        q, n, supported = finite_sample_absolute_quantile(np.arange(8.), .9)
        self.assertEqual(n, 8)
        self.assertFalse(supported)
        self.assertTrue(np.isinf(q))

    def test_interval_score_penalizes_misses_and_wide_intervals(self):
        scores = interval_score(np.array([5., 20.]), np.array([0., 0.]),
                                np.array([10., 10.]), .2)
        self.assertAlmostEqual(scores[0], 10.)
        self.assertGreater(scores[1], 10.)


if __name__ == "__main__":
    unittest.main()
