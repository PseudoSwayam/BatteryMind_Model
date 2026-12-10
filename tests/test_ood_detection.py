import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ood_detection import MahalanobisOOD  # noqa: E402


class OODDetectionTests(unittest.TestCase):
    def test_calibration_is_finite_and_shift_increases_distance(self):
        rng = np.random.default_rng(4)
        train = rng.normal(size=(40, 7))
        calibration = rng.normal(size=(12, 7))
        detector = MahalanobisOOD.fit(train, calibration, .95)
        self.assertTrue(np.isfinite(detector.threshold))
        ordinary = detector.score(np.zeros((1, 7)))[0]
        shifted = detector.score(np.full((1, 7), 8.0))[0]
        self.assertGreater(shifted, ordinary)

    def test_rejects_nonfinite_inputs(self):
        with self.assertRaises(ValueError):
            MahalanobisOOD.fit(np.array([[1., np.nan], [2., 3.], [3., 4.]]), np.ones((2, 2)))


if __name__ == "__main__":
    unittest.main()
