import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from degradation_stage import STAGE_FEATURES, historical_stage_features  # noqa: E402


class DegradationStageTests(unittest.TestCase):
    def test_features_are_truncated_at_landmark(self):
        cycles = np.arange(1, 101)
        capacity = 1.1 - .0001 * cycles - .000001 * cycles ** 2
        frame = pd.DataFrame({"cycle_index": cycles, "discharge_capacity_ah": capacity,
                              "record_valid": 1})
        before = historical_stage_features(frame, 60)
        changed_future = frame.copy()
        changed_future.loc[changed_future.cycle_index > 60, "discharge_capacity_ah"] *= .1
        after = historical_stage_features(changed_future, 60)
        for key in STAGE_FEATURES:
            if np.isfinite(before[key]):
                self.assertAlmostEqual(before[key], after[key])

    def test_too_short_history_returns_missing_stage_features(self):
        frame = pd.DataFrame({"cycle_index": [1, 2, 3], "discharge_capacity_ah": [1.1, 1.09, 1.08],
                              "record_valid": 1})
        values = historical_stage_features(frame, 3)
        self.assertTrue(all(np.isnan(values[key]) for key in STAGE_FEATURES))


if __name__ == "__main__":
    unittest.main()
