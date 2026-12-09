"""Hand-checkable fixtures for IPCW survival metric implementations."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from survival_metrics import (  # noqa: E402
    CensoringKaplanMeier,
    integrated_brier_score,
    ipcw_brier_score,
    ipcw_cumulative_dynamic_auc,
    ipcw_observed_survival,
    uno_c_index,
)


class SurvivalMetricTests(unittest.TestCase):
    def test_censoring_km_uses_training_censor_events_and_limits(self):
        km = CensoringKaplanMeier.fit(np.array([1., 2., 3., 4.]), np.array([1, 0, 1, 0]))
        self.assertAlmostEqual(km.survival(1.5), 1.0)
        self.assertAlmostEqual(km.survival(2., left_limit=True), 1.0)
        self.assertAlmostEqual(km.survival(2.), 2/3)
        self.assertAlmostEqual(km.survival(4.), 0.0)

    def test_uno_c_index_is_one_for_correctly_ordered_events(self):
        t = np.array([1., 2., 3.]); e = np.array([1, 1, 0])
        km = CensoringKaplanMeier.fit(t, e)
        score, weight, pairs = uno_c_index(t, e, np.array([3., 2., 1.]), km)
        self.assertAlmostEqual(score, 1.0)
        self.assertEqual(pairs, 3)
        self.assertGreater(weight, 0)

    def test_ipcw_brier_matches_uncensored_hand_calculation(self):
        t = np.array([1., 2., 3.]); e = np.array([1, 1, 0])
        km = CensoringKaplanMeier.fit(t, e)
        score, n = ipcw_brier_score(t, e, np.array([.1, .9, .8]), 1.5, km)
        self.assertAlmostEqual(score, (.1**2 + .1**2 + .2**2) / 3)
        self.assertEqual(n, 3)

    def test_dynamic_auc_uses_early_events_as_cases_and_later_followup_as_controls(self):
        t = np.array([1., 2., 3.]); e = np.array([1, 1, 0])
        km = CensoringKaplanMeier.fit(t, e)
        auc, pairs = ipcw_cumulative_dynamic_auc(t, e, np.array([3., 2., 1.]), 1.5, km)
        self.assertAlmostEqual(auc, 1.0)
        self.assertEqual(pairs, 2)

    def test_ipcw_observed_survival_calibration_target_is_known(self):
        t = np.array([1., 2., 3.]); e = np.array([1, 1, 0])
        km = CensoringKaplanMeier.fit(t, e)
        estimate, n = ipcw_observed_survival(t, e, 1.5, km)
        self.assertAlmostEqual(estimate, 2/3)
        self.assertEqual(n, 3)

    def test_unsupported_censoring_tail_returns_nan(self):
        train_km = CensoringKaplanMeier.fit(np.array([1.]), np.array([0]))
        score, included = ipcw_brier_score(np.array([1.]), np.array([1]), np.array([.5]), 1.5, train_km)
        self.assertTrue(np.isnan(score))
        self.assertEqual(included, 0)

    def test_integrated_brier_requires_and_reports_supported_horizons(self):
        t = np.array([1., 2., 3.]); e = np.array([1, 1, 0])
        km = CensoringKaplanMeier.fit(t, e)
        s = np.array([[.2, .1], [.9, .8], [.8, .7]])
        ibs, details = integrated_brier_score(t, e, s, np.array([.5, 1.5]), km)
        self.assertTrue(np.isfinite(ibs))
        self.assertEqual(details["status"], "ok")
        self.assertEqual(len(details["supported_horizons"]), 2)


if __name__ == "__main__":
    unittest.main()
