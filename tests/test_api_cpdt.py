"""Integration checks for saved CPDT/AFT artifacts and API response contracts."""
from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from api.main import RESEARCH_ARTIFACTS, app


class CPDTAPIIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = TestClient(app)
        cls.client = cls.context.__enter__()
        cls.models = cls.client.get("/api/models").json()
        cells = cls.client.get("/api/datasets/matr_published124/cells").json()
        cls.event_cell = next(cell["cell_id"] for cell in cells if cell["event_observed"])

    @classmethod
    def tearDownClass(cls):
        cls.context.__exit__(None, None, None)

    def test_health_and_cpdt_artifact_are_available(self):
        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertIn("matr_cpdt_rul", health.json()["available_models"])

    def test_later_landmark_does_not_reuse_stale_sensor_window(self):
        response = self.client.post("/api/cpdt/predict", json={
            "dataset_id": "matr_published124", "cell_id": self.event_cell, "landmark": 150,
        })
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertIsNone(body["sensor_quality_source_cycle"])
        self.assertEqual(body["sensor_evidence_status"], "unavailable_after_archive_cycle_100")
        self.assertIsNone(body["sensor_quality"])
        self.assertEqual(body["decision"], "VERIFY")
        self.assertEqual(body["decision_reason_code"], "sensor_quality_unavailable")
        self.assertTrue(body["decision_reasons"])
        self.assertIn("No validated CPDT RUL prediction interval", body["decision_reasons"][-1])
        self.assertIn(body["ood_status"], {"shifted", "within_calibration_reference", "unavailable"})
        if body["ood_status"] != "unavailable":
            self.assertIsNotNone(body["ood_score"])
            self.assertIsNotNone(body["ood_threshold"])

    def test_unsupported_cpdt_landmark_is_rejected(self):
        response = self.client.post("/api/cpdt/predict", json={
            "dataset_id": "matr_published124", "cell_id": self.event_cell, "landmark": 175,
        })
        self.assertEqual(response.status_code, 422)

    def test_unknown_cell_is_not_substituted(self):
        response = self.client.post("/api/cpdt/predict", json={
            "dataset_id": "matr_published124", "cell_id": "unknown-cell", "landmark": 100,
        })
        self.assertEqual(response.status_code, 404)

    def test_research_evaluation_returns_saved_results_and_cohort_scope(self):
        response = self.client.get("/api/research/evaluation")
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["results"]["trajectory"]["status"], "available")
        self.assertEqual(body["results"]["trajectory"]["cohort"]["cells"], 124)
        self.assertGreater(len(body["results"]["survival"]["rows"]), 0)
        self.assertEqual(body["results"]["ood"]["evaluation_status"], "offline_evaluation")

    def test_sensor_test_returns_machine_readable_decision_reasons(self):
        response = self.client.post("/api/sensor-test", json={
            "cell_id": self.event_cell, "cycle_index": 50, "fault_type": "temperature_spike",
        })
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertIn(body["decision"], {"VERIFY", "FLAG", "ABSTAIN", "PREDICT", "RECOMMEND DIAGNOSTIC"})
        self.assertTrue(body["decision_reason_code"])
        self.assertTrue(body["baseline_decision_reason_code"])

    def test_research_endpoint_handles_missing_artifact_and_invalid_category(self):
        RESEARCH_ARTIFACTS["test_missing"] = ("results/metrics/not-present.csv", "test fixture")
        try:
            missing = self.client.get("/api/research/evaluation/test_missing")
            self.assertEqual(missing.status_code, 200)
            self.assertEqual(missing.json()["evaluation_status"], "artifact_missing")
        finally:
            RESEARCH_ARTIFACTS.pop("test_missing", None)
        invalid = self.client.get("/api/research/evaluation/unknown")
        self.assertEqual(invalid.status_code, 404)


if __name__ == "__main__":
    unittest.main()
