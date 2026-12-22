"""Unit tests for backend.controller SelfHealingController decision loop."""

import os
from pathlib import Path
import tempfile
import unittest

from backend.controller import (
    HealthSnapshot,
    QualitySnapshot,
    SelfHealingController,
    load_events,
)
from backend.drift import DriftDetector, DriftReport, SlidingWindowBuffer


class TestSelfHealingController(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self._prev_state_dir = os.environ.get("STATE_DIR")
        os.environ["STATE_DIR"] = self._tmpdir.name
        self.buffer = SlidingWindowBuffer(window_size=200, trigger_interval=200)
        self.controller = SelfHealingController(
            detector=DriftDetector(),
            buffer=self.buffer,
        )

    def tearDown(self) -> None:
        if self._prev_state_dir is None:
            os.environ.pop("STATE_DIR", None)
        else:
            os.environ["STATE_DIR"] = self._prev_state_dir
        self._tmpdir.cleanup()

    def test_normal_condition_continues(self) -> None:
        report = DriftReport(drift_detected=False, drift_score=0.02)
        decision = self.controller.decide(
            report,
            health=HealthSnapshot(error_rate=0.0, avg_latency_ms=4.0, l_max_ms=50.0),
            quality=QualitySnapshot(baseline_pr_auc=0.84, current_pr_auc=0.84),
        )
        self.assertEqual(decision.action, "CONTINUE")
        self.assertEqual(decision.condition, "Normal")
        self.assertTrue(decision.quality_ok)

    def test_benign_drift_continues_without_retrain(self) -> None:
        report = DriftReport(drift_detected=True, drift_score=0.28)
        decision = self.controller.decide(
            report,
            health=HealthSnapshot(error_rate=0.01, avg_latency_ms=5.0, l_max_ms=50.0),
            quality=QualitySnapshot(baseline_pr_auc=0.84, current_pr_auc=0.82),
        )
        self.assertEqual(decision.action, "CONTINUE")
        self.assertEqual(decision.condition, "Benign Drift")
        self.assertTrue(decision.quality_ok)

    def test_severe_drift_triggers_retrain(self) -> None:
        baseline = {"Amount": [float(i % 20) for i in range(200)]}
        shifted = {"Amount": [float(i % 20) + 100.0 for i in range(200)]}
        retrained = []

        decision = self.controller.run_check(
            baseline=baseline,
            current=shifted,
            health=HealthSnapshot(error_rate=0.0, avg_latency_ms=5.0, l_max_ms=50.0),
            quality=QualitySnapshot(baseline_pr_auc=0.84, current_pr_auc=0.76),
            retrain_fn=lambda: retrained.append(True),
        )
        self.assertEqual(decision.action, "RETRAIN")
        self.assertEqual(decision.condition, "Severe Drift")
        self.assertFalse(decision.quality_ok)
        self.assertEqual(retrained, [True])

        events = load_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["event_type"], "RETRAIN")
        self.assertEqual(events[0]["action"], "RETRAIN")

    def test_service_failure_triggers_rollback(self) -> None:
        rolled_back = []
        report = DriftReport(drift_detected=False, drift_score=0.01)
        decision = self.controller.decide(
            report,
            health=HealthSnapshot(error_rate=0.08, avg_latency_ms=10.0, l_max_ms=50.0),
            quality=QualitySnapshot(baseline_pr_auc=0.84, current_pr_auc=0.84),
        )
        self.assertEqual(decision.action, "ROLLBACK")
        self.assertEqual(decision.condition, "Service Failure")

        # Also test latency > 2 * l_max_ms
        decision_lat = self.controller.run_check(
            baseline={"Amount": [1.0, 2.0, 3.0]},
            current={"Amount": [1.0, 2.0, 3.0]},
            health=HealthSnapshot(error_rate=0.0, avg_latency_ms=120.0, l_max_ms=50.0),
            rollback_fn=lambda: rolled_back.append(True),
        )
        self.assertEqual(decision_lat.action, "ROLLBACK")
        self.assertEqual(rolled_back, [True])

    def test_simulate_scenarios(self) -> None:
        retrained = []
        rolled_back = []

        res_drift = self.controller.simulate(
            "drift", retrain_fn=lambda: retrained.append("drift")
        )
        res_outage = self.controller.simulate(
            "outage", rollback_fn=lambda: rolled_back.append("outage")
        )
        self.assertEqual(res_drift["action_taken"], "RETRAIN")
        self.assertEqual(res_outage["action_taken"], "ROLLBACK")
        self.assertEqual(retrained, ["drift"])
        self.assertEqual(rolled_back, ["outage"])
        self.assertEqual(len(load_events()), 2)

    def test_attach_to_buffer_triggers_at_200_requests(self) -> None:
        self.buffer.set_baseline({"V1": [float(i % 10) for i in range(200)]})
        self.controller.attach_to_buffer()
        for i in range(200):
            self.buffer.append({"V1": float(i % 10)})

        events = load_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["event_type"], "DRIFT_CHECK")
        self.assertEqual(events[0]["action"], "CONTINUE")


if __name__ == "__main__":
    unittest.main()
