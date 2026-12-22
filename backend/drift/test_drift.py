"""Unit tests for backend.drift sliding-window buffer and statistical detectors."""

from pathlib import Path
import tempfile
import unittest

from backend.drift import (
    DriftDetector,
    SlidingWindowBuffer,
    compute_chi_square,
    compute_ks,
    compute_psi,
    get_default_buffer,
    record_feature_vector,
)


class TestDriftDetectors(unittest.TestCase):
    def test_psi_no_drift_and_severe_drift(self) -> None:
        baseline = [float(i % 10) for i in range(500)]
        same = [float(i % 10) for i in range(500)]
        shifted = [float(i % 10) + 25.0 for i in range(500)]

        self.assertLess(compute_psi(baseline, same), 0.05)
        self.assertGreater(compute_psi(baseline, shifted), 0.2)

    def test_ks_no_drift_and_severe_drift(self) -> None:
        baseline = [float(i) / 100.0 for i in range(200)]
        same = [float(i) / 100.0 for i in range(200)]
        shifted = [float(i) / 100.0 + 5.0 for i in range(200)]

        stat_same, p_same = compute_ks(baseline, same)
        stat_shift, p_shift = compute_ks(baseline, shifted)

        self.assertAlmostEqual(stat_same, 0.0, places=4)
        self.assertGreater(p_same, 0.01)
        self.assertGreater(stat_shift, 0.5)
        self.assertLess(p_shift, 0.01)

    def test_chi_square_categorical_drift(self) -> None:
        baseline = ["A"] * 150 + ["B"] * 40 + ["C"] * 10
        same = ["A"] * 148 + ["B"] * 42 + ["C"] * 10
        shifted = ["A"] * 20 + ["B"] * 40 + ["C"] * 140

        _, p_same = compute_chi_square(baseline, same)
        _, p_shift = compute_chi_square(baseline, shifted)

        self.assertGreater(p_same, 0.01)
        self.assertLess(p_shift, 0.01)

    def test_detector_evaluate_mixed_features(self) -> None:
        baseline = {
            "Amount": [float(i % 50) for i in range(200)],
            "Channel": ["web"] * 150 + ["mobile"] * 50,
        }
        drifted = {
            "Amount": [float(i % 50) + 100.0 for i in range(200)],
            "Channel": ["web"] * 150 + ["mobile"] * 50,
        }
        report = DriftDetector().evaluate(baseline, drifted)
        self.assertTrue(report.drift_detected)
        self.assertIn("Amount", report.drifted_features)
        self.assertNotIn("Channel", report.drifted_features)
        self.assertGreater(report.drift_score, 0.2)


class TestSlidingWindowBuffer(unittest.TestCase):
    def test_sliding_window_capacity_and_trigger(self) -> None:
        triggers = []
        buf = SlidingWindowBuffer(
            window_size=5,
            trigger_interval=3,
            on_trigger=lambda b: triggers.append(len(b)),
        )
        for i in range(7):
            buf.append({"V1": float(i), "Amount": float(i * 10)})

        self.assertEqual(len(buf), 5)
        self.assertEqual(buf.total_observations, 7)
        self.assertEqual(triggers, [3, 5])
        cols = buf.get_window_columns()
        self.assertEqual(cols["V1"], [2.0, 3.0, 4.0, 5.0, 6.0])

    def test_load_baseline_from_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "sample.csv"
            csv_path.write_text("V1,Amount,Class\n1.0,10.5,0\n2.0,20.0,1\n", encoding="utf-8")
            buf = SlidingWindowBuffer()
            cols = buf.load_baseline_from_csv(csv_path, target_column="Class")
            self.assertEqual(list(cols.keys()), ["V1", "Amount"])
            self.assertEqual(cols["Amount"], [10.5, 20.0])

    def test_record_feature_vector_hook(self) -> None:
        buf = get_default_buffer()
        buf.clear()
        count = record_feature_vector({"Time": 1.0, "Amount": 42.0})
        self.assertEqual(count, 1)
        self.assertEqual(len(buf), 1)
        buf.clear()


if __name__ == "__main__":
    unittest.main()
