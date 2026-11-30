import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from megadepth_common import aggregate_qiei, qiei_for_offset, validate_plan  # noqa: E402
from train_megadepth_models import _fit_classical, _fit_vqc  # noqa: E402


class MegaDepthCommonTests(unittest.TestCase):
    def test_plan_semantics_without_local_image_requirement(self):
        report = validate_plan(check_images=False)
        self.assertTrue(report["plan_valid"], report["errors"])
        self.assertEqual(report["manifest_rows"], 800)
        self.assertEqual(report["unique_required_images"], 1551)
        self.assertEqual(report["split_class_counts"], {
            "train": {"0": 300, "1": 300},
            "validation": {"0": 100, "1": 100},
        })
        self.assertEqual(report["shared_train_validation_scenes"], [])

    def test_qiei_produces_normalized_probability_spectrum(self):
        offset = np.zeros((16, 2), dtype=float)
        offset[:, 0] = np.linspace(0.1, 1.0, 16)
        spectrum, entropy = qiei_for_offset(offset)
        self.assertEqual(spectrum.shape, (16,))
        self.assertTrue(np.isfinite(spectrum).all())
        self.assertTrue(np.all(spectrum >= 0))
        self.assertAlmostEqual(float(spectrum.sum()), 1.0, places=10)
        self.assertTrue(0 <= entropy <= 4)

    def test_pair_aggregation_handles_empty_and_nonempty_matches(self):
        empty = aggregate_qiei(([], []), ([], []))
        self.assertTrue(all(np.isnan(v) for v in empty.values()))
        identity = np.ones(16, dtype=float) / 16
        result = aggregate_qiei(([identity, identity], [identity, identity]), ([1.0, 1.0], [1.0, 1.0]))
        self.assertEqual(set(result), {
            "qiei_fidelity_mean", "qiei_fidelity_median", "qiei_fidelity_std",
            "qiei_fidelity_p10", "qiei_fidelity_p90", "qiei_entropy_delta_mean",
            "qiei_normalized_match_entropy",
        })
        self.assertAlmostEqual(result["qiei_fidelity_mean"], 1.0)
        self.assertAlmostEqual(result["qiei_entropy_delta_mean"], 0.0)
        self.assertAlmostEqual(result["qiei_normalized_match_entropy"], 1.0)

    def test_qiei_rejects_invalid_offset_shapes(self):
        with self.assertRaises(ValueError):
            qiei_for_offset(np.zeros((8, 2)))

    def test_classical_training_and_inference_on_synthetic_rows(self):
        rng = np.random.default_rng(2026)
        X = rng.normal(size=(16, 4))
        y = np.asarray([0, 1] * 8)
        X[0, 0] = np.nan
        with tempfile.TemporaryDirectory() as tmp:
            result, pred, scores = _fit_classical(X[:12], y[:12], X[12:], y[12:], Path(tmp))
            self.assertEqual(result["n_validation"], 4)
            self.assertTrue(np.isfinite(result["accuracy"]))
            self.assertEqual(len(pred), 4)
            self.assertEqual(len(scores), 4)
            self.assertTrue((Path(tmp) / "logistic_regression.joblib").is_file())

    def test_vqc_fit_predict_and_save_on_synthetic_rows(self):
        try:
            import qiskit  # noqa: F401
        except ImportError:
            self.skipTest("Qiskit is not installed in this Python environment")
        rng = np.random.default_rng(2026)
        X = rng.normal(size=(12, 4))
        y = np.asarray([0, 1] * 6)
        with tempfile.TemporaryDirectory() as tmp:
            result, pred, scores = _fit_vqc(X[:8], y[:8], X[8:], y[8:], Path(tmp), maxiter=20, shots=32)
            self.assertEqual(result["n_validation"], 4)
            self.assertTrue(np.isfinite(result["accuracy"]))
            self.assertEqual(len(pred), 4)
            self.assertEqual(len(scores), 4)
            self.assertTrue((Path(tmp) / "vqc.dill").is_file())
            self.assertGreater((Path(tmp) / "training_loss.csv").stat().st_size, 40)


if __name__ == "__main__":
    unittest.main()
