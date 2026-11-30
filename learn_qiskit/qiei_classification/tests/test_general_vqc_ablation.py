import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from general_vqc_ablation import load_feature_dataset, run_general_vqc_ablation  # noqa: E402


class GenericVQCLoaderTests(unittest.TestCase):
    def test_npz_schema_loader_uses_aligned_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            groups = {"conventional_only": ["c0", "c1"], "qiei_only": ["q0"],
                      "conventional_plus_qiei": ["c0", "c1", "q0"]}
            (root / "feature_schema.json").write_text(json.dumps({"feature_groups": groups}), encoding="utf-8")
            np.savez(root / "feature_matrices.npz", conventional_only=np.ones((4, 2)),
                     qiei_only=np.ones((4, 1)), conventional_plus_qiei=np.ones((4, 3)))
            np.savez(root / "labels.npz", labels=np.asarray([0, 1, 0, 1]),
                     split=np.asarray(["train", "train", "validation", "validation"]))
            with (root / "pair_index.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["image_a", "image_b", "label", "scene"])
                w.writeheader()
                for i, label in enumerate([0, 1, 0, 1]):
                    w.writerow({"image_a": f"a{i}.jpg", "image_b": f"b{i}.jpg", "label": label, "scene": "s1"})
            X, y, splits, metadata, loaded_groups = load_feature_dataset({"input_format": "npz", "input_dir": root})
            self.assertEqual(X["qiei_only"].shape, (4, 1))
            np.testing.assert_array_equal(y, [0, 1, 0, 1])
            self.assertEqual(int((splits == "validation").sum()), 2)
            self.assertEqual(list(loaded_groups), list(groups))

    def test_csv_loader_joins_pairs_without_relying_on_row_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path, features_path = root / "pairs.csv", root / "features.csv"
            manifest = [
                {"image_a": "scene/a.jpg", "image_b": "scene/b.jpg", "label": "0", "partition": "train"},
                {"image_a": "scene/c.jpg", "image_b": "scene/d.jpg", "label": "1", "partition": "validation"},
            ]
            features = [
                {"image_a": "scene/d.jpg", "image_b": "scene/c.jpg", "label": "1", "f0": "0.9", "q0": "0.2"},
                {"image_a": "scene/b.jpg", "image_b": "scene/a.jpg", "label": "0", "f0": "0.1", "q0": "0.8"},
            ]
            for path, rows, fields in ((manifest_path, manifest, list(manifest[0])),
                                       (features_path, features, list(features[0]))):
                with path.open("w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
            groups = {"conventional_only": ["f0"], "qiei_only": ["q0"],
                      "conventional_plus_qiei": ["f0", "q0"]}
            X, y, splits, _, _ = load_feature_dataset({
                "input_format": "csv", "manifest_path": manifest_path, "feature_path": features_path,
                "pair_root": root, "feature_groups": groups, "split_column": "partition",
            })
            np.testing.assert_array_equal(y, [0, 1])
            np.testing.assert_allclose(X["conventional_only"].ravel(), [0.1, 0.9])
            np.testing.assert_array_equal(splits, ["train", "validation"])

    def test_general_vqc_runner_saves_outputs_on_synthetic_rows(self):
        try:
            import qiskit  # noqa: F401
        except ImportError:
            self.skipTest("Qiskit is unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path, features_path = root / "pairs.csv", root / "features.csv"
            manifest, features = [], []
            rng = np.random.default_rng(2026)
            for i in range(12):
                label = i % 2
                partition = "train" if i < 8 else "validation"
                a, b = f"a{i}.jpg", f"b{i}.jpg"
                manifest.append({"image_a": a, "image_b": b, "label": str(label),
                                 "partition": partition, "scene": f"s{i}"})
                f0, f1, q0 = rng.normal(size=3)
                features.append({"image_a": a, "image_b": b, "label": str(label),
                                 "f0": str(f0), "f1": str(f1), "q0": str(q0)})
            for path, rows in ((manifest_path, manifest), (features_path, features)):
                with path.open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
            output = root / "results"
            groups = {"conventional_only": ["f0", "f1"], "qiei_only": ["q0"],
                      "conventional_plus_qiei": ["f0", "f1", "q0"]}
            results = run_general_vqc_ablation({
                "input_format": "csv", "manifest_path": str(manifest_path),
                "feature_path": str(features_path), "pair_root": str(root),
                "feature_groups": groups, "split_column": "partition", "train_split": "train",
                "evaluation_split": "validation", "group_column": "scene", "output_dir": str(output),
                "seed": 2026, "shots": 16, "cobyla_maxiter": 20,
            })
            self.assertEqual(len(results), 3)
            self.assertTrue((output / "metrics.json").is_file())
            self.assertTrue((output / "comparison.png").is_file())
            for group in groups:
                self.assertTrue((output / group / "vqc.dill").is_file())


if __name__ == "__main__":
    unittest.main()
