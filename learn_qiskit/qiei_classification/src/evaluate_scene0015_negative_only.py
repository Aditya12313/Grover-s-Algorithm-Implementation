"""Apply saved scene-0022 classifiers to verified scene-0015 negatives only.

This is a negative-only, cross-scene diagnostic. It reports specificity / false
positive rate; it cannot report balanced accuracy or ROC-AUC because scene 0015
has no positive rows in the available LoFTR metadata.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import joblib
import numpy as np

from megadepth_common import FEATURE_GROUPS, PROJECT_ROOT


FEATURE_DIR = PROJECT_ROOT / "outputs" / "megadepth1500_scene0015_negative_diagnostic" / "features"
MODEL_ROOT = PROJECT_ROOT / "outputs" / "megadepth1500_experiment" / "results" / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "megadepth1500_scene0015_negative_diagnostic" / "results"


def _read_features():
    matrix_path = FEATURE_DIR / "feature_matrices.npz"
    labels_path = FEATURE_DIR / "labels.npz"
    index_path = FEATURE_DIR / "pair_index.csv"
    for path in (matrix_path, labels_path, index_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}; run extract_megadepth_features.py with the scene-0015 manifest first.")
    matrices = np.load(matrix_path, allow_pickle=False)
    label_data = np.load(labels_path, allow_pickle=False)
    labels = label_data["labels"].astype(int)
    with index_path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(labels) or not len(rows):
        raise ValueError("Feature matrices, labels, and pair index do not align or are empty.")
    if set(labels.tolist()) != {0} or any(r.get("scene") != "0015" for r in rows):
        raise ValueError("This diagnostic accepts only known label-0 pairs from scene 0015.")
    if any(int(r["label"]) != 0 for r in rows):
        raise ValueError("Pair-index labels disagree with the negative-only diagnostic protocol.")
    return matrices, labels, rows


def _predict_lr(group: str, X: np.ndarray):
    path = MODEL_ROOT / group / "logisticregression" / "logistic_regression.joblib"
    if not path.is_file():
        raise FileNotFoundError(f"Saved LR checkpoint is missing: {path}")
    bundle = joblib.load(path)
    x = bundle["scaler"].transform(bundle["imputer"].transform(X))
    model = bundle["model"]
    pred = np.asarray(model.predict(x)).reshape(-1).astype(int)
    scores = np.asarray(model.predict_proba(x))[:, 1]
    return pred, scores


def _predict_vqc(group: str, X: np.ndarray):
    try:
        from qiskit_machine_learning.algorithms import VQC
    except Exception as exc:
        raise RuntimeError("Loading the saved VQC requires qiskit-machine-learning.") from exc
    model_dir = MODEL_ROOT / group / "vqc"
    model_path = model_dir / "vqc.dill"
    prep_path = model_dir / "vqc_preprocessing.joblib"
    if not model_path.is_file() or not prep_path.is_file():
        raise FileNotFoundError(f"Saved VQC model/preprocessor is missing under {model_dir}")
    prep = joblib.load(prep_path)
    x = prep["imputer"].transform(X)
    x = prep["standard_scaler"].transform(x)
    x = prep["selector"].transform(x)
    x = prep["amplitude_scaler"].transform(x)
    padded = np.zeros((len(x), 8), dtype=np.float64)
    padded[:, :x.shape[1]] = x
    norms = np.linalg.norm(padded, axis=1, keepdims=True)
    padded = np.divide(padded, norms, out=np.zeros_like(padded), where=norms > 1e-12)
    zeros = norms[:, 0] <= 1e-12
    padded[zeros, 0] = 1.0
    model = VQC.from_dill(str(model_path))
    pred = np.asarray(model.predict(padded)).reshape(-1).astype(int)
    proba = np.asarray(model.predict_proba(padded))
    scores = proba[:, 1] if proba.ndim == 2 and proba.shape[1] > 1 else pred.astype(float)
    return pred, scores


def main():
    matrices, y_true, rows = _read_features()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summaries, prediction_rows = [], []

    for group, columns in FEATURE_GROUPS.items():
        X = matrices[group]
        if X.shape != (len(y_true), len(columns)):
            raise ValueError(f"Unexpected {group} matrix shape: {X.shape}")
        for classifier, predict in (("LogisticRegression", _predict_lr), ("VQC", _predict_vqc)):
            started = time.perf_counter()
            pred, score = predict(group, X)
            elapsed = time.perf_counter() - started
            tn = int(np.count_nonzero(pred == 0))
            fp = int(np.count_nonzero(pred == 1))
            n = int(len(y_true))
            summaries.append({
                "classifier": classifier,
                "feature_group": group,
                "n_known_negative_pairs": n,
                "predicted_negative": tn,
                "false_positives": fp,
                "negative_rejection_rate_specificity": tn / n,
                "false_positive_rate": fp / n,
                "roc_auc": None,
                "inference_seconds_total": elapsed,
                "inference_seconds_per_pair": elapsed / n,
                "note": "Negative-only scene-disjoint diagnostic; positive-class metrics and ROC-AUC are undefined.",
            })
            for row, label_hat, positive_score in zip(rows, pred, score):
                prediction_rows.append({
                    "image_a": row["image_a"], "image_b": row["image_b"],
                    "scene": row["scene"], "overlap": row["overlap"],
                    "true_label": 0, "predicted_label": int(label_hat),
                    "positive_class_score": float(positive_score),
                    "classifier": classifier, "feature_group": group,
                })
            print(f"{classifier:18s} {group:24s}: {tn}/{n} negatives rejected; FPR={fp/n:.4f}")

    with (OUTPUT_DIR / "negative_only_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
        writer.writeheader(); writer.writerows(summaries)
    with (OUTPUT_DIR / "negative_only_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(prediction_rows[0]))
        writer.writeheader(); writer.writerows(prediction_rows)

    report = {
        "experiment": "MegaDepth-1500 scene 0015 negative-only cross-scene inference diagnostic",
        "training_source": "Previously fitted models trained using scene 0022 pairs only; no 0015 pairs were used for model fitting or preprocessing.",
        "evaluation_pairs": n,
        "evaluation_labels": {"negative": n, "positive": 0},
        "metrics_csv": str((OUTPUT_DIR / "negative_only_metrics.csv").resolve()),
        "predictions_csv": str((OUTPUT_DIR / "negative_only_predictions.csv").resolve()),
        "interpretation_limit": "Reports only the rate at which known low-overlap scene-0015 pairs are rejected. It cannot establish binary classification performance, positive recall, ROC-AUC, or generalization across both classes.",
        "results": summaries,
    }
    (OUTPUT_DIR / "negative_only_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved negative-only diagnostic under {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
