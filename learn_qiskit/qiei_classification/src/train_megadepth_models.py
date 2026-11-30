"""Train the planned LR/VQC feature-group comparison after feature extraction."""
from __future__ import annotations

import csv
import argparse
import json
import random
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from scipy.optimize import minimize

from megadepth_common import FEATURE_GROUPS, OUTPUT_DIR, SEED


def _metrics(y_true, y_pred, probability):
    try:
        auc = float(roc_auc_score(y_true, probability))
    except (ValueError, TypeError):
        auc = float("nan")
    return {
        "n_train": None, "n_validation": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": auc,
        "confusion_matrix_label_order_0_1": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def _load_data(input_dir=OUTPUT_DIR):
    feature_path = input_dir / "feature_matrices.npz"
    label_path = input_dir / "labels.npz"
    metadata_path = input_dir / "pair_index.csv"
    for path in (feature_path, label_path, metadata_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing extracted input {path}; run extract_megadepth_features.py first")
    matrices = np.load(feature_path, allow_pickle=False)
    labels_file = np.load(label_path, allow_pickle=False)
    labels = labels_file["labels"].astype(int)
    splits = labels_file["split"].astype(str)
    with metadata_path.open(newline="", encoding="utf-8") as f:
        metadata = list(csv.DictReader(f))
    if len(metadata) != len(labels) or len(splits) != len(labels):
        raise ValueError("Feature, label and pair-metadata row counts do not align")
    if not np.array_equal(labels, np.asarray([int(r["label"]) for r in metadata])):
        raise ValueError("labels.npz is not aligned with pair_index.csv")
    return matrices, labels, splits, metadata


def _fit_classical(X_train, y_train, X_eval, y_eval, model_dir):
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = StandardScaler()
    xtr = scaler.fit_transform(imputer.fit_transform(X_train))
    xev = scaler.transform(imputer.transform(X_eval))
    model = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED)
    start = time.perf_counter(); model.fit(xtr, y_train); train_s = time.perf_counter() - start
    start = time.perf_counter(); pred = model.predict(xev); probs = model.predict_proba(xev)[:, 1]; inference_s = time.perf_counter() - start
    result = _metrics(y_eval, pred, probs)
    result.update({"train_time_seconds": train_s, "inference_time_seconds": inference_s,
                   "inference_time_seconds_per_pair": inference_s / max(1, len(y_eval))})
    joblib.dump({"imputer": imputer, "scaler": scaler, "model": model}, model_dir / "logistic_regression.joblib")
    return result, pred, probs


def _fit_vqc(X_train, y_train, X_eval, y_eval, model_dir, *, maxiter=30, shots=256):
    try:
        from qiskit.circuit.library import efficient_su2
        from qiskit.primitives import StatevectorSampler
        from qiskit_machine_learning.algorithms import VQC
        from qiskit_machine_learning.circuit.library import raw_feature_vector
        from qiskit_machine_learning.utils import algorithm_globals
    except Exception as exc:
        raise RuntimeError("VQC training requires qiskit, qiskit-machine-learning, and qiskit-algorithms") from exc

    # Every learned transform is fit on training rows only. Select at most eight
    # features (the 3-qubit amplitude input dimension) after imputation/scaling.
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    standard = StandardScaler()
    xtr0 = standard.fit_transform(imputer.fit_transform(X_train))
    xev0 = standard.transform(imputer.transform(X_eval))
    selector = SelectKBest(score_func=f_classif, k=min(8, xtr0.shape[1]))
    xtr1 = selector.fit_transform(xtr0, y_train)
    xev1 = selector.transform(xev0)
    amplitude_scaler = MinMaxScaler(feature_range=(-1.0, 1.0))
    xtr2 = amplitude_scaler.fit_transform(xtr1)
    xev2 = amplitude_scaler.transform(xev1)

    def amplitude_rows(x):
        # Zero pad to eight amplitudes, then L2 normalize. All-zero rows map to
        # |000>, avoiding NaNs while retaining a valid normalized state.
        padded = np.zeros((len(x), 8), dtype=np.float64)
        padded[:, :x.shape[1]] = x
        norms = np.linalg.norm(padded, axis=1, keepdims=True)
        padded = np.divide(padded, norms, out=np.zeros_like(padded), where=norms > 1e-12)
        zero = norms[:, 0] <= 1e-12
        padded[zero, 0] = 1.0
        return padded

    xtr, xev = amplitude_rows(xtr2), amplitude_rows(xev2)
    np.random.seed(SEED); random.seed(SEED)
    algorithm_globals.random_seed = SEED
    feature_map = raw_feature_vector(8)
    ansatz = efficient_su2(3, reps=2, entanglement="linear")
    sampler = StatevectorSampler(default_shots=shots, seed=SEED)
    loss_trace = []
    def scipy_cobyla(fun, x0, jac=None, **kwargs):
        def tracked_objective(parameters):
            value = fun(parameters)
            loss_trace.append(float(np.asarray(value).reshape(-1)[0]))
            return value
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Method COBYLA does not use gradient information")
            return minimize(tracked_objective, x0, method="COBYLA",
                            options={"maxiter": maxiter, "rhobeg": 0.5})
    vqc = VQC(feature_map=feature_map, ansatz=ansatz, optimizer=scipy_cobyla,
              sampler=sampler, interpret=lambda value: value % 2, output_shape=2,
              callback=lambda weights, loss: loss_trace.append(float(loss)))
    start = time.perf_counter(); vqc.fit(xtr, y_train); train_s = time.perf_counter() - start
    start = time.perf_counter(); pred = np.asarray(vqc.predict(xev)).reshape(-1).astype(int)
    probs = np.asarray(vqc.predict_proba(xev))
    inference_s = time.perf_counter() - start
    positive = probs[:, 1] if probs.ndim == 2 and probs.shape[1] > 1 else pred.astype(float)
    result = _metrics(y_eval, pred, positive)
    result.update({"train_time_seconds": train_s, "inference_time_seconds": inference_s,
                   "inference_time_seconds_per_pair": inference_s / max(1, len(y_eval)),
                   "vqc_qubits": 3, "vqc_ansatz": "EfficientSU2 reps=2 linear",
                   "vqc_sampler_shots": shots, "vqc_optimizer": f"COBYLA maxiter={maxiter}",
                   "vqc_loss": "cross_entropy", "vqc_selected_feature_count": int(selector.get_support().sum())})
    model_path = model_dir / "vqc.dill"
    if hasattr(vqc, "to_dill"):
        vqc.to_dill(str(model_path))
    else:
        vqc.save(str(model_path))
    with (model_dir / "training_loss.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f); writer.writerow(["optimizer_callback", "training_loss"])
        writer.writerows(enumerate(loss_trace, start=1))
    joblib.dump({"imputer": imputer, "standard_scaler": standard,
                 "selector": selector, "amplitude_scaler": amplitude_scaler}, model_dir / "vqc_preprocessing.joblib")
    return result, pred, positive


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--allow-scene-overlap", action="store_true")
    parser.add_argument("--split-protocol", default="scene-disjoint development validation")
    args = parser.parse_args()
    result_dir = args.output_dir or (args.input_dir / "classification")
    np.random.seed(SEED); random.seed(SEED)
    result_dir.mkdir(parents=True, exist_ok=True)
    matrices, labels, splits, metadata = _load_data(args.input_dir)
    train_mask, eval_mask = splits == "train", splits == "validation"
    if not train_mask.any() or not eval_mask.any():
        raise ValueError("Both train and validation rows are required")
    shared_scenes = set(r["scene"] for i, r in enumerate(metadata) if train_mask[i]) & set(r["scene"] for i, r in enumerate(metadata) if eval_mask[i])
    if shared_scenes and not args.allow_scene_overlap:
        raise ValueError("Scene leakage detected; refusing to train/evaluate")
    train_images = {metadata[i][key].casefold() for i in np.flatnonzero(train_mask) for key in ("image_a", "image_b")}
    eval_images = {metadata[i][key].casefold() for i in np.flatnonzero(eval_mask) for key in ("image_a", "image_b")}
    shared_images = train_images & eval_images
    ytr, yev = labels[train_mask], labels[eval_mask]
    results = []
    for group_name, columns in FEATURE_GROUPS.items():
        X = matrices[group_name]
        if X.shape != (len(labels), len(columns)):
            raise ValueError(f"Unexpected matrix shape for {group_name}: {X.shape}")
        for classifier in ("LogisticRegression", "VQC"):
            model_dir = result_dir / "models" / group_name / classifier.lower()
            model_dir.mkdir(parents=True, exist_ok=True)
            print(f"Training {classifier} / {group_name}...")
            if classifier == "LogisticRegression":
                metrics, pred, probs = _fit_classical(X[train_mask], ytr, X[eval_mask], yev, model_dir)
            else:
                metrics, pred, probs = _fit_vqc(X[train_mask], ytr, X[eval_mask], yev, model_dir)
            metrics.update({"classifier": classifier, "feature_group": group_name,
                            "n_train": int(train_mask.sum()), "n_validation": int(eval_mask.sum()),
                            "feature_count": len(columns), "seed": SEED,
                            "split_protocol": args.split_protocol,
                            "shared_scene_count": len(shared_scenes), "shared_image_count": len(shared_images)})
            results.append(metrics)
            if "prediction_rows" not in locals():
                prediction_rows = []
            for row_idx, truth, label_hat, score in zip(np.flatnonzero(eval_mask), yev, pred, probs):
                pair = metadata[row_idx]
                prediction_rows.append({"pair_id": pair.get("pair_id", str(row_idx)),
                                        "image_a": pair["image_a"], "image_b": pair["image_b"],
                                        "scene": pair["scene"], "true_label": int(truth),
                                        "predicted_label": int(label_hat), "positive_score": float(score),
                                        "classifier": classifier, "feature_group": group_name})

    result_path = result_dir / "classification_metrics.csv"
    with result_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = list(dict.fromkeys(key for result in results for key in result))
        writer = csv.DictWriter(f, fieldnames=fieldnames); writer.writeheader(); writer.writerows(results)
    (result_dir / "classification_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    with (result_dir / "validation_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(prediction_rows[0])); writer.writeheader(); writer.writerows(prediction_rows)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, metric in zip(axes, ("accuracy", "f1", "roc_auc")):
        labels_plot = [f"{r['classifier']}\n{r['feature_group'].replace('_', ' ')}" for r in results]
        vals = [r[metric] for r in results]
        ax.bar(np.arange(len(vals)), vals, color=["#5276A7" if r["classifier"] == "LogisticRegression" else "#BD7654" for r in results])
        ax.set_xticks(np.arange(len(vals)), labels_plot, rotation=60, ha="right", fontsize=7)
        ax.set_ylim(0, 1.05); ax.set_title(metric.replace("_", " ")); ax.grid(axis="y", alpha=.25)
    fig.suptitle(f"MegaDepth pair classification: {args.split_protocol}")
    fig.tight_layout()
    fig.savefig(result_dir / "classification_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved metrics, validation predictions, and comparison plot under {result_dir}")


if __name__ == "__main__":
    main()
