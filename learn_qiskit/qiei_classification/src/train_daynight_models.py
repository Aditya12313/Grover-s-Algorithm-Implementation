"""Three-fold scene-disjoint LR, RBF-SVM, and optional VQC evaluation for DNIM."""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.feature_selection import RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.svm import SVC

from megadepth_common import FEATURE_GROUPS, SEED

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = PROJECT_ROOT / "outputs" / "daynight_classification" / "features"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "daynight_classification" / "results"
VQC_MAXITER = 30
VQC_SHOTS = 256


def metrics(y_true, y_pred, score):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, score)) if len(np.unique(y_true)) == 2 else None,
        "confusion_matrix_label_order_0_1": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def load_data():
    matrices = np.load(INPUT_DIR / "feature_matrices.npz", allow_pickle=False)
    label_archive = np.load(INPUT_DIR / "labels.npz", allow_pickle=False)
    y = label_archive["labels"].astype(int)
    partitions = label_archive["split"].astype(str)
    with (INPUT_DIR / "pair_index.csv").open(newline="", encoding="utf-8-sig") as f:
        metadata = list(csv.DictReader(f))
    if len(y) != len(metadata) or len(partitions) != len(metadata):
        raise ValueError("Feature, label, partition, and manifest row counts differ")
    if not np.array_equal(y, np.asarray([int(row["label"]) for row in metadata])):
        raise ValueError("Feature labels are misaligned with pair_index.csv")
    if not np.array_equal(partitions, np.asarray([row["partition"] for row in metadata])):
        raise ValueError("Stored fold assignments are misaligned with pair_index.csv")
    return matrices, y, partitions, metadata


def audit_fold(train_idx, test_idx, metadata):
    train_scenes = {metadata[i][k] for i in train_idx for k in ("sequence_a", "sequence_b")}
    test_scenes = {metadata[i][k] for i in test_idx for k in ("sequence_a", "sequence_b")}
    shared_scenes = train_scenes & test_scenes
    train_images = {metadata[i][k].casefold() for i in train_idx for k in ("image_a", "image_b")}
    test_images = {metadata[i][k].casefold() for i in test_idx for k in ("image_a", "image_b")}
    shared_images = train_images & test_images
    if shared_scenes or shared_images:
        raise ValueError(f"Fold leakage: shared scenes={shared_scenes}, shared images={len(shared_images)}")
    return train_scenes, test_scenes


def train_classical(kind, X_train, y_train, X_test, y_test):
    if kind == "LogisticRegression":
        model = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=3000, random_state=SEED),
        )
    else:
        model = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced"),
        )
    start = time.perf_counter()
    model.fit(X_train, y_train)
    train_seconds = time.perf_counter() - start
    start = time.perf_counter()
    prediction = model.predict(X_test)
    score = (model.predict_proba(X_test)[:, 1] if kind == "LogisticRegression"
             else model.decision_function(X_test))
    infer_seconds = time.perf_counter() - start
    result = metrics(y_test, prediction, score)
    result.update({"train_time_seconds": train_seconds,
                   "inference_time_seconds": infer_seconds,
                   "inference_time_seconds_per_pair": infer_seconds / max(1, len(y_test))})
    return result, prediction, score, model


def amplitude_rows(x):
    padded = np.zeros((len(x), 8), dtype=np.float64)
    padded[:, :x.shape[1]] = x
    norms = np.linalg.norm(padded, axis=1, keepdims=True)
    padded = np.divide(padded, norms, out=np.zeros_like(padded), where=norms > 1e-12)
    zero = norms[:, 0] <= 1e-12
    padded[zero, 0] = 1.0
    return padded


def train_vqc(X_train, y_train, X_test, y_test, seed):
    from qiskit.circuit.library import efficient_su2
    from qiskit.primitives import StatevectorSampler
    from qiskit_machine_learning.algorithms import VQC
    from qiskit_machine_learning.circuit.library import raw_feature_vector
    from qiskit_machine_learning.utils import algorithm_globals

    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    standard = StandardScaler()
    train0 = standard.fit_transform(imputer.fit_transform(X_train))
    test0 = standard.transform(imputer.transform(X_test))
    feature_count = min(8, train0.shape[1])
    if train0.shape[1] == 1:
        selected = np.asarray([0])
    else:
        estimators = [
            RandomForestClassifier(n_estimators=120, class_weight="balanced", random_state=seed),
            LogisticRegression(class_weight="balanced", max_iter=3000, random_state=seed),
            LinearSVC(class_weight="balanced", random_state=seed, max_iter=10000),
        ]
        rankings = []
        for estimator in estimators:
            selector = RFE(estimator=estimator, n_features_to_select=feature_count, step=1)
            selector.fit(train0, y_train)
            rankings.append(selector.ranking_)
        rank_sum = np.sum(np.vstack(rankings), axis=0)
        selected = np.argsort(rank_sum, kind="stable")[:feature_count]
    train1, test1 = train0[:, selected], test0[:, selected]
    amplitude_scaler = MinMaxScaler(feature_range=(-1.0, 1.0))
    train2 = amplitude_scaler.fit_transform(train1)
    test2 = amplitude_scaler.transform(test1)
    train_x, test_x = amplitude_rows(train2), amplitude_rows(test2)

    np.random.seed(seed)
    random.seed(seed)
    algorithm_globals.random_seed = seed
    loss_trace = []

    def cobyla(fun, x0, jac=None, **kwargs):
        def tracked(parameters):
            value = fun(parameters)
            loss_trace.append(float(np.asarray(value).reshape(-1)[0]))
            return value
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Method COBYLA does not use gradient information")
            return minimize(tracked, x0, method="COBYLA",
                            options={"maxiter": VQC_MAXITER, "rhobeg": 0.5})

    model = VQC(
        feature_map=raw_feature_vector(8),
        ansatz=efficient_su2(3, reps=2, entanglement="linear"),
        sampler=StatevectorSampler(default_shots=VQC_SHOTS, seed=seed),
        optimizer=cobyla, interpret=lambda value: value % 2, output_shape=2,
    )
    start = time.perf_counter()
    model.fit(train_x, y_train)
    train_seconds = time.perf_counter() - start
    start = time.perf_counter()
    prediction = np.asarray(model.predict(test_x)).reshape(-1).astype(int)
    probabilities = np.asarray(model.predict_proba(test_x))
    score = probabilities[:, 1] if probabilities.ndim == 2 and probabilities.shape[1] > 1 else prediction.astype(float)
    infer_seconds = time.perf_counter() - start
    result = metrics(y_test, prediction, score)
    result.update({
        "train_time_seconds": train_seconds,
        "inference_time_seconds": infer_seconds,
        "inference_time_seconds_per_pair": infer_seconds / max(1, len(y_test)),
        "qubits": 3, "encoding": "8-amplitude raw feature vector",
        "ansatz": "EfficientSU2 reps=2, linear entanglement",
        "optimizer": f"COBYLA maxiter={VQC_MAXITER}, rhobeg=0.5",
        "shots": VQC_SHOTS, "seed": seed,
        "selected_features": int(len(selected)),
    })
    return result, prediction, score, model, loss_trace, {
        "imputer": imputer, "standard_scaler": standard,
        "selector": selector, "amplitude_scaler": amplitude_scaler,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-vqc", action="store_true",
                        help="Also train 9 VQCs (3 feature groups x 3 scene-disjoint folds).")
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    matrices, labels, partitions, metadata = load_data()
    fold_names = sorted(np.unique(partitions))
    if fold_names != ["fold_1", "fold_2", "fold_3"]:
        raise ValueError(f"Expected three folds, got {fold_names}")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Both labels must be present")
    classifier_names = ["LogisticRegression", "RBF-SVM"]
    if args.include_vqc:
        classifier_names.append("VQC")
    all_results, prediction_rows = [], []
    for fold_index, test_fold in enumerate(fold_names):
        test_idx = np.flatnonzero(partitions == test_fold)
        train_idx = np.flatnonzero(partitions != test_fold)
        train_scenes, test_scenes = audit_fold(train_idx, test_idx, metadata)
        y_train, y_test = labels[train_idx], labels[test_idx]
        if set(np.unique(y_train)) != {0, 1} or set(np.unique(y_test)) != {0, 1}:
            raise ValueError(f"Both classes are required in train and {test_fold}")
        print(f"{test_fold}: train={len(train_idx)}, test={len(test_idx)}, "
              f"train scenes={len(train_scenes)}, held-out scenes={len(test_scenes)}", flush=True)
        for group_name, columns in FEATURE_GROUPS.items():
            X = np.asarray(matrices[group_name], dtype=np.float64)
            if X.shape != (len(labels), len(columns)):
                raise ValueError(f"Unexpected {group_name} matrix shape {X.shape}")
            for classifier in classifier_names:
                model_dir = OUTPUT_DIR / "models" / test_fold / group_name / classifier.lower()
                model_dir.mkdir(parents=True, exist_ok=True)
                print(f"  Fitting {classifier}/{group_name} ...", flush=True)
                if classifier == "VQC":
                    result, pred, score, model, loss, preprocess = train_vqc(
                        X[train_idx], y_train, X[test_idx], y_test, SEED + fold_index
                    )
                    if hasattr(model, "to_dill"):
                        model.to_dill(str(model_dir / "vqc.dill"))
                    else:
                        model.save(str(model_dir / "vqc.dill"))
                    joblib.dump(preprocess, model_dir / "preprocessing.joblib")
                    with (model_dir / "training_loss.csv").open("w", newline="", encoding="utf-8") as f:
                        writer = csv.writer(f)
                        writer.writerow(["optimizer_callback", "training_loss"])
                        writer.writerows(enumerate(loss, start=1))
                else:
                    result, pred, score, model = train_classical(
                        classifier, X[train_idx], y_train, X[test_idx], y_test
                    )
                    joblib.dump(model, model_dir / "pipeline.joblib")
                row = {
                    "fold": test_fold, "classifier": classifier,
                    "feature_group": group_name,
                    "n_train": len(train_idx), "n_test": len(test_idx),
                    "n_train_scenes": len(train_scenes), "n_test_scenes": len(test_scenes),
                    "shared_scene_count": 0, "shared_image_count": 0,
                    **result,
                }
                all_results.append(row)
                for idx, truth, guess, confidence in zip(test_idx, y_test, pred, score):
                    pair = metadata[idx]
                    prediction_rows.append({
                        "pair_id": pair["pair_id"], "fold": test_fold,
                        "image_a": pair["image_a"], "image_b": pair["image_b"],
                        "sequence_a": pair["sequence_a"], "sequence_b": pair["sequence_b"],
                        "true_label": int(truth), "predicted_label": int(guess),
                        "positive_score": float(confidence),
                        "classifier": classifier, "feature_group": group_name,
                    })
                write_outputs(all_results, prediction_rows)
                print(f"    accuracy={result['accuracy']:.4f}, ROC-AUC={result['roc_auc']:.4f}", flush=True)
    write_outputs(all_results, prediction_rows)
    summary = summarize(all_results)
    (OUTPUT_DIR / "summary.json").write_text(json.dumps({
        "dataset": "DNIM / day_and_night_dataset",
        "manifest": str(PROJECT_ROOT / "outputs" / "daynight_classification" / "pairs.csv"),
        "fold_protocol": "3-fold sequence-disjoint; test pairs use held-out scenes only; negative pairs stay within their fold",
        "positive_pair_rule": "same sequence, filename timestamps at least 6 hours apart",
        "negative_pair_rule": "different sequences within the same fold",
        "vqc_included": args.include_vqc,
        "results_mean_std_over_folds": summary,
        "interpretation_limit": "DNIM scene-pair classification is not Aachen Day-Night visual localization or a direct RIPE benchmark reproduction.",
    }, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved results under {OUTPUT_DIR}", flush=True)


def write_outputs(results, predictions):
    if results:
        with (OUTPUT_DIR / "fold_metrics.csv").open("w", newline="", encoding="utf-8") as f:
            fields = list(dict.fromkeys(key for row in results for key in row))
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(results)
        with (OUTPUT_DIR / "fold_metrics.json").open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
    if predictions:
        with (OUTPUT_DIR / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(predictions[0]))
            writer.writeheader()
            writer.writerows(predictions)


def summarize(results):
    grouped = {}
    metric_names = ("accuracy", "precision", "recall", "f1", "roc_auc",
                    "train_time_seconds", "inference_time_seconds_per_pair")
    for classifier in sorted({r["classifier"] for r in results}):
        for feature_group in sorted({r["feature_group"] for r in results}):
            rows = [r for r in results if r["classifier"] == classifier and r["feature_group"] == feature_group]
            if not rows:
                continue
            grouped[f"{classifier}|{feature_group}"] = {
                metric: {
                    "mean": float(np.mean([r[metric] for r in rows])),
                    "std": float(np.std([r[metric] for r in rows])),
                } for metric in metric_names
            }
            grouped[f"{classifier}|{feature_group}"]["folds"] = [
                {"fold": r["fold"], "confusion_matrix": r["confusion_matrix_label_order_0_1"]}
                for r in rows
            ]
    return grouped


if __name__ == "__main__":
    main()
