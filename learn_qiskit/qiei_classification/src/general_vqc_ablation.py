"""Dataset-agnostic three-way VQC ablation over already extracted pair features.

Supports row-aligned NPZ feature matrices (as produced by the MegaDepth
extractor) and manifest + pair-feature CSV inputs (such as HPatches).
"""
from __future__ import annotations

import csv
import json
import os
import random
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import LinearSVC


def _read_csv(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _norm_path(value, root: Path):
    path = Path(str(value).replace("\\", "/"))
    if not path.is_absolute():
        path = root / path
    return os.path.normcase(os.path.abspath(path))


def _pair_key(row, root: Path, *, use_pair_id=False):
    if use_pair_id and row.get("pair_id") not in (None, ""):
        return ("id", str(row["pair_id"]))
    a, b = sorted((_norm_path(row["image_a"], root), _norm_path(row["image_b"], root)))
    return ("pair", a, b)


def load_feature_dataset(config: dict):
    """Load features, labels, split values, and metadata without feature leakage."""
    input_format = config["input_format"].lower()
    if input_format == "npz":
        base = Path(config["input_dir"]).resolve()
        with (base / config.get("schema_file", "feature_schema.json")).open(encoding="utf-8") as f:
            schema = json.load(f)
        matrices = np.load(base / config.get("matrix_file", "feature_matrices.npz"), allow_pickle=False)
        label_data = np.load(base / config.get("labels_file", "labels.npz"), allow_pickle=False)
        metadata = _read_csv(base / config.get("metadata_file", "pair_index.csv"))
        labels = label_data["labels"].astype(np.int64)
        split_values = label_data["split"].astype(str)
        groups = config.get("feature_groups") or schema["feature_groups"]
        X_groups = {name: np.asarray(matrices[name], dtype=np.float64) for name in groups}
        if len(metadata) != len(labels) or len(split_values) != len(labels):
            raise ValueError("NPZ rows, labels, splits and pair metadata do not align")
        if "label" in metadata[0] and not np.array_equal(labels, np.asarray([int(r["label"]) for r in metadata])):
            raise ValueError("labels.npz disagrees with pair_index.csv")
    elif input_format == "csv":
        root = Path(config.get("pair_root", ".")).resolve()
        manifest = _read_csv(Path(config["manifest_path"]).resolve())
        features = _read_csv(Path(config["feature_path"]).resolve())
        label_col = config.get("label_column", "label")
        split_col = config.get("split_column", "split")
        groups = config["feature_groups"]
        use_pair_id = (bool(manifest) and bool(features) and
                       all(r.get("pair_id") not in (None, "") for r in manifest) and
                       all(r.get("pair_id") not in (None, "") for r in features if r.get("image_a") and r.get("image_b")))
        feature_map = {}
        for row in features:
            if not row.get("image_a") or not row.get("image_b"):
                continue  # ignore non-data explanatory rows appended to some exports
            key = _pair_key(row, root, use_pair_id=use_pair_id)
            if key in feature_map:
                raise ValueError(f"Duplicate pair feature row: {key}")
            feature_map[key] = row
        joined = []
        for row in manifest:
            key = _pair_key(row, root, use_pair_id=use_pair_id)
            if key not in feature_map:
                raise ValueError(f"Manifest pair lacks features: {key}")
            feature_row = feature_map[key]
            if feature_row.get(label_col) not in (None, "") and int(feature_row[label_col]) != int(row[label_col]):
                raise ValueError(f"Feature/manifest label mismatch for {key}")
            joined.append((row, feature_row))
        extra = set(feature_map) - {_pair_key(row, root, use_pair_id=use_pair_id) for row in manifest}
        if extra:
            warnings.warn(f"Ignoring {len(extra)} feature rows absent from the selected manifest")
        labels = np.asarray([int(row[label_col]) for row, _ in joined], dtype=np.int64)
        split_values = np.asarray([row[split_col] for row, _ in joined], dtype=str)
        metadata = [dict(row) for row, _ in joined]
        X_groups = {}
        for name, columns in groups.items():
            missing_cols = set(columns) - set(features[0])
            if missing_cols:
                raise ValueError(f"Feature group {name} names missing columns: {sorted(missing_cols)}")
            X_groups[name] = np.asarray([
                [float(feature_row[col]) if feature_row.get(col) not in (None, "") else np.nan
                 for col in columns]
                for _, feature_row in joined
            ], dtype=np.float64)
    else:
        raise ValueError("input_format must be 'npz' or 'csv'")

    if not X_groups or len(labels) == 0:
        raise ValueError("No feature groups or rows were loaded")
    if not set(np.unique(labels)).issubset({0, 1}) or len(np.unique(labels)) != 2:
        raise ValueError("This cell requires both binary labels 0 and 1")
    for name, X in X_groups.items():
        if X.ndim != 2 or X.shape[0] != len(labels):
            raise ValueError(f"Feature matrix {name} is not aligned with labels: {X.shape}")
    return X_groups, labels, split_values, metadata, groups


def _select_features(X_train, y_train, columns, count, seed):
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = StandardScaler()
    X = scaler.fit_transform(imputer.fit_transform(X_train))
    if X.shape[1] == 1:
        return np.asarray([0]), imputer, scaler, {columns[0]: 1}
    k = min(count, X.shape[1])
    estimators = [
        RandomForestClassifier(n_estimators=120, class_weight="balanced", random_state=seed),
        LogisticRegression(class_weight="balanced", max_iter=3000, random_state=seed),
        LinearSVC(class_weight="balanced", random_state=seed, max_iter=10000),
    ]
    rankings = []
    for estimator in estimators:
        selector = RFE(estimator=estimator, n_features_to_select=k, step=1)
        selector.fit(X, y_train)
        rankings.append(selector.ranking_)
    rank_sum = np.sum(np.vstack(rankings), axis=0)
    selected = np.argsort(rank_sum, kind="stable")[:k]
    return selected, imputer, scaler, {columns[i]: int(rank_sum[i]) for i in selected}


def _amplitude_encode(X_train, X_eval):
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = MinMaxScaler().fit(imputer.fit_transform(X_train))
    x_train = scaler.transform(imputer.transform(X_train))
    x_eval = scaler.transform(imputer.transform(X_eval))

    def normalize(x):
        if x.shape[1] > 8:
            raise ValueError("The configured 3-qubit amplitude circuit supports up to 8 features")
        padded = np.pad(x, ((0, 0), (0, 8 - x.shape[1])))
        norms = np.linalg.norm(padded, axis=1, keepdims=True)
        zero = norms[:, 0] <= 1e-12
        norms[zero] = 1.0
        padded /= norms
        padded[zero] = 0.0
        padded[zero, 0] = 1.0
        return padded
    return normalize(x_train), normalize(x_eval), imputer, scaler


def _classification_metrics(y, pred, score):
    try:
        auc = float(roc_auc_score(y, score))
    except ValueError:
        auc = float("nan")
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": auc,
        "confusion_matrix_label_order_0_1": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def run_general_vqc_ablation(config: dict):
    """Fit conventional/QIEI/combined VQCs and save reproducible results."""
    try:
        from qiskit.circuit.library import efficient_su2
        from qiskit.primitives import StatevectorSampler
        from qiskit_machine_learning.algorithms import VQC
        from qiskit_machine_learning.circuit.library import raw_feature_vector
        from qiskit_machine_learning.utils import algorithm_globals
    except Exception as exc:
        raise RuntimeError("Install Qiskit, qiskit-machine-learning and SciPy in the active notebook environment") from exc

    seed = int(config.get("seed", 2026))
    n_qubits = int(config.get("n_qubits", 3))
    feature_count = int(config.get("selected_feature_count", 8))
    ansatz_reps = int(config.get("ansatz_reps", 2))
    shots = int(config.get("shots", 256))
    maxiter = int(config.get("cobyla_maxiter", 30))
    rhobeg = float(config.get("cobyla_rhobeg", 0.5))
    if n_qubits != 3 or feature_count > 2 ** n_qubits:
        raise ValueError("This implementation currently uses 3 qubits and at most 8 amplitude features")

    X_groups, labels, split_values, metadata, groups = load_feature_dataset(config)
    train_mask = split_values == str(config["train_split"])
    eval_mask = split_values == str(config["evaluation_split"])
    if not train_mask.any() or not eval_mask.any():
        raise ValueError(f"Requested splits absent: train={config['train_split']!r}, eval={config['evaluation_split']!r}")
    y_train, y_eval = labels[train_mask], labels[eval_mask]
    if set(np.unique(y_train)) != {0, 1} or set(np.unique(y_eval)) != {0, 1}:
        raise ValueError("Both labels 0 and 1 must occur in the selected training and evaluation partitions")

    # Audit potential group/image overlap for reporting only; these fields are
    # excluded from every feature matrix and transformation.
    group_col = config.get("group_column")
    shared_groups = set()
    if group_col and metadata and group_col in metadata[0]:
        shared_groups = {metadata[i][group_col] for i in np.flatnonzero(train_mask)} & {
            metadata[i][group_col] for i in np.flatnonzero(eval_mask)}
    image_root = Path(config.get("pair_root", ".")).resolve()
    train_images = { _norm_path(metadata[i][col], image_root) for i in np.flatnonzero(train_mask)
                     for col in ("image_a", "image_b") if col in metadata[i] }
    eval_images = { _norm_path(metadata[i][col], image_root) for i in np.flatnonzero(eval_mask)
                    for col in ("image_a", "image_b") if col in metadata[i] }
    shared_images = train_images & eval_images
    if config.get("require_group_disjoint", False) and shared_groups:
        raise ValueError(f"Group leakage detected across partitions: {sorted(shared_groups)}")

    output_dir = Path(config["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    results, predictions = [], []
    for group_name, columns in groups.items():
        if group_name not in X_groups:
            raise ValueError(f"Configured feature group absent from data: {group_name}")
        X = X_groups[group_name]
        Xtr_raw, Xev_raw = X[train_mask], X[eval_mask]
        selected, selection_imputer, selection_scaler, rank_sums = _select_features(
            Xtr_raw, y_train, columns, feature_count, seed)
        Xtr, Xev, amp_imputer, amp_scaler = _amplitude_encode(
            Xtr_raw[:, selected], Xev_raw[:, selected])

        np.random.seed(seed); random.seed(seed); algorithm_globals.random_seed = seed
        loss_trace = []
        def cobyla(fun, x0, jac=None, **kwargs):
            def tracked(parameters):
                value = fun(parameters)
                loss_trace.append(float(np.asarray(value).reshape(-1)[0]))
                return value
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Method COBYLA does not use gradient information")
                return minimize(tracked, x0, method="COBYLA",
                                options={"maxiter": maxiter, "rhobeg": rhobeg})

        model = VQC(
            feature_map=raw_feature_vector(2 ** n_qubits),
            ansatz=efficient_su2(n_qubits, reps=ansatz_reps, entanglement="linear"),
            sampler=StatevectorSampler(default_shots=shots, seed=seed),
            optimizer=cobyla,
            interpret=lambda value: value % 2,
            output_shape=2,
        )
        start = time.perf_counter(); model.fit(Xtr, y_train); train_time = time.perf_counter() - start
        start = time.perf_counter()
        pred = np.asarray(model.predict(Xev)).reshape(-1).astype(int)
        proba = np.asarray(model.predict_proba(Xev))
        infer_time = time.perf_counter() - start
        score = proba[:, 1] if proba.ndim == 2 and proba.shape[1] > 1 else pred.astype(float)
        row = {
            "feature_group": group_name,
            "n_train": int(len(y_train)), "n_evaluation": int(len(y_eval)),
            "train_positive": int(y_train.sum()), "evaluation_positive": int(y_eval.sum()),
            "selected_features": [columns[i] for i in selected],
            "rfe_consensus_rank_sum": rank_sums,
            "n_qubits": n_qubits, "encoding": f"{2**n_qubits}-amplitude raw feature vector; train-fitted min-max + L2 normalization",
            "ansatz": f"EfficientSU2 reps={ansatz_reps}, linear entanglement",
            "loss": "cross_entropy", "optimizer": f"SciPy COBYLA maxiter={maxiter}, rhobeg={rhobeg}",
            "shots": shots, "seed": seed,
            "train_time_seconds": train_time, "inference_time_seconds": infer_time,
            "shared_group_count": len(shared_groups), "shared_image_count": len(shared_images),
            **_classification_metrics(y_eval, pred, score),
        }
        results.append(row)
        model_dir = output_dir / group_name
        model_dir.mkdir(parents=True, exist_ok=True)
        if hasattr(model, "to_dill"):
            model.to_dill(str(model_dir / "vqc.dill"))
        else:
            model.save(str(model_dir / "vqc.dill"))
        joblib.dump({"selected_indices": selected, "columns": columns,
                     "selection_imputer": selection_imputer, "selection_scaler": selection_scaler,
                     "amplitude_imputer": amp_imputer, "amplitude_scaler": amp_scaler},
                    model_dir / "preprocessing.joblib")
        with (model_dir / "training_loss.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f); writer.writerow(["optimizer_callback", "training_loss"])
            writer.writerows(enumerate(loss_trace, start=1))
        for i, (truth, guess, probability) in enumerate(zip(y_eval, pred, score)):
            source_index = np.flatnonzero(eval_mask)[i]
            predictions.append({"row_index": int(source_index), "true_label": int(truth),
                                "predicted_label": int(guess), "positive_score": float(probability),
                                "feature_group": group_name})
        print(f"Finished {group_name}: accuracy={row['accuracy']:.4f}, ROC-AUC={row['roc_auc']:.4f}")

    (output_dir / "metrics.json").write_text(json.dumps({"config": config, "results": results,
        "validation_protocol_note": "Check shared_group_count and shared_image_count before interpreting validation metrics."}, indent=2, default=str), encoding="utf-8")
    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys())); writer.writeheader(); writer.writerows(results)
    with (output_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(predictions[0].keys())); writer.writeheader(); writer.writerows(predictions)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ("accuracy", "roc_auc")):
        ax.bar([r["feature_group"] for r in results], [r[metric] for r in results])
        ax.set_ylim(0, 1.05); ax.set_title(metric.replace("_", " ")); ax.grid(axis="y", alpha=.25)
    fig.suptitle(f"VQC feature ablation: {config.get('dataset_name', 'configured dataset')}")
    fig.tight_layout(); fig.savefig(output_dir / "comparison.png", dpi=180, bbox_inches="tight"); plt.close(fig)
    return results
