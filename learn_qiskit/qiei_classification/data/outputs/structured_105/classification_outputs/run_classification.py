from pathlib import Path
from collections import defaultdict
import csv, json, math, time
import numpy as np
import cv2
import torch
from scipy.stats import entropy as scipy_entropy
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from lightglue import ALIKED, LightGlue
from lightglue.utils import load_image, rbd, ImagePreprocessor

# Paths are derived from this notebook's workspace. Change DATA_ROOT if needed.
DATA_ROOT = Path.cwd() / "learn_qiskit" / "qiei_classification" / "data" / "hpatches_small"
if not DATA_ROOT.is_dir():
    DATA_ROOT = Path.cwd().parent / "learn_qiskit" / "qiei_classification" / "data" / "hpatches_small"
MANIFEST_PATH = DATA_ROOT.parent / "outputs" / "structured_105" / "pairs.csv"
OUTPUT_DIR = DATA_ROOT.parent / "outputs" / "structured_105" / "classification_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FEATURES_PATH = OUTPUT_DIR / "pair_features.csv"
CHECKPOINT_PATH = OUTPUT_DIR / "pair_features_checkpoint.csv"
METRICS_PATH = OUTPUT_DIR / "classification_metrics.json"
if not MANIFEST_PATH.is_file():
    raise FileNotFoundError(f"Run the manifest cell first: {MANIFEST_PATH}")
with MANIFEST_PATH.open(newline="", encoding="utf-8") as f:
    pair_rows = list(csv.DictReader(f))
if not pair_rows:
    raise ValueError("Pair manifest is empty")
for row in pair_rows:
    for key in ("image_a", "image_b"):
        row[key] = Path(row[key]).resolve()
        if not row[key].is_file():
            raise FileNotFoundError(row[key])
    row["label"] = int(row["label"])
    if row.get("split") not in {"train", "validation", "test"}:
        raise ValueError(f"Missing/invalid prepared split for {row}")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_KEYPOINTS = 2048
print(f"Device: {DEVICE}; manifest pairs: {len(pair_rows)}")
extractor = ALIKED(model_name="aliked-n16", max_num_keypoints=MAX_KEYPOINTS).eval().to(DEVICE)
matcher = LightGlue(features="aliked").eval().to(DEVICE)
preprocessor = ImagePreprocessor(**extractor.preprocess_conf)

# Per-image cache: ALIKED keypoints/descriptors, detector confidence, QIEI inputs, size.
image_cache = {}
qiei_computed_count = 0
def load_image_features(path):
    path = Path(path).resolve()
    key = str(path)
    if key in image_cache:
        return image_cache[key]
    tensor = load_image(str(path)).to(DEVICE)
    with torch.inference_mode():
        feats = rbd(extractor.extract(tensor))
        batch = tensor.unsqueeze(0) if tensor.ndim == 3 else tensor
        proc, scale = preprocessor(batch)
        fmap, _ = extractor.extract_dense_map(proc)
        kp = feats["keypoints"]
        kp_batch = kp.unsqueeze(0) if kp.ndim == 2 else kp
        proc_kp = (kp_batch + 0.5) * scale[None, None, :] - 0.5
        size = torch.tensor(proc.shape[-2:][::-1], device=DEVICE, dtype=proc_kp.dtype)
        norm_kp = 2.0 * proc_kp / (size[None, None, :] - 1.0) - 1.0
        _, offsets = extractor.desc_head(fmap, norm_kp)
    bgr = cv2.imread(key, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"OpenCV could not decode {path}")
    result = {"tensor": tensor, "feats": feats,
              "points": feats["keypoints"].detach().cpu().numpy().astype(np.float64).reshape(-1, 2),
              "scores": feats.get("keypoint_scores", torch.ones(len(feats["keypoints"]))).detach().cpu().numpy().reshape(-1),
              "offsets": offsets[0].detach().cpu().numpy().astype(np.float64),
              "shape": bgr.shape[:2],
              # Per-image dense cache avoids a large Python dict entry per match.
              "qiei_spectra": np.full((len(feats["keypoints"]), 16), np.nan, dtype=np.float64),
              "qiei_entropy": np.full(len(feats["keypoints"]), np.nan, dtype=np.float64)}
    if result["offsets"].shape != (len(result["points"]), 16, 2):
        raise ValueError(f"Unexpected ALIKED SDDH shape for {path}: {result['offsets'].shape}")
    image_cache[key] = result
    return result

# Same 8-qubit diagonal phase state and 4-qubit reduced spectrum used in the
# existing point-QIEI experiment. This is classical statevector simulation.
_NQ, _DIM, _SUB_B = 8, 256, 4
_bits = ((np.arange(_DIM)[:, None] >> np.arange(_NQ)) & 1).astype(np.int8)
_signs = np.where(_bits == 0, -1.0, 1.0)
_pair_parities = [(j, k, np.where(np.bitwise_xor(_bits[:, j], _bits[:, k]) == 0, 1.0, -1.0))
                  for j in range(_NQ) for k in range(j + 1, _NQ)]
def qiei_for_offset(offset):
    offset = np.asarray(offset, dtype=np.float64)
    radii = np.linalg.norm(offset, axis=1)
    radius_scale = max(float(radii.max(initial=0.0)), 1e-12)
    angles = (np.arctan2(offset[:, 1], offset[:, 0]) % (2.0 * np.pi)) / (2.0 * np.pi)
    polar = np.column_stack((np.clip(radii / radius_scale, 0.0, 1.0), angles))
    polar = polar[np.argsort(angles, kind="stable")]
    reduced = []
    for start in range(0, 16, 4):
        group = polar[start:start + 4]
        theta = 2.0 * np.pi * group[:, 1]
        mean_angle = (np.arctan2(np.sin(theta).mean(), np.cos(theta).mean()) % (2.0 * np.pi)) / (2.0 * np.pi)
        reduced.extend((float(group[:, 0].mean()), float(mean_angle)))
    x = np.asarray(reduced, dtype=np.float64)
    norm = np.linalg.norm(x)
    if norm > 1e-12:
        x /= norm
    phases = _signs @ x
    for j, k, parity_sign in _pair_parities:
        phases += -0.5 * (x[j] - x[k]) * parity_sign
    psi = np.exp(1j * phases) / np.sqrt(_DIM)
    reshaped = psi.reshape(_DIM // (1 << _SUB_B), 1 << _SUB_B)
    rho = reshaped.conj().T @ reshaped
    rho = 0.5 * (rho + rho.conj().T)
    eig = np.clip(np.linalg.eigvalsh(rho).real, 0.0, 1.0)
    eig /= max(float(eig.sum()), 1e-15)
    eig = np.sort(eig)[::-1]
    e = eig[eig > 1e-12]
    return eig, float(-np.sum(e * np.log2(e)))
def cached_qiei(path, index):
    global qiei_computed_count
    item = load_image_features(path)
    index = int(index)
    if not np.isfinite(item["qiei_entropy"][index]):
        spectrum, entropy_value = qiei_for_offset(item["offsets"][index])
        item["qiei_spectra"][index] = spectrum
        item["qiei_entropy"][index] = entropy_value
        qiei_computed_count += 1
    return item["qiei_spectra"][index], float(item["qiei_entropy"][index])

def spatial_coverage(points, mask, shape, grid=4):
    selected = points[np.asarray(mask, dtype=bool)]
    if len(selected) == 0:
        return 0.0
    h, w = shape
    gx = np.clip((selected[:, 0] / max(w, 1) * grid).astype(int), 0, grid - 1)
    gy = np.clip((selected[:, 1] / max(h, 1) * grid).astype(int), 0, grid - 1)
    return len(set(zip(gx.tolist(), gy.tolist()))) / float(grid * grid)

def conventional_and_qiei_features(row):
    a, b = load_image_features(row["image_a"]), load_image_features(row["image_b"])
    # load_image_features stores unbatched ALIKED dictionaries for reuse.
    # LightGlue.forward expects [B, N, ...] tensors, so restore B=1 here and
    # keep the match output batched until its indices/scores are read below.
    def _batch_lightglue_features(features):
        batched = {}
        for name, value in features.items():
            if torch.is_tensor(value) and value.ndim >= 1:
                batched[name] = value.unsqueeze(0)
            else:
                batched[name] = value
        return batched
    with torch.inference_mode():
        output_batched = matcher({"image0": _batch_lightglue_features(a["feats"]),
                                  "image1": _batch_lightglue_features(b["feats"])})
        output = rbd(output_batched)
    matches = output["matches"].detach().cpu().numpy().astype(np.int64).reshape(-1, 2)
    conf = output.get("scores")
    conf = conf.detach().cpu().numpy().astype(np.float64).reshape(-1) if conf is not None else np.full(len(matches), np.nan)
    p0 = a["points"][matches[:, 0]] if len(matches) else np.empty((0, 2))
    p1 = b["points"][matches[:, 1]] if len(matches) else np.empty((0, 2))
    fmask = np.zeros(len(matches), dtype=bool)
    sampson = np.full(len(matches), np.nan)
    F = None
    if len(matches) >= 8:
        method = getattr(cv2, "USAC_MAGSAC", cv2.FM_RANSAC)
        try:
            F, raw_mask = cv2.findFundamentalMat(p0.astype(np.float32), p1.astype(np.float32), method, 1.5, 0.999, 10000)
        except TypeError:
            try:
                F, raw_mask = cv2.findFundamentalMat(p0.astype(np.float32), p1.astype(np.float32), method, 1.5, 0.999)
            except cv2.error:
                F, raw_mask = None, None
        except cv2.error:
            F, raw_mask = None, None
        if F is not None and np.asarray(F).shape == (3, 3) and raw_mask is not None and np.asarray(raw_mask).size == len(matches):
            F = np.asarray(F, dtype=np.float64)
            if np.isfinite(F).all() and np.linalg.norm(F) > 1e-12:
                fmask = np.asarray(raw_mask).reshape(-1).astype(bool)
                x0, x1 = np.column_stack((p0, np.ones(len(p0)))), np.column_stack((p1, np.ones(len(p1))))
                Fx0, Ftx1 = (F @ x0.T).T, (F.T @ x1.T).T
                num = np.sum(x1 * Fx0, axis=1)
                den = np.sqrt(Fx0[:, 0]**2 + Fx0[:, 1]**2 + Ftx1[:, 0]**2 + Ftx1[:, 1]**2)
                ok = den > 1e-12
                sampson[ok] = np.abs(num[ok]) / den[ok]
    inlier_err = sampson[fmask & np.isfinite(sampson)]
    finite_conf = conf[np.isfinite(conf)]
    base = {
        "keypoints_a": len(a["points"]), "keypoints_b": len(b["points"]),
        "candidates": len(matches),
        "confidence_mean": float(np.mean(finite_conf)) if len(finite_conf) else np.nan,
        "confidence_std": float(np.std(finite_conf)) if len(finite_conf) else np.nan,
        "fundamental_inliers": int(fmask.sum()),
        "fundamental_inlier_ratio": float(fmask.mean()) if len(fmask) else 0.0,
        "median_sampson_inlier": float(np.median(inlier_err)) if len(inlier_err) else np.nan,
        "inlier_coverage_a": spatial_coverage(p0, fmask, a["shape"]),
        "inlier_coverage_b": spatial_coverage(p1, fmask, b["shape"]),
    }
    matched_fidelity, entropy_delta = [], []
    for (ia, ib) in matches:
        spec_a, ent_a = cached_qiei(row["image_a"], ia)
        spec_b, ent_b = cached_qiei(row["image_b"], ib)
        spec_a, spec_b = np.maximum(spec_a, 0.0), np.maximum(spec_b, 0.0)
        spec_a /= max(spec_a.sum(), 1e-15)
        spec_b /= max(spec_b.sum(), 1e-15)
        matched_fidelity.append(float(np.square(np.sqrt(spec_a * spec_b).sum())))
        entropy_delta.append(abs(ent_a - ent_b))
    fidelity = np.asarray(matched_fidelity, dtype=np.float64)
    entropy_delta = np.asarray(entropy_delta, dtype=np.float64)
    if len(fidelity):
        probs = fidelity / max(float(fidelity.sum()), 1e-15)
        norm_entropy = float(scipy_entropy(probs, base=2) / np.log2(len(probs))) if len(probs) > 1 else 0.0
        qiei = {"qiei_fidelity_mean": float(fidelity.mean()), "qiei_fidelity_median": float(np.median(fidelity)),
                "qiei_fidelity_std": float(fidelity.std()), "qiei_fidelity_p10": float(np.percentile(fidelity, 10)),
                "qiei_fidelity_p90": float(np.percentile(fidelity, 90)),
                "qiei_entropy_delta_mean": float(entropy_delta.mean()), "qiei_normalized_match_entropy": norm_entropy}
    else:
        qiei = {k: np.nan for k in ("qiei_fidelity_mean", "qiei_fidelity_median", "qiei_fidelity_std",
                                     "qiei_fidelity_p10", "qiei_fidelity_p90", "qiei_entropy_delta_mean",
                                     "qiei_normalized_match_entropy")}
    return {**base, **qiei}

start = time.time()
metadata_fields = ("image_a", "image_b", "sequence_a", "sequence_b", "image_index_a", "image_index_b", "label", "pair_type", "difficulty_tier", "split", "view_gap", "hardness_score", "orb_good_mutual_matches", "hsv_histogram_similarity", "selection_method")
feature_rows = []
completed = {}
def pair_key(row):
    return tuple(sorted((str(Path(row["image_a"]).resolve()), str(Path(row["image_b"]).resolve()))))
if CHECKPOINT_PATH.is_file():
    with CHECKPOINT_PATH.open(newline="", encoding="utf-8") as f:
        for saved in csv.DictReader(f):
            completed[pair_key(saved)] = saved
    print(f"Resuming from checkpoint: {len(completed)}/{len(pair_rows)} rows")
def save_checkpoint():
    if not feature_rows:
        return
    fields = list(feature_rows[0].keys())
    temp_path = CHECKPOINT_PATH.with_suffix(".tmp")
    with temp_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(feature_rows)
    temp_path.replace(CHECKPOINT_PATH)
for idx, row in enumerate(pair_rows, start=1):
    key = pair_key(row)
    if key in completed:
        feature_rows.append(completed[key])
    else:
        features = conventional_and_qiei_features(row)
        metadata = {k: (str(row[k]) if k in ("image_a", "image_b") else row.get(k, "")) for k in metadata_fields}
        feature_rows.append({**metadata, **features})
    if idx % 50 == 0 or idx == len(pair_rows):
        save_checkpoint()
        print(f"Featured {idx}/{len(pair_rows)} pairs ({time.time()-start:.1f}s); cached images={len(image_cache)}, QIEI descriptors={qiei_computed_count}")
fieldnames = list(feature_rows[0].keys())
with FEATURES_PATH.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader(); writer.writerows(feature_rows)
CHECKPOINT_PATH.unlink(missing_ok=True)
print(f"Saved pair features: {FEATURES_PATH.resolve()}")

# Use the preassigned sequence-disjoint splits from the structured dataset.
sequences = sorted({r["sequence_a"] for r in pair_rows} | {r["sequence_b"] for r in pair_rows})
split_by_sequence = {}
for r in pair_rows:
    for seq in (r["sequence_a"], r["sequence_b"]):
        previous = split_by_sequence.setdefault(seq, r["split"])
        if previous != r["split"]:
            raise ValueError(f"Sequence leakage across prepared splits: {seq}")
for r in feature_rows:
    if r["split"] not in {"train", "validation", "test"}:
        raise ValueError("Unexpected split value")
print("Prepared sequence splits:", {k: sum(r["split"] == k for r in feature_rows) for k in ("train", "validation", "test")})
print("Tier counts:", {tier: sum(r["difficulty_tier"] == tier for r in feature_rows) for tier in ("easy_positive", "hard_positive", "hard_negative", "easy_negative")})

def matrix_for(rows, columns):
    return np.asarray([[float(r[c]) if r[c] not in (None, "") else np.nan for c in columns] for r in rows], dtype=np.float64)

def score_model(train_rows, eval_rows, columns):
    X_train, y_train = matrix_for(train_rows, columns), np.asarray([int(r["label"]) for r in train_rows])
    X_eval, y_eval = matrix_for(eval_rows, columns), np.asarray([int(r["label"]) for r in eval_rows])
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(class_weight="balanced", max_iter=2000, random_state=2026))
    model.fit(X_train, y_train)
    prediction = model.predict(X_eval)
    probability = model.predict_proba(X_eval)[:, 1]
    return {"n_train": len(train_rows), "n_eval": len(eval_rows),
            "accuracy": float(accuracy_score(y_eval, prediction)),
            "precision": float(precision_score(y_eval, prediction, zero_division=0)),
            "recall": float(recall_score(y_eval, prediction, zero_division=0)),
            "f1": float(f1_score(y_eval, prediction, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_eval, probability)) if len(np.unique(y_eval)) == 2 else None,
            "confusion_matrix_label_order_0_1": confusion_matrix(y_eval, prediction, labels=[0, 1]).tolist()}

baseline_columns = ["keypoints_a", "keypoints_b", "candidates", "confidence_mean", "confidence_std",
                    "fundamental_inliers", "fundamental_inlier_ratio", "median_sampson_inlier",
                    "inlier_coverage_a", "inlier_coverage_b"]
qiei_columns = ["qiei_fidelity_mean", "qiei_fidelity_median", "qiei_fidelity_std", "qiei_fidelity_p10",
                "qiei_fidelity_p90", "qiei_entropy_delta_mean", "qiei_normalized_match_entropy"]
train_rows = [r for r in feature_rows if r["split"] == "train"]
validation_rows = [r for r in feature_rows if r["split"] == "validation"]
test_rows = [r for r in feature_rows if r["split"] == "test"]
for name, rows in (("train", train_rows), ("validation", validation_rows), ("test", test_rows)):
    print(f"{name}: n={len(rows)}, positives={sum(int(r['label']) for r in rows)}, negatives={sum(1-int(r['label']) for r in rows)}")
if not train_rows or not test_rows or len({int(r["label"]) for r in train_rows}) < 2 or len({int(r["label"]) for r in test_rows}) < 2:
    raise ValueError("Sequence split lacks both classes in train or test; use more labeled sequences/pairs before interpreting classification.")
results = {
    "split_method": "sequence-disjoint; pairs crossing split boundaries excluded",
    "sequence_assignment": split_by_sequence,
    "baseline_conventional": score_model(train_rows, test_rows, baseline_columns),
    "qiei_augmented": score_model(train_rows, test_rows, baseline_columns + qiei_columns),
    "feature_columns": {"baseline": baseline_columns, "qiei_added": qiei_columns},
    "tier_counts": {tier: sum(r["difficulty_tier"] == tier for r in feature_rows) for tier in ("easy_positive", "hard_positive", "hard_negative", "easy_negative")},
    "split_label_counts": {part: {str(y): sum(r["split"] == part and int(r["label"]) == y for r in feature_rows) for y in (0, 1)} for part in ("train", "validation", "test")},
    "caveat": "Structured 3,132-pair HPatches sample; sequence-disjoint fixed splits; ORB only mined hard negatives; no threshold tuning."
}
# Report performance by difficulty tier without tuning on the test set.
def fitted_predictions(train_rows, eval_rows, columns):
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(class_weight="balanced", max_iter=2000, random_state=2026))
    model.fit(matrix_for(train_rows, columns), np.asarray([int(r["label"]) for r in train_rows]))
    pred = model.predict(matrix_for(eval_rows, columns))
    proba = model.predict_proba(matrix_for(eval_rows, columns))[:, 1]
    return pred, proba
results["test_metrics_by_difficulty_tier"] = {}
for model_name, columns in (("baseline_conventional", baseline_columns), ("qiei_augmented", baseline_columns + qiei_columns)):
    pred_all, proba_all = fitted_predictions(train_rows, test_rows, columns)
    tier_results = {}
    for tier in ("easy_positive", "hard_positive", "hard_negative", "easy_negative"):
        indices = [i for i, r in enumerate(test_rows) if r["difficulty_tier"] == tier]
        if not indices:
            tier_results[tier] = {"n": 0}
            continue
        yy = np.asarray([int(test_rows[i]["label"]) for i in indices])
        pp = pred_all[indices]
        tier_results[tier] = {"n": len(indices), "correct": int((yy == pp).sum()),
                              "accuracy": float(accuracy_score(yy, pp)),
                              "mean_predicted_positive_score": float(np.mean(proba_all[indices]))}
    results["test_metrics_by_difficulty_tier"][model_name] = tier_results
METRICS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
print(json.dumps({"baseline_conventional": results["baseline_conventional"],
                  "qiei_augmented": results["qiei_augmented"],
                  "test_metrics_by_difficulty_tier": results["test_metrics_by_difficulty_tier"],
                  "metrics_path": str(METRICS_PATH.resolve())}, indent=2))
