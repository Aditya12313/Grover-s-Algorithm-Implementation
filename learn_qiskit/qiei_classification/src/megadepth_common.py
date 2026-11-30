"""Shared validation and feature definitions for the MegaDepth pilot."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "megadepth_train"
PLAN_DIR = PROJECT_ROOT / "outputs" / "megadepth_sample_plan"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "megadepth_features"
CSV_PATH = PLAN_DIR / "development_pairs.csv"
SUMMARY_PATH = PLAN_DIR / "summary.json"
IMAGE_LIST_PATH = PLAN_DIR / "required_image_paths.txt"
EXTERNAL_SCENES = {"0015", "0022"}
SEED = 2026

CONVENTIONAL_COLUMNS = [
    "keypoints_a", "keypoints_b", "candidates", "confidence_mean", "confidence_std",
    "fundamental_inliers", "fundamental_inlier_ratio", "median_sampson_inlier",
    "inlier_coverage_a", "inlier_coverage_b",
]
QIEI_COLUMNS = [
    "qiei_fidelity_mean", "qiei_fidelity_median", "qiei_fidelity_std",
    "qiei_fidelity_p10", "qiei_fidelity_p90", "qiei_entropy_delta_mean",
    "qiei_normalized_match_entropy",
]
FEATURE_GROUPS = {
    "conventional_only": CONVENTIONAL_COLUMNS,
    "qiei_only": QIEI_COLUMNS,
    "conventional_plus_qiei": CONVENTIONAL_COLUMNS + QIEI_COLUMNS,
}


def load_plan():
    with CSV_PATH.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with SUMMARY_PATH.open(encoding="utf-8") as f:
        summary = json.load(f)
    return rows, summary


def validate_plan(check_images: bool = True) -> dict:
    """Validate plan semantics, split integrity, paths and optional image presence."""
    rows, summary = load_plan()
    errors = []
    required_fields = {"split", "image_a", "image_b", "scene", "overlap", "label", "source_metadata"}
    if not rows:
        errors.append("Pair manifest is empty")
    if rows and not required_fields.issubset(rows[0]):
        errors.append(f"Manifest lacks fields: {sorted(required_fields - set(rows[0]))}")

    split_counts = {"train": Counter(), "validation": Counter()}
    split_scenes = {"train": set(), "validation": set()}
    unique_images, pairs = set(), set()
    invalid_paths = []
    invalid_labels = []
    for row in rows:
        split, label = row.get("split"), int(row.get("label", -1))
        overlap, scene = float(row.get("overlap", "nan")), row.get("scene", "")
        if split not in split_counts:
            errors.append(f"Unexpected split value: {split}")
            continue
        split_counts[split][label] += 1
        split_scenes[split].add(scene)
        if scene in EXTERNAL_SCENES:
            errors.append(f"External evaluation scene appears in development: {scene}")
        if label == 0 and not (0.10 <= overlap < 0.30):
            invalid_labels.append({"split": split, "label": label, "overlap": overlap})
        elif label == 1 and not (0.50 <= overlap < 0.70):
            invalid_labels.append({"split": split, "label": label, "overlap": overlap})
        elif label not in (0, 1):
            invalid_labels.append({"split": split, "label": label, "overlap": overlap})
        normalized = []
        for field in ("image_a", "image_b"):
            raw = row[field].replace("\\", "/")
            p = PurePosixPath(raw)
            if p.is_absolute() or ".." in p.parts or len(p.parts) < 4 or p.parts[0] != "Undistorted_SfM":
                invalid_paths.append(raw)
            elif len(p.parts) >= 2 and p.parts[1] != scene:
                invalid_paths.append(raw)
            if len(p.parts) >= 2 and p.parts[0] == "Undistorted_SfM" and p.parts[1] in EXTERNAL_SCENES:
                errors.append(f"Reserved external scene path appears in development: {raw}")
            unique_images.add(raw)
            normalized.append(raw.casefold())
        pair_key = tuple(sorted(normalized))
        if pair_key in pairs:
            errors.append(f"Duplicate unordered pair: {pair_key}")
        pairs.add(pair_key)

    if invalid_labels:
        errors.append(f"{len(invalid_labels)} rows violate overlap/label boundaries")
    if invalid_paths:
        errors.append(f"{len(invalid_paths)} unsafe/noncanonical image paths")
    shared = sorted(split_scenes["train"] & split_scenes["validation"])
    if shared:
        errors.append(f"Train/validation scene leakage: {shared}")

    expected = {"train": {0: 300, 1: 300}, "validation": {0: 100, 1: 100}}
    for split, counts in expected.items():
        got = dict(split_counts[split])
        if got != counts:
            errors.append(f"{split} class counts are {got}; expected {counts}")

    recorded_images = set(IMAGE_LIST_PATH.read_text(encoding="utf-8").splitlines())
    if recorded_images != unique_images:
        errors.append("Required-image list does not exactly match manifest image paths")
    expected_unique = int(summary.get("required_images", {}).get("count_unique", -1))
    if expected_unique != len(unique_images):
        errors.append(f"Unique image count {len(unique_images)} differs from summary {expected_unique}")

    missing = []
    existing = 0
    if check_images:
        for rel in sorted(unique_images):
            path = DATA_ROOT / Path(*PurePosixPath(rel).parts)
            if path.is_file():
                existing += 1
            else:
                missing.append(rel)

    return {
        "manifest_rows": len(rows),
        "split_class_counts": {k: {str(c): n for c, n in v.items()} for k, v in split_counts.items()},
        "split_scene_counts": {k: len(v) for k, v in split_scenes.items()},
        "shared_train_validation_scenes": shared,
        "external_scenes": sorted(EXTERNAL_SCENES),
        "external_scenes_in_manifest": sorted(EXTERNAL_SCENES & (split_scenes["train"] | split_scenes["validation"])),
        "unique_pairs": len(pairs),
        "unique_required_images": len(unique_images),
        "existing_images": existing,
        "missing_image_count": len(missing),
        "missing_image_examples": missing[:10],
        "invalid_label_examples": invalid_labels[:10],
        "invalid_path_examples": invalid_paths[:10],
        "errors": errors,
        "plan_valid": not errors,
        "images_ready": check_images and not missing,
        "ready_for_feature_extraction": not errors and check_images and not missing,
        "data_root": str(DATA_ROOT),
    }


# Classical statevector-based QIEI calculation copied from the existing final.ipynb
# experiment. It does not execute a quantum circuit or claim quantum speedup.
_NQ, _DIM, _SUB_B = 8, 256, 4
_bits = ((np.arange(_DIM)[:, None] >> np.arange(_NQ)) & 1).astype(np.int8)
_signs = np.where(_bits == 0, -1.0, 1.0)
_pair_parities = [(j, k, np.where(np.bitwise_xor(_bits[:, j], _bits[:, k]) == 0, 1.0, -1.0))
                  for j in range(_NQ) for k in range(j + 1, _NQ)]


def qiei_for_offset(offset):
    offset = np.asarray(offset, dtype=np.float64)
    if offset.shape != (16, 2) or not np.isfinite(offset).all():
        raise ValueError("ALIKED local descriptor offsets must have shape (16, 2) and be finite")
    radii = np.linalg.norm(offset, axis=1)
    angles = (np.arctan2(offset[:, 1], offset[:, 0]) % (2 * np.pi)) / (2 * np.pi)
    polar = np.column_stack((np.clip(radii / max(float(radii.max(initial=0)), 1e-12), 0, 1), angles))
    polar = polar[np.argsort(angles, kind="stable")]
    reduced = []
    for start in range(0, 16, 4):
        group = polar[start:start + 4]
        theta = 2 * np.pi * group[:, 1]
        mean_angle = (np.arctan2(np.sin(theta).mean(), np.cos(theta).mean()) % (2 * np.pi)) / (2 * np.pi)
        reduced.extend((float(group[:, 0].mean()), float(mean_angle)))
    x = np.asarray(reduced)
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
    eig = np.clip(np.linalg.eigvalsh(rho).real, 0, 1)
    eig /= max(float(eig.sum()), 1e-15)
    eig = np.sort(eig)[::-1]
    nz = eig[eig > 1e-12]
    return eig, float(-np.sum(nz * np.log2(nz)))


def aggregate_qiei(spectra, entropies):
    """Aggregate match-level QIEI to the existing seven pair-level features."""
    from scipy.stats import entropy
    fidelity, delta = [], []
    for sa, sb, ea, eb in zip(spectra[0], spectra[1], entropies[0], entropies[1]):
        pa = np.maximum(np.asarray(sa, dtype=float), 0); pb = np.maximum(np.asarray(sb, dtype=float), 0)
        pa /= max(pa.sum(), 1e-15); pb /= max(pb.sum(), 1e-15)
        fidelity.append(float(np.square(np.sqrt(pa * pb).sum())))
        delta.append(abs(float(ea) - float(eb)))
    f, d = np.asarray(fidelity), np.asarray(delta)
    if len(f) == 0:
        return {k: np.nan for k in QIEI_COLUMNS}
    probs = f / max(float(f.sum()), 1e-15)
    norm_entropy = float(entropy(probs, base=2) / np.log2(len(probs))) if len(probs) > 1 else 0.0
    return dict(zip(QIEI_COLUMNS, [float(f.mean()), float(np.median(f)), float(f.std()),
                                   float(np.percentile(f, 10)), float(np.percentile(f, 90)),
                                   float(d.mean()), norm_entropy]))
