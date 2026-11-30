"""Compute per-pair estimated-F Sampson-error AUC for the Day-and-Night pairs.

ALIKED descriptors/keypoints are loaded from the feature-extraction cache; only
LightGlue matching and fundamental-matrix fitting are repeated. F is estimated
from the same LightGlue matches whose errors are scored, so this is a diagnostic
self-consistency measure, not independent correspondence ground truth.
"""
from __future__ import annotations

import csv
import hashlib
import json
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURE_DIR = PROJECT_ROOT / "outputs" / "daynight_classification" / "features"
MANIFEST = PROJECT_ROOT / "outputs" / "daynight_classification" / "pairs.csv"
OUT_DIR = PROJECT_ROOT / "outputs" / "daynight_classification" / "epipolar_auc"
IMAGE_CACHE = FEATURE_DIR / "image_cache"
RESULTS_CSV = OUT_DIR / "pair_results.csv"
SUMMARY_JSON = OUT_DIR / "summary.json"
MAX_KEYPOINTS = 2048
THRESHOLDS = (1.0, 3.0, 5.0)
F_THRESHOLD_PX = 1.5
F_CONFIDENCE = 0.999
F_MAX_ITERS = 10000
LRU_SIZE = 24
CHECKPOINT_EVERY = 100


def valid_fundamental(F: np.ndarray | None) -> bool:
    if F is None:
        return False
    F = np.asarray(F, dtype=np.float64)
    if F.shape != (3, 3) or not np.isfinite(F).all():
        return False
    singular_values = np.linalg.svd(F, compute_uv=False)
    return bool(singular_values[0] > 1e-12
                and singular_values[1] > singular_values[0] * 1e-10
                and singular_values[2] <= singular_values[0] * 1e-5)


def sampson_errors(F: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    x0 = np.column_stack((p0, np.ones(len(p0), dtype=np.float64)))
    x1 = np.column_stack((p1, np.ones(len(p1), dtype=np.float64)))
    Fx0, Ftx1 = (F @ x0.T).T, (F.T @ x1.T).T
    numerator = np.sum(x1 * Fx0, axis=1) ** 2
    denominator = (Fx0[:, 0] ** 2 + Fx0[:, 1] ** 2
                   + Ftx1[:, 0] ** 2 + Ftx1[:, 1] ** 2)
    errors = np.full(len(p0), np.nan, dtype=np.float64)
    valid = np.isfinite(numerator) & np.isfinite(denominator) & (denominator > 1e-12)
    errors[valid] = np.sqrt(numerator[valid] / denominator[valid])
    return errors


def normalized_auc(errors: np.ndarray, tau: float) -> float | None:
    """Integrate the empirical CDF on [0,tau], then normalize by tau."""
    e = np.asarray(errors, dtype=np.float64)
    e = e[np.isfinite(e) & (e >= 0)]
    if not len(e):
        return None
    jumps = np.unique(e[(e > 0) & (e < tau)])
    x = np.concatenate(([0.0], jumps, [float(tau)]))
    area = sum(float(np.count_nonzero(e <= left)) / len(e) * (right - left)
               for left, right in zip(x[:-1], x[1:]))
    return float(np.clip(area / tau, 0.0, 1.0))


def estimate_fundamental(p0: np.ndarray, p1: np.ndarray):
    methods = []
    if hasattr(cv2, "USAC_MAGSAC"):
        methods.append(("USAC_MAGSAC", cv2.USAC_MAGSAC))
    methods.append(("FM_RANSAC", cv2.FM_RANSAC))
    for name, method in methods:
        try:
            try:
                F, mask = cv2.findFundamentalMat(
                    p0.astype(np.float32), p1.astype(np.float32), method,
                    F_THRESHOLD_PX, F_CONFIDENCE, F_MAX_ITERS)
            except TypeError:
                F, mask = cv2.findFundamentalMat(
                    p0.astype(np.float32), p1.astype(np.float32), method,
                    F_THRESHOLD_PX, F_CONFIDENCE)
        except cv2.error:
            continue
        if valid_fundamental(F) and mask is not None and np.asarray(mask).size == len(p0):
            return np.asarray(F, dtype=np.float64), np.asarray(mask).reshape(-1).astype(bool), name
    return None, np.zeros(len(p0), dtype=bool), ""


def main() -> None:
    try:
        from lightglue import LightGlue
        from lightglue.utils import rbd
    except Exception as exc:
        raise RuntimeError("Run in the project environment with the local LightGlue package available") from exc

    if not MANIFEST.is_file():
        raise FileNotFoundError(MANIFEST)
    if not IMAGE_CACHE.is_dir():
        raise FileNotFoundError(IMAGE_CACHE)
    with MANIFEST.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("Day-and-Night pair manifest is empty")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2026)
    matcher = LightGlue(features="aliked").eval().to(device)
    memory: OrderedDict[str, dict] = OrderedDict()
    cache_stats = {"loaded": 0, "missing": 0}

    def image_item(rel_path: str) -> dict:
        path = PROJECT_ROOT / Path(*Path(rel_path).parts)
        if not path.is_file():
            raise FileNotFoundError(path)
        key = str(path.resolve())
        if key in memory:
            memory.move_to_end(key)
            return memory[key]
        stat = path.stat()
        digest = hashlib.sha256(
            f"{key}|{stat.st_size}|{stat.st_mtime_ns}|{MAX_KEYPOINTS}".encode()
        ).hexdigest()
        cache_path = IMAGE_CACHE / f"{digest}.npz"
        if not cache_path.is_file():
            cache_stats["missing"] += 1
            raise FileNotFoundError(f"Expected cached ALIKED features are missing: {cache_path}")
        with np.load(cache_path, allow_pickle=False) as z:
            feats = {name[6:]: torch.from_numpy(z[name]).to(device)
                     for name in z.files if name.startswith("feat__")}
            points = z["points"].astype(np.float64)
        item = {"feats": feats, "points": points}
        cache_stats["loaded"] += 1
        memory[key] = item
        if len(memory) > LRU_SIZE:
            memory.popitem(last=False)
        return item

    def batch_features(feats: dict) -> dict:
        return {k: (v.unsqueeze(0) if torch.is_tensor(v) and v.ndim >= 1 else v)
                for k, v in feats.items()}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fields = ["pair_id", "partition", "label", "image_a", "image_b", "match_count",
              "F_success", "F_method", "inlier_count", "valid_sampson_errors",
              "auc_at_1px", "auc_at_3px", "auc_at_5px", "median_sampson_error_px",
              "failure_reason"]
    output_rows = []
    started = time.time()
    for index, row in enumerate(rows, start=1):
        result = {name: row.get(name, "") for name in ("pair_id", "partition", "label", "image_a", "image_b")}
        result.update({"match_count": 0, "F_success": False, "F_method": "", "inlier_count": 0,
                       "valid_sampson_errors": 0, "auc_at_1px": "", "auc_at_3px": "",
                       "auc_at_5px": "", "median_sampson_error_px": "", "failure_reason": ""})
        try:
            a, b = image_item(row["image_a"]), image_item(row["image_b"])
            with torch.inference_mode():
                out = rbd(matcher({"image0": batch_features(a["feats"]),
                                   "image1": batch_features(b["feats"])}))
            matches = out["matches"].detach().cpu().numpy().astype(np.int64).reshape(-1, 2)
            result["match_count"] = len(matches)
            if len(matches) < 8:
                result["failure_reason"] = "fewer than 8 LightGlue matches"
            else:
                p0, p1 = a["points"][matches[:, 0]], b["points"][matches[:, 1]]
                F, inliers, method = estimate_fundamental(p0, p1)
                if F is None:
                    result["failure_reason"] = "fundamental matrix estimation failed"
                else:
                    errors = sampson_errors(F, p0, p1)
                    errors = errors[np.isfinite(errors)]
                    result.update({"F_success": True, "F_method": method,
                                   "inlier_count": int(inliers.sum()),
                                   "valid_sampson_errors": len(errors),
                                   "median_sampson_error_px": float(np.median(errors)) if len(errors) else ""})
                    for tau in THRESHOLDS:
                        result[f"auc_at_{int(tau)}px"] = normalized_auc(errors, tau)
                    if not len(errors):
                        result["failure_reason"] = "no finite Sampson errors"
        except Exception as exc:
            result["failure_reason"] = repr(exc)
        output_rows.append(result)
        if index % CHECKPOINT_EVERY == 0 or index == len(rows):
            with RESULTS_CSV.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(output_rows)
            print(f"Processed {index}/{len(rows)} pairs; loaded cached image features={cache_stats['loaded']}; "
                  f"elapsed={time.time()-started:.1f}s", flush=True)

    summary = {
        "dataset": "Day-and-Night pair manifest; folder identity labels",
        "pair_count": len(rows),
        "protocol": "Cached ALIKED aliked-n16 features + LightGlue; estimate F per pair with USAC_MAGSAC (FM_RANSAC fallback); compute Sampson errors on the same matches used to fit F; mean per-pair normalized empirical-CDF AUC.",
        "auc_definition": "AUC@tau = integral_0^tau C(t)dt/tau, where C(t) is the fraction of matched pairs with Sampson error <= t; range 0-1.",
        "fundamental_matrix_threshold_px": F_THRESHOLD_PX,
        "confidence": F_CONFIDENCE,
        "max_iterations": F_MAX_ITERS,
        "device": str(device),
        "cached_image_features_loaded": cache_stats["loaded"],
        "limitation": "Estimated-F self-consistency only: F is fitted and evaluated on the same matches; this is not independent correspondence ground-truth accuracy.",
        "aggregates": {},
    }
    groups = {"overall": output_rows}
    groups.update({"positive_label_1": [r for r in output_rows if str(r["label"]) == "1"],
                   "negative_label_0": [r for r in output_rows if str(r["label"]) == "0"]})
    for name, group in groups.items():
        valid_rows = [r for r in group if r["F_success"] and r["valid_sampson_errors"] > 0]
        metrics = {"n_pairs": len(group), "n_valid_F": len(valid_rows),
                   "n_failed_F": len(group) - len(valid_rows),
                   "mean_matches": float(np.mean([r["match_count"] for r in group])) if group else None,
                   "auc": {}}
        for tau in THRESHOLDS:
            key = f"auc_at_{int(tau)}px"
            values = np.asarray([r[key] for r in valid_rows if r[key] != ""], dtype=np.float64)
            metrics["auc"][key] = {
                "n_valid_pairs": int(len(values)),
                "mean": float(np.mean(values)) if len(values) else None,
                "std": float(np.std(values)) if len(values) else None,
                "median": float(np.median(values)) if len(values) else None,
            }
        summary["aggregates"][name] = metrics
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved per-pair AUCs: {RESULTS_CSV}\nSaved summary: {SUMMARY_JSON}", flush=True)


if __name__ == "__main__":
    main()
