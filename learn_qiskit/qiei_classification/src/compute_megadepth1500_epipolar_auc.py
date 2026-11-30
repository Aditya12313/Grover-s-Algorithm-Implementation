"""Compute per-pair Sampson-error AUC for the official MegaDepth-1500 pairs.

Uses ALIKED + LightGlue and the same estimated-F self-consistency protocol as
compute_epipolar_auc_3132.py in the HPatches experiment. The F matrix is fit to
the LightGlue correspondences that are also scored, so results are diagnostic,
not independent correspondence-ground-truth accuracy.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
import zipfile
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(WORKSPACE / "LightGlue"))
from lightglue import ALIKED, LightGlue  # noqa: E402
from lightglue.utils import load_image, rbd  # noqa: E402

DATASET = PROJECT_ROOT / "data" / "megadepth_1500" / "megadepth1500"
PAIR_LIST = DATASET / "pairs.txt"
IMAGE_ROOT = DATASET / "images"
OUT_DIR = PROJECT_ROOT / "outputs" / "megadepth1500_epipolar_auc"
IMAGE_CACHE = OUT_DIR / "image_cache"
RESULTS_CSV = OUT_DIR / "pair_results.csv"
SUMMARY_JSON = OUT_DIR / "summary.json"
CHECKPOINT_CSV = OUT_DIR / "checkpoint.csv"
HPATCHES_CACHE_DIRS = [
    PROJECT_ROOT / "outputs" / "megadepth1500_experiment" / "features" / "image_cache",
    PROJECT_ROOT / "outputs" / "megadepth1500_scene0015_negative_diagnostic" / "features" / "image_cache",
]
MAX_KEYPOINTS = 2048
THRESHOLDS = (1.0, 3.0, 5.0)
CHECKPOINT_EVERY = 50
LRU_SIZE = 24


def valid_F(F):
    if F is None:
        return False
    F = np.asarray(F, dtype=np.float64)
    if F.shape != (3, 3) or not np.isfinite(F).all():
        return False
    sv = np.linalg.svd(F, compute_uv=False)
    return bool(sv[0] > 1e-12 and sv[1] > sv[0] * 1e-10 and sv[2] <= sv[0] * 1e-5)


def sampson(F, p0, p1, eps=1e-12):
    x0 = np.column_stack((p0, np.ones(len(p0), dtype=np.float64)))
    x1 = np.column_stack((p1, np.ones(len(p1), dtype=np.float64)))
    Fx0, Ftx1 = (F @ x0.T).T, (F.T @ x1.T).T
    numerator = np.sum(x1 * Fx0, axis=1) ** 2
    denominator = Fx0[:, 0] ** 2 + Fx0[:, 1] ** 2 + Ftx1[:, 0] ** 2 + Ftx1[:, 1] ** 2
    error = np.full(len(p0), np.nan, dtype=np.float64)
    ok = np.isfinite(numerator) & np.isfinite(denominator) & (denominator > eps)
    error[ok] = np.sqrt(numerator[ok] / denominator[ok])
    return error


def auc(errors, tau):
    e = np.asarray(errors, dtype=np.float64)
    e = e[np.isfinite(e) & (e >= 0)]
    if not len(e):
        return None
    jumps = np.unique(e[(e > 0) & (e < tau)])
    x = np.concatenate(([0.0], jumps, [float(tau)]))
    area = sum(float(np.count_nonzero(e <= left)) / len(e) * (right - left)
               for left, right in zip(x[:-1], x[1:]))
    return float(np.clip(area / tau, 0.0, 1.0))


def fit_F(p0, p1):
    methods = []
    if hasattr(cv2, "USAC_MAGSAC"):
        methods.append(("USAC_MAGSAC", cv2.USAC_MAGSAC))
    methods.append(("FM_RANSAC", cv2.FM_RANSAC))
    for name, method in methods:
        try:
            try:
                F, mask = cv2.findFundamentalMat(p0.astype(np.float32), p1.astype(np.float32),
                                                 method, 1.5, 0.999, 10000)
            except TypeError:
                F, mask = cv2.findFundamentalMat(p0.astype(np.float32), p1.astype(np.float32),
                                                 method, 1.5, 0.999)
        except cv2.error:
            continue
        if valid_F(F) and mask is not None and np.asarray(mask).size == len(p0):
            return np.asarray(F, dtype=np.float64), np.asarray(mask).reshape(-1).astype(bool), name
    return None, np.zeros(len(p0), dtype=bool), None


def pair_rows():
    rows = []
    with PAIR_LIST.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            parts = line.strip().split()
            if len(parts) != 2:
                raise ValueError(f"Malformed pairs.txt line {line_no}: {line!r}")
            scenes = [Path(p).parts[0] for p in parts]
            if scenes[0] != scenes[1]:
                raise ValueError(f"Cross-scene pair on line {line_no}: {parts}")
            scene = scenes[0]
            if scene not in {"0015", "0022"}:
                continue
            paths = [IMAGE_ROOT / Path(*Path(p).parts) for p in parts]
            if not all(p.is_file() for p in paths):
                raise FileNotFoundError(f"Missing image on pair line {line_no}: {paths}")
            rows.append({"row_index": len(rows), "source_line": line_no, "scene": scene,
                         "image_a": str(paths[0]), "image_b": str(paths[1])})
    return rows


def cache_path(image_path):
    stat = image_path.stat()
    key = str(image_path.resolve())
    digest = hashlib.sha256(f"{key}|{stat.st_size}|{stat.st_mtime_ns}|{MAX_KEYPOINTS}".encode()).hexdigest()
    return digest, IMAGE_CACHE / f"{digest}.npz"


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def existing_feature_cache_aliases():
    """Index prior caches by scene/name; content hashes are checked before reuse."""
    aliases = {}
    for cache_dir in HPATCHES_CACHE_DIRS:
        index = cache_dir.parent / "pair_index.csv"
        if not index.is_file():
            continue
        with index.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                for column in ("image_a", "image_b"):
                    raw = row.get(column, "")
                    if not raw:
                        continue
                    source = PROJECT_ROOT / Path(*Path(raw).parts)
                    if not source.is_file():
                        continue
                    digest, _ = cache_path(source)
                    cached = cache_dir / f"{digest}.npz"
                    if cached.is_file():
                        scene = source.parent.parent.name
                        aliases.setdefault((scene, source.name), []).append((source, cached))
    return aliases


def batch_feats(feats):
    return {k: (v.unsqueeze(0) if torch.is_tensor(v) and v.ndim >= 1 else v)
            for k, v in feats.items()}


def save_npz_atomic(path, **arrays):
    temporary = path.with_name(path.stem + ".partial.npz")
    with temporary.open("wb") as f:
        np.savez_compressed(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)


def main():
    if not PAIR_LIST.is_file():
        raise FileNotFoundError(PAIR_LIST)
    rows = pair_rows()
    if len(rows) != 1500:
        raise ValueError(f"Expected 1500 official MegaDepth-1500 pairs, found {len(rows)}")
    counts = {s: sum(r["scene"] == s for r in rows) for s in ("0015", "0022")}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_CACHE.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2026)
    extractor = ALIKED(model_name="aliked-n16", max_num_keypoints=MAX_KEYPOINTS).eval().to(device)
    matcher = LightGlue(features="aliked").eval().to(device)
    memory = OrderedDict()
    stats = {"reused_saved_cache": 0, "extracted_images": 0, "loaded_geometry_cache": 0}
    aliases = existing_feature_cache_aliases()
    verified_aliases = {}

    def get_image(path_text):
        path = Path(path_text)
        key = str(path.resolve())
        if key in memory:
            memory.move_to_end(key)
            return memory[key]
        digest, disk = cache_path(path)
        source_cache = None
        if disk.is_file():
            try:
                with np.load(disk, allow_pickle=False) as z:
                    feats = {name[6:]: torch.from_numpy(z[name]).to(device)
                             for name in z.files if name.startswith("feat__")}
                    points = z["points"].astype(np.float64)
                source_cache = disk
                stats["loaded_geometry_cache"] += 1
                item = {"feats": feats, "points": points}
            except (OSError, ValueError, EOFError, zipfile.BadZipFile):
                try:
                    disk.unlink(missing_ok=True)
                except OSError:
                    # OneDrive or antivirus may temporarily hold a bad partial
                    # archive open; recover to a separate cache filename.
                    disk = IMAGE_CACHE / f"{digest}.recovered.npz"
        if source_cache is None:
            for cache_dir in HPATCHES_CACHE_DIRS:
                candidate = cache_dir / f"{digest}.npz"
                if candidate.is_file():
                    source_cache = candidate
                    break
        if source_cache is None:
            alias_key = (path.parent.name, path.name)
            for source_path, candidate in aliases.get(alias_key, []):
                cache_key = str(candidate)
                if cache_key not in verified_aliases:
                    verified_aliases[cache_key] = (
                        source_path.stat().st_size == path.stat().st_size
                        and file_sha256(source_path) == file_sha256(path)
                    )
                if verified_aliases[cache_key]:
                    source_cache = candidate
                    break
        if source_cache is not None and source_cache != disk:
            try:
                with np.load(source_cache, allow_pickle=False) as z:
                    feats = {name[6:]: torch.from_numpy(z[name]).to(device)
                             for name in z.files if name.startswith("feat__")}
                    item = {"feats": feats, "points": z["points"].astype(np.float64)}
                save_npz_atomic(disk, **{f"feat__{k}": v.detach().cpu().numpy()
                                        for k, v in item["feats"].items()},
                                points=item["points"])
                stats["reused_saved_cache"] += 1
            except (OSError, ValueError, EOFError, zipfile.BadZipFile):
                source_cache = None
        if source_cache is None:
            tensor = load_image(key).to(device)
            with torch.inference_mode():
                feats = rbd(extractor.extract(tensor))
            item = {"feats": feats,
                    "points": feats["keypoints"].detach().cpu().numpy().astype(np.float64).reshape(-1, 2)}
            save_npz_atomic(disk,
                            **{f"feat__{k}": v.detach().cpu().numpy() for k, v in feats.items()
                               if torch.is_tensor(v)},
                            points=item["points"])
            stats["extracted_images"] += 1
        memory[key] = item
        if len(memory) > LRU_SIZE:
            memory.popitem(last=False)
        return item

    fields = ["row_index", "source_line", "scene", "image_a", "image_b", "match_count",
              "fundamental_matrix_estimation_success", "method", "ransac_inlier_count",
              "valid_sampson_errors", "auc_at_1px", "auc_at_3px", "auc_at_5px",
              "median_sampson_error_px", "failure_reason"]
    saved = {}
    if CHECKPOINT_CSV.is_file():
        with CHECKPOINT_CSV.open(newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                try:
                    saved[int(r["row_index"])] = r
                except (ValueError, KeyError):
                    pass
    results = list(saved.values())
    start = time.time()
    for i, row in enumerate(rows):
        if i in saved:
            continue
        base = {**row, "match_count": 0, "fundamental_matrix_estimation_success": False,
                "method": "", "ransac_inlier_count": 0, "valid_sampson_errors": 0,
                "auc_at_1px": "", "auc_at_3px": "", "auc_at_5px": "",
                "median_sampson_error_px": "", "failure_reason": ""}
        try:
            a, b = get_image(row["image_a"]), get_image(row["image_b"])
            with torch.inference_mode():
                out = rbd(matcher({"image0": batch_feats(a["feats"]),
                                   "image1": batch_feats(b["feats"])}))
            matches = out["matches"].detach().cpu().numpy().astype(np.int64).reshape(-1, 2)
            base["match_count"] = len(matches)
            if len(matches) < 8:
                base["failure_reason"] = "fewer than 8 LightGlue matches"
            else:
                p0, p1 = a["points"][matches[:, 0]], b["points"][matches[:, 1]]
                F, mask, method = fit_F(p0, p1)
                if F is None:
                    base["failure_reason"] = "fundamental matrix estimation failed"
                else:
                    errors = sampson(F, p0, p1)
                    errors = errors[np.isfinite(errors)]
                    base.update({"fundamental_matrix_estimation_success": True, "method": method,
                                 "ransac_inlier_count": int(mask.sum()),
                                 "valid_sampson_errors": len(errors),
                                 "median_sampson_error_px": float(np.median(errors)) if len(errors) else ""})
                    for tau in THRESHOLDS:
                        base[f"auc_at_{int(tau)}px"] = auc(errors, tau) if len(errors) else ""
                    if not len(errors):
                        base["failure_reason"] = "no finite Sampson errors"
        except Exception as exc:
            base["failure_reason"] = repr(exc)
        results.append(base)
        if (i + 1) % CHECKPOINT_EVERY == 0 or i + 1 == len(rows):
            results.sort(key=lambda x: int(x["row_index"]))
            with CHECKPOINT_CSV.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(results)
            print(f"Processed {i+1}/1500; memory cache={len(memory)}; reused={stats['reused_saved_cache']}; "
                  f"new extraction={stats['extracted_images']}; elapsed={time.time()-start:.1f}s", flush=True)

    results.sort(key=lambda x: int(x["row_index"]))
    with RESULTS_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    summary = {
        "dataset": "Official MegaDepth-1500 pairs.txt, restricted to scenes 0015 and 0022",
        "pair_count": len(rows), "pair_count_by_scene": counts,
        "protocol": "ALIKED aliked-n16 (2048 max keypoints) + LightGlue; F fitted to each pair's same LightGlue matches using USAC_MAGSAC, FM_RANSAC fallback; Sampson error evaluated on all matches; per-pair normalized empirical-CDF AUC then averaged across valid pairs.",
        "auc_definition": "AUC@tau = integral_0^tau C(t)dt/tau, where C(t) is the fraction of matched pairs with Sampson error <= t; range 0-1.",
        "fundamental_matrix_threshold_px": 1.5, "confidence": 0.999, "max_iterations": 10000,
        "device": str(device), "opencv_version": cv2.__version__, "torch_version": torch.__version__,
        "unique_image_count": len({r[k] for r in rows for k in ("image_a", "image_b")}),
        "feature_cache_files": len(list(IMAGE_CACHE.glob("*.npz"))), "aggregates": {},
        "limitation": "Estimated-F self-consistency only: F is fitted and scored on the same matches. This is not independent ground-truth correspondence accuracy.",
    }
    for scene in ("0015", "0022", "overall"):
        group = results if scene == "overall" else [r for r in results if r["scene"] == scene]
        metrics = {"n_pairs": len(group),
                   "n_valid_F": sum(str(r["fundamental_matrix_estimation_success"]).lower() in ("true", "1") for r in group),
                   "n_failed_F": sum(str(r["fundamental_matrix_estimation_success"]).lower() not in ("true", "1") for r in group),
                   "mean_matches": float(np.mean([int(r["match_count"]) for r in group])) if group else None,
                   "metrics": {}}
        for tau in THRESHOLDS:
            key = f"auc_at_{int(tau)}px"
            vals = np.asarray([float(r[key]) for r in group if r.get(key) not in ("", None)], dtype=float)
            metrics["metrics"][key] = {"n_valid": int(len(vals)),
                                      "mean": float(np.mean(vals)) if len(vals) else None,
                                      "std": float(np.std(vals)) if len(vals) else None,
                                      "median": float(np.median(vals)) if len(vals) else None}
        summary["aggregates"][scene] = metrics
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved per-pair results: {RESULTS_CSV}\nSaved summary: {SUMMARY_JSON}", flush=True)


if __name__ == "__main__":
    main()
