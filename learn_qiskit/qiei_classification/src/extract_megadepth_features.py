"""Extract pair features for the fixed MegaDepth pilot using ALIKED/LightGlue/QIEI."""
from __future__ import annotations

import csv
import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

from megadepth_common import (CONVENTIONAL_COLUMNS, DATA_ROOT, FEATURE_GROUPS, OUTPUT_DIR, PROJECT_ROOT,
                              QIEI_COLUMNS, SEED, load_plan, validate_plan, aggregate_qiei,
                              qiei_for_offset)

LOG_PATH = OUTPUT_DIR / "feature_extraction.log"
CACHE_DIR = OUTPUT_DIR / "image_cache"
MAX_KEYPOINTS = 2048
F_THRESHOLD = 1.5
F_CONFIDENCE = 0.999
F_MAX_ITERS = 10000


def _require_runtime():
    try:
        import cv2
        import torch
        from lightglue import ALIKED, LightGlue
        from lightglue.utils import ImagePreprocessor, load_image, rbd
    except Exception as exc:
        raise RuntimeError("Feature extraction requires the notebook environment with torch, OpenCV, and the local LightGlue package") from exc
    return cv2, torch, ALIKED, LightGlue, ImagePreprocessor, load_image, rbd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("development", "megadepth1500"), default="development")
    parser.add_argument("--manifest-path", type=Path, default=None,
                        help="Optional explicit pair CSV; when set, overrides the built-in dataset manifest.")
    parser.add_argument("--image-root", type=Path, default=None,
                        help="Root used to resolve paths in --manifest-path (defaults to the project root).")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Output directory for this extraction run; defaults preserve existing behavior.")
    args = parser.parse_args()
    if args.manifest_path is not None:
        out_dir = (args.output_dir or (PROJECT_ROOT / "outputs" / "custom_megadepth_features")).resolve()
        image_root = (args.image_root or PROJECT_ROOT).resolve()
        if not args.manifest_path.is_file():
            raise FileNotFoundError(f"Pair manifest not found: {args.manifest_path}")
        with args.manifest_path.open(newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError(f"Pair manifest is empty: {args.manifest_path}")
        required = {"image_a", "image_b", "label"}
        if not required.issubset(rows[0]):
            raise ValueError(f"Custom manifest lacks required columns: {sorted(required - set(rows[0]))}")
        for row_i, row in enumerate(rows):
            try:
                row["label"] = str(int(row["label"]))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Custom manifest row {row_i} has a missing/invalid binary label") from exc
            for key in ("image_a", "image_b"):
                path = image_root / Path(*Path(row[key]).parts)
                if not path.is_file():
                    raise FileNotFoundError(f"Custom manifest image missing at row {row_i}: {path}")
    elif args.dataset == "development":
        out_dir, image_root = OUTPUT_DIR, DATA_ROOT
        report = validate_plan(check_images=True)
        if not report["plan_valid"]:
            raise RuntimeError("MegaDepth plan validation failed: " + "; ".join(report["errors"]))
        if not report["images_ready"]:
            raise FileNotFoundError(
                f"Feature extraction stopped: {report['missing_image_count']} of "
                f"{report['unique_required_images']} development images are missing. "
                f"First missing paths (relative to {DATA_ROOT}): {report['missing_image_examples']}"
            )
        rows, _ = load_plan()
    else:
        out_dir = PROJECT_ROOT / "outputs" / "megadepth1500_experiment" / "features"
        image_root = PROJECT_ROOT
        manifest = PROJECT_ROOT / "outputs" / "megadepth1500_experiment" / "training_pairs.csv"
        if not manifest.is_file():
            raise FileNotFoundError("Run src/prepare_megadepth1500_training.py before benchmark feature extraction")
        with manifest.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        missing = [r[k] for r in rows for k in ("image_a", "image_b")
                   if not (image_root / Path(*Path(r[k]).parts)).is_file()]
        if missing:
            raise FileNotFoundError(f"Benchmark pair manifest references {len(missing)} missing image paths; first: {missing[:10]}")
    log_path, cache_dir = out_dir / "feature_extraction.log", out_dir / "image_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=log_path, level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", encoding="utf-8")

    cv2, torch, ALIKED, LightGlue, ImagePreprocessor, load_image, rbd = _require_runtime()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info("Extraction started; device=%s, seed=%d", device, SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    extractor = ALIKED(model_name="aliked-n16", max_num_keypoints=MAX_KEYPOINTS).eval().to(device)
    matcher = LightGlue(features="aliked").eval().to(device)
    preprocessor = ImagePreprocessor(**extractor.preprocess_conf)
    cache: dict[str, dict] = {}

    def image_features(rel_path: str) -> dict:
        path = image_root / Path(*Path(rel_path).parts)
        key = str(path.resolve())
        if key in cache:
            return cache[key]
        # Persistent cache is keyed by path, file size and modification timestamp.
        stat = path.stat()
        import hashlib
        cache_key = hashlib.sha256(f"{key}|{stat.st_size}|{stat.st_mtime_ns}|{MAX_KEYPOINTS}".encode()).hexdigest()
        disk = cache_dir / f"{cache_key}.npz"
        if disk.is_file():
            z = np.load(disk, allow_pickle=False)
            feats = {name[6:]: torch.from_numpy(z[name]).to(device)
                     for name in z.files if name.startswith("feat__")}
            item = {"feats": feats, "points": z["points"], "scores": z["scores"],
                    "offsets": z["offsets"], "shape": tuple(z["shape"]),
                    "spectra": np.full((len(z["points"]), 16), np.nan),
                    "entropy": np.full(len(z["points"]), np.nan)}
            cache[key] = item
            return item
        tensor = load_image(key).to(device)
        with torch.inference_mode():
            feats = rbd(extractor.extract(tensor))
            batch = tensor.unsqueeze(0) if tensor.ndim == 3 else tensor
            proc, scale = preprocessor(batch)
            fmap, _ = extractor.extract_dense_map(proc)
            kp = feats["keypoints"]
            kp_batch = kp.unsqueeze(0) if kp.ndim == 2 else kp
            proc_kp = (kp_batch + 0.5) * scale[None, None, :] - 0.5
            size = torch.tensor(proc.shape[-2:][::-1], device=device, dtype=proc_kp.dtype)
            norm_kp = 2.0 * proc_kp / (size[None, None, :] - 1.0) - 1.0
            _, offsets = extractor.desc_head(fmap, norm_kp)
        bgr = cv2.imread(key, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"OpenCV could not decode {path}")
        points = feats["keypoints"].detach().cpu().numpy().astype(np.float64).reshape(-1, 2)
        scores = feats.get("keypoint_scores", torch.ones(len(feats["keypoints"]))).detach().cpu().numpy().reshape(-1)
        offsets = offsets[0].detach().cpu().numpy().astype(np.float64)
        if offsets.shape != (len(points), 16, 2):
            raise ValueError(f"Unexpected ALIKED SDDH offset shape for {path}: {offsets.shape}")
        item = {"feats": feats, "points": points, "scores": scores, "offsets": offsets,
                "shape": bgr.shape[:2], "spectra": np.full((len(points), 16), np.nan),
                "entropy": np.full(len(points), np.nan)}
        cache_dir.mkdir(parents=True, exist_ok=True)
        payload = {"points": points, "scores": scores, "offsets": offsets,
                   "shape": np.asarray(bgr.shape[:2])}
        for name, value in feats.items():
            if torch.is_tensor(value):
                payload[f"feat__{name}"] = value.detach().cpu().numpy()
        np.savez_compressed(disk, **payload)
        cache[key] = item
        return item

    def cached_qiei(item, index):
        index = int(index)
        if not np.isfinite(item["entropy"][index]):
            spec, ent = qiei_for_offset(item["offsets"][index])
            item["spectra"][index], item["entropy"][index] = spec, ent
        return item["spectra"][index], float(item["entropy"][index])

    def coverage(points, mask, shape, grid=4):
        selected = points[mask]
        if len(selected) == 0:
            return 0.0
        h, w = shape
        gx = np.clip((selected[:, 0] / max(w, 1) * grid).astype(int), 0, grid - 1)
        gy = np.clip((selected[:, 1] / max(h, 1) * grid).astype(int), 0, grid - 1)
        return len(set(zip(gx.tolist(), gy.tolist()))) / float(grid * grid)

    def features(row):
        a, b = image_features(row["image_a"]), image_features(row["image_b"])
        def batch_features(feats):
            return {k: (v.unsqueeze(0) if torch.is_tensor(v) and v.ndim >= 1 else v) for k, v in feats.items()}
        with torch.inference_mode():
            out = rbd(matcher({"image0": batch_features(a["feats"]), "image1": batch_features(b["feats"])}))
        matches = out["matches"].detach().cpu().numpy().astype(np.int64).reshape(-1, 2)
        conf = out.get("scores")
        conf = conf.detach().cpu().numpy().astype(float).reshape(-1) if conf is not None else np.full(len(matches), np.nan)
        p0 = a["points"][matches[:, 0]] if len(matches) else np.empty((0, 2))
        p1 = b["points"][matches[:, 1]] if len(matches) else np.empty((0, 2))
        mask, sampson = np.zeros(len(matches), dtype=bool), np.full(len(matches), np.nan)
        F = None
        if len(matches) >= 8:
            method = getattr(cv2, "USAC_MAGSAC", cv2.FM_RANSAC)
            try:
                F, raw = cv2.findFundamentalMat(p0.astype(np.float32), p1.astype(np.float32), method, F_THRESHOLD, F_CONFIDENCE, F_MAX_ITERS)
            except TypeError:
                F, raw = cv2.findFundamentalMat(p0.astype(np.float32), p1.astype(np.float32), method, F_THRESHOLD, F_CONFIDENCE)
            if F is not None and np.asarray(F).shape == (3, 3) and raw is not None and np.asarray(raw).size == len(matches):
                F = np.asarray(F, dtype=float)
                if np.isfinite(F).all() and np.linalg.norm(F) > 1e-12:
                    mask = np.asarray(raw).reshape(-1).astype(bool)
                    x0, x1 = np.column_stack((p0, np.ones(len(p0)))), np.column_stack((p1, np.ones(len(p1))))
                    Fx0, Ftx1 = (F @ x0.T).T, (F.T @ x1.T).T
                    num = np.sum(x1 * Fx0, axis=1)
                    den = np.sqrt(Fx0[:, 0]**2 + Fx0[:, 1]**2 + Ftx1[:, 0]**2 + Ftx1[:, 1]**2)
                    valid = den > 1e-12
                    sampson[valid] = np.abs(num[valid]) / den[valid]
        inlier_errors = sampson[mask & np.isfinite(sampson)]
        finite_conf = conf[np.isfinite(conf)]
        base = [len(a["points"]), len(b["points"]), len(matches),
                float(finite_conf.mean()) if len(finite_conf) else np.nan,
                float(finite_conf.std()) if len(finite_conf) else np.nan,
                int(mask.sum()), float(mask.mean()) if len(mask) else 0.0,
                float(np.median(inlier_errors)) if len(inlier_errors) else np.nan,
                coverage(p0, mask, a["shape"]), coverage(p1, mask, b["shape"])]
        spectra_a, spectra_b, ents_a, ents_b = [], [], [], []
        for ia, ib in matches:
            sa, ea = cached_qiei(a, ia); sb, eb = cached_qiei(b, ib)
            spectra_a.append(sa); spectra_b.append(sb); ents_a.append(ea); ents_b.append(eb)
        q = aggregate_qiei((spectra_a, spectra_b), (ents_a, ents_b))
        return dict(zip(CONVENTIONAL_COLUMNS, base)) | q

    X = {name: np.full((len(rows), len(cols)), np.nan, dtype=np.float64) for name, cols in FEATURE_GROUPS.items()}
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    metadata_fields = list(rows[0].keys())
    start = time.time()
    for index, row in enumerate(rows):
        try:
            feat = features(row)
            for name, cols in FEATURE_GROUPS.items():
                X[name][index] = [feat[col] for col in cols]
            if (index + 1) % 25 == 0 or index + 1 == len(rows):
                print(f"Extracted {index + 1}/{len(rows)}; cached images={len(cache)}; elapsed={time.time()-start:.1f}s")
        except Exception:
            logging.exception("Failed pair row %d (%s, %s)", index, row["image_a"], row["image_b"])
            raise

    # Persist feature matrices and labels separately from pair metadata.
    splits = [r.get("partition", r.get("split", "")) for r in rows]
    np.savez_compressed(out_dir / "feature_matrices.npz", **X)
    np.savez_compressed(out_dir / "labels.npz", labels=labels, split=np.asarray(splits))
    with (out_dir / "pair_index.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=metadata_fields); writer.writeheader(); writer.writerows(rows)
    config = {"seed": SEED, "device": str(device), "extractor": "ALIKED aliked-n16", "max_keypoints": MAX_KEYPOINTS,
              "matcher": "LightGlue features=aliked", "geometry": "OpenCV USAC_MAGSAC (fallback FM_RANSAC)",
              "fundamental_threshold_px": F_THRESHOLD, "confidence": F_CONFIDENCE, "max_iterations": F_MAX_ITERS,
              "QIEI": "Existing 8-qubit diagonal phase state/reduced-spectrum calculation, classically simulated",
              "image_cache": str(cache_dir), "feature_groups": FEATURE_GROUPS,
              "dataset": args.dataset, "row_count": len(rows)}
    (out_dir / "feature_schema.json").write_text(json.dumps({"feature_groups": FEATURE_GROUPS, "features_are_pair_level": True,
       "metadata_excluded_from_X": metadata_fields, "matrix_rows_align_with": "pair_index.csv row order and labels.npz"}, indent=2), encoding="utf-8")
    (out_dir / "extraction_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Saved feature matrices, labels, pair metadata, schema, and config to {out_dir}")


if __name__ == "__main__":
    main()
