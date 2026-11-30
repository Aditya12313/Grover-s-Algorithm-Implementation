from pathlib import Path
import csv, json, time
import numpy as np
import cv2
import torch
from lightglue import ALIKED, LightGlue
from lightglue.utils import load_image, rbd

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "pairs.csv"
OUT = ROOT / "classification_outputs"
CHECKPOINT = OUT / "epipolar_auc_3132_checkpoint.csv"
RESULTS_CSV = OUT / "epipolar_auc_3132_results.csv"
AGGREGATE_JSON = OUT / "epipolar_auc_3132_aggregate.json"
MAX_KEYPOINTS = 2048
THRESHOLDS = (1.0, 3.0, 5.0)
CHECKPOINT_EVERY = 50

with MANIFEST.open(newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
if len(rows) != 3132:
    raise ValueError(f"Expected 3132 manifest pairs, found {len(rows)}")
for i, row in enumerate(rows):
    row["row_index"] = i
    row["label"] = int(row["label"])
    for col in ("image_a", "image_b"):
        row[col] = str(Path(row[col]).resolve())
        if not Path(row[col]).is_file():
            raise FileNotFoundError(row[col])

def homogeneous(points):
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return np.column_stack((p, np.ones(len(p), dtype=np.float64)))

def valid_F(F):
    if F is None:
        return False
    F = np.asarray(F, dtype=np.float64)
    if F.shape != (3, 3) or not np.isfinite(F).all():
        return False
    sv = np.linalg.svd(F, compute_uv=False)
    return bool(sv[0] > 1e-12 and sv[1] > sv[0] * 1e-10 and sv[2] <= sv[0] * 1e-5)

def sampson(F, p0, p1, eps=1e-12):
    if not valid_F(F):
        raise ValueError("Invalid fundamental matrix")
    x0, x1 = homogeneous(p0), homogeneous(p1)
    Fx0, Ftx1 = (F @ x0.T).T, (F.T @ x1.T).T
    numerator = np.sum(x1 * Fx0, axis=1) ** 2
    denominator = Fx0[:, 0] ** 2 + Fx0[:, 1] ** 2 + Ftx1[:, 0] ** 2 + Ftx1[:, 1] ** 2
    errors = np.full(len(x0), np.nan, dtype=np.float64)
    ok = np.isfinite(numerator) & np.isfinite(denominator) & (denominator > eps)
    errors[ok] = np.sqrt(numerator[ok] / denominator[ok])
    errors[~np.isfinite(errors)] = np.nan
    return errors

def auc(errors, tau):
    e = np.asarray(errors, dtype=np.float64)
    e = e[np.isfinite(e) & (e >= 0)]
    if not len(e):
        return None
    jumps = np.unique(e[(e > 0) & (e < tau)])
    x = np.concatenate(([0.0], jumps, [float(tau)]))
    area = sum(float(np.count_nonzero(e <= left)) / len(e) * (right-left)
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
                F, mask = cv2.findFundamentalMat(p0.astype(np.float32), p1.astype(np.float32), method, 1.5, 0.999, 10000)
            except TypeError:
                F, mask = cv2.findFundamentalMat(p0.astype(np.float32), p1.astype(np.float32), method, 1.5, 0.999)
        except cv2.error:
            continue
        if valid_F(F) and mask is not None and np.asarray(mask).size == len(p0):
            return np.asarray(F, dtype=np.float64), np.asarray(mask).reshape(-1).astype(bool), name
    return None, np.zeros(len(p0), dtype=bool), None

def write_rows(path, result_rows):
    fields = ["row_index", "image_a", "image_b", "sequence_a", "sequence_b", "label", "difficulty_tier", "split",
              "match_count", "fundamental_matrix_estimation_success", "method", "ransac_inlier_count", "valid_sampson_errors",
              "auc_at_1px", "auc_at_3px", "auc_at_5px", "median_sampson_error_px", "failure_reason"]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(result_rows)

saved = {}
if CHECKPOINT.exists():
    with CHECKPOINT.open(newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                saved[int(r["row_index"])] = r
            except (ValueError, KeyError):
                pass
print(f"Checkpoint rows available: {len(saved)}/3132", flush=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
extractor = ALIKED(model_name="aliked-n16", max_num_keypoints=MAX_KEYPOINTS).eval().to(device)
matcher = LightGlue(features="aliked").eval().to(device)
feature_cache = {}

def get_features(path):
    if path not in feature_cache:
        img = load_image(path).to(device)
        with torch.inference_mode():
            batched = extractor.extract(img)
            feats = rbd(batched)
        feature_cache[path] = {
            "batched": batched,
            "feats": feats,
            "points": feats["keypoints"].detach().cpu().numpy().astype(np.float64).reshape(-1, 2),
        }
    return feature_cache[path]

result_rows = [saved[i] for i in sorted(saved)]
start = time.time()
for index, row in enumerate(rows):
    if index in saved:
        continue
    try:
        a, b = get_features(row["image_a"]), get_features(row["image_b"])
        with torch.inference_mode():
            out = rbd(matcher({"image0": a["batched"], "image1": b["batched"]}))
        matches = out["matches"].detach().cpu().numpy().astype(np.int64).reshape(-1, 2)
        p0 = a["points"][matches[:, 0]] if len(matches) else np.empty((0, 2))
        p1 = b["points"][matches[:, 1]] if len(matches) else np.empty((0, 2))
        base = {"row_index": index, "image_a": row["image_a"], "image_b": row["image_b"],
                "sequence_a": row["sequence_a"], "sequence_b": row["sequence_b"], "label": row["label"],
                "difficulty_tier": row["difficulty_tier"], "split": row["split"], "match_count": len(matches),
                "fundamental_matrix_estimation_success": False, "method": "", "ransac_inlier_count": 0,
                "valid_sampson_errors": 0, "auc_at_1px": "", "auc_at_3px": "", "auc_at_5px": "",
                "median_sampson_error_px": "", "failure_reason": ""}
        if len(matches) < 8:
            base["failure_reason"] = "fewer than 8 LightGlue matches"
        else:
            F, inlier_mask, method = fit_F(p0, p1)
            if F is None:
                base["failure_reason"] = "fundamental matrix estimation failed"
            else:
                errors = sampson(F, p0, p1)
                e = errors[np.isfinite(errors)]
                base.update({"fundamental_matrix_estimation_success": True, "method": method,
                             "ransac_inlier_count": int(inlier_mask.sum()), "valid_sampson_errors": int(len(e)),
                             "median_sampson_error_px": float(np.median(e)) if len(e) else ""})
                for tau in THRESHOLDS:
                    base[f"auc_at_{int(tau)}px"] = auc(e, tau) if len(e) else ""
                if not len(e):
                    base["failure_reason"] = "no finite Sampson errors"
        result_rows.append(base)
    except Exception as exc:
        result_rows.append({"row_index": index, "image_a": row["image_a"], "image_b": row["image_b"],
                            "sequence_a": row["sequence_a"], "sequence_b": row["sequence_b"], "label": row["label"],
                            "difficulty_tier": row["difficulty_tier"], "split": row["split"], "match_count": 0,
                            "fundamental_matrix_estimation_success": False, "method": "", "ransac_inlier_count": 0,
                            "valid_sampson_errors": 0, "auc_at_1px": "", "auc_at_3px": "", "auc_at_5px": "",
                            "median_sampson_error_px": "", "failure_reason": repr(exc)})
    if (index + 1) % CHECKPOINT_EVERY == 0 or index + 1 == len(rows):
        result_rows.sort(key=lambda x: int(x["row_index"]))
        write_rows(CHECKPOINT, result_rows)
        print(f"Geometry {index+1}/3132; cached images={len(feature_cache)}; elapsed={time.time()-start:.1f}s", flush=True)

result_rows.sort(key=lambda x: int(x["row_index"]))
write_rows(RESULTS_CSV, result_rows)

def numeric(row, key):
    try:
        value = float(row.get(key, ""))
        return value if np.isfinite(value) else None
    except (TypeError, ValueError):
        return None

groups = {"overall": result_rows}
for label, name in ((1, "positive_same_sequence"), (0, "negative_different_sequence")):
    groups[name] = [r for r in result_rows if int(r["label"]) == label]
for tier in sorted({r["difficulty_tier"] for r in result_rows}):
    groups[f"tier:{tier}"] = [r for r in result_rows if r["difficulty_tier"] == tier]
aggregate = {
    "pair_count": len(result_rows), "methodology": "ALIKED + LightGlue; per-pair F estimated from the same matches; Sampson-error empirical-CDF AUC; threshold units are original-image pixels",
    "auc_definition": "normalized area under CDF(error) from 0 to tau; not inlier percentage",
    "fundamental_matrix": {"preferred": "USAC_MAGSAC", "fallback": "FM_RANSAC", "threshold_px": 1.5, "max_keypoints": MAX_KEYPOINTS},
    "simulator_device": str(device), "opencv_version": cv2.__version__, "aggregates": {}
}
for name, group in groups.items():
    group_metrics = {"n_pairs": len(group), "n_valid_auc_at_all": 0, "metrics": {}}
    for tau in THRESHOLDS:
        key = f"auc_at_{int(tau)}px"
        values = [x for r in group if (x := numeric(r, key)) is not None]
        group_metrics["metrics"][key] = {"mean": float(np.mean(values)) if values else None,
                                          "std": float(np.std(values)) if values else None,
                                          "median": float(np.median(values)) if values else None,
                                          "n_valid": len(values)}
        if tau == 5.0:
            group_metrics["n_valid_auc_at_all"] = len(values)
    group_metrics["n_failed_F"] = sum(str(r.get("fundamental_matrix_estimation_success", "")).lower() not in ("true", "1") for r in group)
    aggregate["aggregates"][name] = group_metrics
AGGREGATE_JSON.write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
print(json.dumps(aggregate, indent=2), flush=True)
print(f"Saved rows: {RESULTS_CSV}\nSaved aggregate: {AGGREGATE_JSON}", flush=True)
