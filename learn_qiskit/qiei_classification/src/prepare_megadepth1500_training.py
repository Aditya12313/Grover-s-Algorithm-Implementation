"""Create a reproducible pair-level holdout from the available 0015/0022 subset.

This consumes the former external evaluation scenes for model fitting. Outputs
must therefore be reported as within-subset validation, never as external test.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from sklearn.model_selection import train_test_split

from megadepth_common import PROJECT_ROOT, SEED

SOURCE = PROJECT_ROOT / "data" / "megadepth_1500" / "labels" / "megadepth_1500_labeled_pairs.csv"
IMAGE_ROOT = PROJECT_ROOT
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "megadepth1500_experiment"
OUTPUT_CSV = OUTPUT_DIR / "training_pairs.csv"


def main():
    rows = list(csv.DictReader(SOURCE.open(newline="", encoding="utf-8")))
    if not rows:
        raise ValueError(f"No labeled rows in {SOURCE}")
    counts = Counter(int(r["label"]) for r in rows)
    if set(counts) != {0, 1} or counts[0] != counts[1]:
        raise ValueError(f"Expected a balanced binary source manifest; got {dict(counts)}")
    required = set()
    seen_pairs = set()
    for row in rows:
        label, overlap = int(row["label"]), float(row["overlap"])
        if (label == 0 and not 0.10 <= overlap < 0.30) or (label == 1 and not 0.50 <= overlap <= 0.70):
            raise ValueError(f"Label/overlap mismatch: {row}")
        if row["scene"] not in {"0015", "0022"}:
            raise ValueError(f"Unexpected scene in benchmark manifest: {row['scene']}")
        a, b = row["image_a"], row["image_b"]
        key = tuple(sorted((a.casefold(), b.casefold())))
        if key in seen_pairs:
            raise ValueError(f"Duplicate unordered image pair: {key}")
        seen_pairs.add(key)
        required.update((a, b))
    missing = [p for p in sorted(required) if not (IMAGE_ROOT / Path(*Path(p).parts)).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} source image paths are missing; first: {missing[:10]}")

    indices = list(range(len(rows)))
    y = [int(r["label"]) for r in rows]
    train_idx, val_idx = train_test_split(indices, test_size=0.20, random_state=SEED, stratify=y)
    train_images = {rows[i][key].casefold() for i in train_idx for key in ("image_a", "image_b")}
    val_images = {rows[i][key].casefold() for i in val_idx for key in ("image_a", "image_b")}
    for i, row in enumerate(rows):
        row["partition"] = "train" if i in set(train_idx) else "validation"
        row["pair_id"] = f"md1500_{i:04d}"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[*rows[0].keys()]); writer.writeheader(); writer.writerows(rows)
    summary = {
        "source": str(SOURCE), "rows": len(rows), "unique_unordered_pairs": len(seen_pairs),
        "label_counts": {str(k): v for k, v in counts.items()}, "unique_images": len(required),
        "partition_counts": {"train": len(train_idx), "validation": len(val_idx)},
        "partition_label_counts": {
            "train": {str(k): v for k, v in Counter(int(rows[i]["label"]) for i in train_idx).items()},
            "validation": {str(k): v for k, v in Counter(int(rows[i]["label"]) for i in val_idx).items()},
        },
        "seed": SEED,
        "protocol": "stratified pair-level random holdout within scene 0022; same scene and some images occur in both partitions",
        "shared_image_count_between_partitions": len(train_images & val_images),
        "train_unique_images": len(train_images), "validation_unique_images": len(val_images),
        "independent_external_test_remains": False,
        "limitations": [
            "The available data are the MegaDepth-1500 benchmark scenes and are now used for fitting/model selection.",
            "Only scene 0022 has both classes in the existing balanced labeled manifest.",
            "This pair-level holdout is not scene-disjoint; images are shared across train and validation, so scores can be optimistic.",
            "There is no untouched external evaluation after this redesign.",
        ],
        "excluded": "0.30 <= overlap < 0.50 intermediate pairs",
    }
    (OUTPUT_DIR / "split_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved split manifest: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
