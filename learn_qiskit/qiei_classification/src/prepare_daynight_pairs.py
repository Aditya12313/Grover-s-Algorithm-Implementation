"""Create a balanced, sequence-disjoint DNIM scene-pair classification manifest."""
from __future__ import annotations

import csv
import json
import random
from collections import Counter
from datetime import datetime
from itertools import combinations
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_ROOT = PROJECT_ROOT / "data" / "day_and_night_dataset"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "daynight_classification"
MANIFEST_PATH = OUTPUT_DIR / "pairs.csv"
SUMMARY_PATH = OUTPUT_DIR / "pair_plan_summary.json"
SEED = 20261122
FOLD_COUNT = 3
PAIRS_PER_FOLD = 1044
POSITIVE_TIME_GAP_HOURS = 6.0


def load_sequences():
    sequences = {}
    for folder in sorted(p for p in IMAGE_ROOT.iterdir() if p.is_dir()):
        images = []
        for path in sorted(folder.glob("*")):
            if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            try:
                captured = datetime.strptime(path.stem, "%Y%m%d_%H%M%S")
            except ValueError as exc:
                raise ValueError(f"Expected timestamped image filename, got {path.name}") from exc
            images.append((path, captured))
        if len(images) >= 2:
            sequences[folder.name] = images
    if len(sequences) < FOLD_COUNT * 2:
        raise ValueError(f"Need at least {FOLD_COUNT * 2} scene folders; found {len(sequences)}")
    return sequences


def allocate_folds(scene_ids, rng):
    ids = list(scene_ids)
    rng.shuffle(ids)
    folds = [[] for _ in range(FOLD_COUNT)]
    for index, scene_id in enumerate(ids):
        folds[index % FOLD_COUNT].append(scene_id)
    return [sorted(fold) for fold in folds]


def sample_positive(scene_id, images, count, rng):
    candidates = []
    for (path_a, time_a), (path_b, time_b) in combinations(images, 2):
        gap = abs((time_a - time_b).total_seconds()) / 3600.0
        if gap >= POSITIVE_TIME_GAP_HOURS:
            candidates.append((path_a, time_a, path_b, time_b, gap))
    if len(candidates) < count:
        raise ValueError(f"Scene {scene_id} has only {len(candidates)} positive candidates")
    selected = rng.sample(candidates, count)
    return [{
        "image_a_path": a, "image_b_path": b,
        "sequence_a": scene_id, "sequence_b": scene_id,
        "label": 1, "pair_type": "same_sequence_time_separated",
        "time_gap_hours": round(gap, 3),
    } for a, _, b, _, gap in selected]


def sample_negative(fold_scenes, sequences, count, rng):
    scene_pairs = list(combinations(fold_scenes, 2))
    if not scene_pairs:
        raise ValueError("A fold needs at least two scenes to form negative pairs")
    selected, used = [], set()
    attempts = 0
    limit = count * 100
    while len(selected) < count and attempts < limit:
        attempts += 1
        scene_a, scene_b = rng.choice(scene_pairs)
        path_a, _ = rng.choice(sequences[scene_a])
        path_b, _ = rng.choice(sequences[scene_b])
        key = tuple(sorted((str(path_a.resolve()), str(path_b.resolve()))))
        if key in used:
            continue
        used.add(key)
        selected.append({
            "image_a_path": path_a, "image_b_path": path_b,
            "sequence_a": scene_a, "sequence_b": scene_b,
            "label": 0, "pair_type": "different_sequences",
            "time_gap_hours": "",
        })
    if len(selected) != count:
        raise RuntimeError(f"Could only sample {len(selected)}/{count} unique negative pairs")
    return selected


def main():
    if not IMAGE_ROOT.is_dir():
        raise FileNotFoundError(f"Image root not found: {IMAGE_ROOT}")
    rng = random.Random(SEED)
    sequences = load_sequences()
    folds = allocate_folds(list(sequences), rng)
    per_class = PAIRS_PER_FOLD // 2
    if PAIRS_PER_FOLD % 2:
        raise ValueError("PAIRS_PER_FOLD must be even for balanced classes")

    rows = []
    for fold_index, scene_ids in enumerate(folds, start=1):
        fold_rng = random.Random(SEED + fold_index)
        positive_candidates = []
        base_count, remainder = divmod(per_class, len(scene_ids))
        for scene_index, scene_id in enumerate(scene_ids):
            scene_count = base_count + int(scene_index < remainder)
            if scene_count:
                positive_candidates.extend(
                    sample_positive(scene_id, sequences[scene_id], scene_count, fold_rng)
                )
        negative_pairs = sample_negative(scene_ids, sequences, per_class, fold_rng)
        group = positive_candidates + negative_pairs
        fold_rng.shuffle(group)
        partition = f"fold_{fold_index}"
        for row_index, item in enumerate(group):
            a = item.pop("image_a_path")
            b = item.pop("image_b_path")
            row = {
                "pair_id": f"dnim_{fold_index}_{row_index:04d}",
                "partition": partition,
                "image_a": a.resolve().relative_to(PROJECT_ROOT).as_posix(),
                "image_b": b.resolve().relative_to(PROJECT_ROOT).as_posix(),
                "sequence_a": item["sequence_a"],
                "sequence_b": item["sequence_b"],
                # scene is the held-out group identifier used for split audits.
                "scene": partition,
                "label": item["label"],
                "pair_type": item["pair_type"],
                "time_gap_hours": item["time_gap_hours"],
                "source": "DNIM scene-folder identity; timestamp gap used only to sample positives",
            }
            rows.append(row)

    # Check pair-level integrity and ensure each fold contains only its assigned scenes.
    pair_keys = set()
    fold_scene_sets = {f"fold_{i}": set(fold) for i, fold in enumerate(folds, start=1)}
    fold_counts = Counter()
    fold_positive_gaps = {}
    for row in rows:
        key = tuple(sorted((row["image_a"], row["image_b"])))
        if key in pair_keys:
            raise ValueError(f"Duplicate pair in manifest: {key}")
        pair_keys.add(key)
        fold_counts[(row["partition"], int(row["label"]))] += 1
        allowed = fold_scene_sets[row["partition"]]
        if row["sequence_a"] not in allowed or row["sequence_b"] not in allowed:
            raise ValueError(f"Sequence leakage inside {row['partition']}: {row}")
        if int(row["label"]) == 1 and row["sequence_a"] != row["sequence_b"]:
            raise ValueError(f"Invalid positive pair: {row}")
        if int(row["label"]) == 0 and row["sequence_a"] == row["sequence_b"]:
            raise ValueError(f"Invalid negative pair: {row}")
    for fold_index in range(1, FOLD_COUNT + 1):
        fold = f"fold_{fold_index}"
        gaps = [float(r["time_gap_hours"]) for r in rows
                if r["partition"] == fold and int(r["label"]) == 1]
        fold_positive_gaps[fold] = {
            "min_hours": min(gaps), "median_hours": sorted(gaps)[len(gaps)//2],
            "max_hours": max(gaps),
        }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as f:
        fields = list(rows[0])
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "dataset": "Kaggle Day-night Dataset / DNIM image folders",
        "image_root": str(IMAGE_ROOT),
        "scene_count": len(sequences),
        "image_count": sum(map(len, sequences.values())),
        "scene_image_counts": {k: len(v) for k, v in sequences.items()},
        "total_pairs": len(rows),
        "class_counts": {"positive_same_sequence": sum(int(r["label"]) == 1 for r in rows),
                         "negative_different_sequences": sum(int(r["label"]) == 0 for r in rows)},
        "pair_counts_by_fold_and_label": {
            fold: {"positive": fold_counts[(fold, 1)], "negative": fold_counts[(fold, 0)]}
            for fold in fold_scene_sets
        },
        "sequence_folds": {fold: sorted(scenes) for fold, scenes in fold_scene_sets.items()},
        "positive_time_gap_hours": fold_positive_gaps,
        "seed": SEED,
        "positive_definition": "same sequence folder, sampled with at least a 6-hour filename-timestamp gap",
        "negative_definition": "different sequence folders, both within the same sequence-disjoint fold",
        "validation": "No sequence occurs in more than one fold; pairs never cross fold boundaries; class-balanced 3-fold manifest.",
        "limitation": "Folder identity supplies scene labels. This manifest does not use ground-truth day/night metadata or guarantee that every positive crosses a day/night boundary.",
        "manifest": str(MANIFEST_PATH),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
