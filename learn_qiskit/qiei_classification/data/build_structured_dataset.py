from __future__ import annotations
import csv, json, random
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
IMAGE_ROOT = ROOT / 'hpatches_small'
OUT = ROOT / 'outputs' / 'structured_105'
SEED = 2026
TRAIN_FRAC, VAL_FRAC = .625, .1875
TARGET = 3132  # all 1,566 available positive pairs plus 1,566 negatives


def view_index(path: Path) -> int | None:
    return int(path.stem) if path.stem.isdigit() else None


def assign_splits(sequences: list[str]) -> dict[str, str]:
    order = list(sorted(sequences))
    random.Random(SEED).shuffle(order)
    n_train = round(TRAIN_FRAC * len(order))
    n_val = round(VAL_FRAC * len(order))
    result = {s: 'train' for s in order[:n_train]}
    result.update({s: 'validation' for s in order[n_train:n_train+n_val]})
    result.update({s: 'test' for s in order[n_train+n_val:]})
    return result


def orb_score(desc_a, desc_b, matcher):
    if desc_a is None or desc_b is None or len(desc_a) == 0 or len(desc_b) == 0:
        return 0, 0.0
    matches = matcher.match(desc_a, desc_b)
    good = sum(m.distance <= 48 for m in matches)
    denom = max(1, min(len(desc_a), len(desc_b)))
    return int(good), float(good / denom)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    seq_images: dict[str, dict[int, Path]] = {}
    for folder in sorted(p for p in IMAGE_ROOT.iterdir() if p.is_dir()):
        indexed = {idx: path for path in folder.iterdir()
                   if (idx := view_index(path)) is not None and path.suffix.lower() in {'.ppm','.png','.jpg','.jpeg'}}
        if len(indexed) >= 2:
            seq_images[folder.name] = indexed
    sequences = sorted(seq_images)
    if len(sequences) != 105:
        raise RuntimeError(f'Expected 105 identified sequence folders; found {len(sequences)}')
    split = assign_splits(sequences)
    positives = []
    pos_by_split = Counter()
    for seq, indexed in seq_images.items():
        for ia, ib in combinations(sorted(indexed), 2):
            gap = ib - ia
            tier = 'easy_positive' if gap <= 2 else 'hard_positive'
            row = {'image_a': str(indexed[ia].resolve()), 'image_b': str(indexed[ib].resolve()),
                   'sequence_a': seq, 'sequence_b': seq, 'image_index_a': ia, 'image_index_b': ib,
                   'label': 1, 'difficulty_tier': tier, 'pair_type': 'same_sequence',
                   'split': split[seq], 'view_gap': gap,
                   'hardness_score': '',
                   'selection_method': 'same sequence; view-index gap <=2 (easy) or >=3 (hard)'}
            positives.append(row)
            pos_by_split[split[seq]] += 1

    # Candidate negatives are different sequences, same numbered view, and both
    # sequences assigned to the same partition. Rank visual similarity cheaply
    # with HSV histograms, then use ORB mutual correspondences to mine hard ones.
    hsv_hist = {}
    orb_desc = {}
    orb = cv2.ORB_create(nfeatures=400, fastThreshold=12)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    for seq, indexed in seq_images.items():
        for ix, path in indexed.items():
            key = (seq, ix)
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f'Could not decode {path}')
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
            hsv_hist[key] = cv2.normalize(hist, None).reshape(-1).astype(np.float32)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape
            scale = min(1.0, 480.0 / max(h, w))
            if scale < 1.0:
                gray = cv2.resize(gray, (int(round(w*scale)), int(round(h*scale))))
            _, desc = orb.detectAndCompute(gray, None)
            orb_desc[key] = desc

    candidates = []
    for s_a, s_b in combinations(sequences, 2):
        if split[s_a] != split[s_b]:
            continue
        common = sorted(set(seq_images[s_a]) & set(seq_images[s_b]))
        for ix in common:
            ha, hb = hsv_hist[(s_a, ix)], hsv_hist[(s_b, ix)]
            hist_sim = float(np.dot(ha, hb) / max(np.linalg.norm(ha)*np.linalg.norm(hb), 1e-12))
            candidates.append((s_a, s_b, ix, hist_sim))
    if len(candidates) < TARGET // 2:
        raise RuntimeError(f'Insufficient within-split negative candidates: {len(candidates)}')

    # Select broad histogram-similar candidates for local-feature hard-negative
    # mining. The score is mutual ORB matches with Hamming distance <=48,
    # normalized by the smaller keypoint count.
    by_split = defaultdict(list)
    for item in candidates:
        by_split[split[item[0]]].append(item)
    selected_neg = []
    negative_targets = {s: pos_by_split[s] for s in ('train','validation','test')}
    for part in ('train','validation','test'):
        pool = by_split[part]
        n_target = negative_targets[part]
        n_hard = n_target // 2
        n_easy = n_target - n_hard
        hist_ranked = sorted(pool, key=lambda x: x[3], reverse=True)
        shortlist = hist_ranked[:min(len(hist_ranked), max(4000, 8*n_hard))]
        scored = []
        for s_a, s_b, ix, hist_sim in shortlist:
            count, ratio = orb_score(orb_desc[(s_a, ix)], orb_desc[(s_b, ix)], matcher)
            scored.append((s_a, s_b, ix, hist_sim, count, ratio))
        # Greedy caps limit concentration on any one sequence pair and on any
        # one sequence while selecting contrasting hard/easy examples.
        pair_counts, seq_counts = Counter(), Counter()
        used = set()
        def take_order(order, number, tier, method):
            added = 0
            for s_a, s_b, ix, hist_sim, count, ratio in order:
                pair_key = (s_a, s_b)
                if (s_a, s_b, ix) in used or pair_counts[pair_key] >= 4:
                    continue
                if seq_counts[s_a] >= 60 or seq_counts[s_b] >= 60:
                    continue
                used.add((s_a, s_b, ix)); pair_counts[pair_key] += 1
                seq_counts[s_a] += 1; seq_counts[s_b] += 1
                selected_neg.append({'image_a': str(seq_images[s_a][ix].resolve()),
                    'image_b': str(seq_images[s_b][ix].resolve()), 'sequence_a': s_a,
                    'sequence_b': s_b, 'image_index_a': ix, 'image_index_b': ix,
                    'label': 0, 'difficulty_tier': tier, 'pair_type': 'different_sequence_same_index',
                    'split': part, 'view_gap': 0,
                    'hardness_score': ratio,
                    'orb_good_mutual_matches': count, 'hsv_histogram_similarity': hist_sim,
                    'selection_method': method})
                added += 1
                if added >= number: break
            return added
        hard_order = sorted(scored, key=lambda x: (x[5], x[4], x[3]), reverse=True)
        n_got_hard = take_order(hard_order, n_hard, 'hard_negative',
            'different sequences, same view index; top ORB mutual-match score after HSV shortlist')
        easy_order = sorted(scored, key=lambda x: (x[5], x[4], x[3]))
        n_got_easy = take_order(easy_order, n_easy, 'easy_negative',
            'different sequences, same view index; bottom ORB mutual-match score')
        if n_got_hard != n_hard or n_got_easy != n_easy:
            raise RuntimeError(f'Could not meet negative tier target for {part}: hard {n_got_hard}/{n_hard}, easy {n_got_easy}/{n_easy}')

    rows = positives + selected_neg
    rows.sort(key=lambda r: (('train','validation','test').index(r['split']), r['difficulty_tier'], r['sequence_a'], r['image_index_a'], r['sequence_b'], r['image_index_b']))
    # Recheck group isolation and target size.
    group_splits = defaultdict(set)
    for r in rows:
        group_splits[r['sequence_a']].add(r['split']); group_splits[r['sequence_b']].add(r['split'])
    if any(len(v) != 1 for v in group_splits.values()):
        raise RuntimeError('Sequence leakage across splits')
    if len(rows) != TARGET:
        raise RuntimeError(f'Unexpected row count: {len(rows)}')
    fields = ['image_a','image_b','sequence_a','sequence_b','image_index_a','image_index_b','label','difficulty_tier','pair_type','split','view_gap','hardness_score','orb_good_mutual_matches','hsv_histogram_similarity','selection_method']
    with (OUT/'pairs.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    for part in ('train','validation','test'):
        subset=[r for r in rows if r['split']==part]
        with (OUT/f'{part}.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(subset)
    audit={'dataset_size':len(rows),'sequence_groups':len(sequences),'sequence_split_counts':dict(Counter(split.values())),
      'pair_counts':dict(Counter(r['difficulty_tier'] for r in rows)),
      'label_counts':{str(k):v for k,v in Counter(r['label'] for r in rows).items()},
      'split_pair_counts':{part:{tier:sum(r['split']==part and r['difficulty_tier']==tier for r in rows) for tier in ('easy_positive','hard_positive','hard_negative','easy_negative')} for part in ('train','validation','test')},
      'split_label_counts':{part:{str(y):sum(r['split']==part and r['label']==y for r in rows) for y in (0,1)} for part in ('train','validation','test')},
      'sequence_leakage':False,'seed':SEED,
      'definitions':{'easy_positive':'same HPatches sequence, absolute view-index gap 1 or 2',
        'hard_positive':'same HPatches sequence, absolute view-index gap 3 or more',
        'hard_negative':'different HPatches sequences, same view index, high mutual ORB match count among HSV-histogram-similar candidates',
        'easy_negative':'different sequences, same view index, low mutual ORB match count'},
      'limitations':['ORB is used only as a reproducible negative-mining heuristic, not as the final ALIKED/LightGlue/QIEI classifier feature.',
        'The hard-negative tier is relative to candidates in the same split and the ORB mining heuristic; manually inspect examples before scientific claims.',
        'v_pomegranate has only views 1-4.','Cross-split negative pairs are excluded to prevent sequence leakage.']}
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    (OUT/'README.md').write_text(f'''# Structured HPatches pair set\n\nGenerated reproducibly by `build_structured_dataset.py` with seed {SEED}.\n\n- Total pairs: **{len(rows)}** across **{len(sequences)}** recovered sequence groups.\n- Easy positives: same sequence, view-index gap 1–2.\n- Hard positives: same sequence, view-index gap 3+.\n- Hard negatives: different sequences at the same view index, ranked by mutual ORB correspondences after a fast HSV histogram shortlist.\n- Easy negatives: different sequences at the same view index with low ORB correspondence score.\n- Splits are sequence-disjoint; cross-split negative pairs are excluded.\n\nSee `audit.json` for counts, exact split sizes, and limitations. ORB is only a hard-negative mining heuristic; final QIEI/ALIKED/LightGlue features must be computed separately.\n''',encoding='utf-8')
    print(json.dumps(audit,indent=2))
    print('Saved:',OUT.resolve())

if __name__ == '__main__': main()

