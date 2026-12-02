"""Task 2 transfer using similarities to disjoint, posterior-weighted response landmarks."""
import json

import numpy as np
import torch
from scipy.linalg import solve_triangular

from scripts.exp76_match import neural_features
from scripts.exp76_t2 import (
    RUNS, ExactPairOCFMemo, add_evidence, evidence, load_paths, make_fold_splits,
    paired_sample_bootstrap_z, posterior, prepare_stimuli, read_recording, time_bank,
)
from scripts.exp77_exact import score_choices
from siclink.exp28_krr_assign.baseline import load_block

OUT = RUNS / 'exp78_response_landmarks'
ARMS = ('exp76', 'landmarks', 'shuffled')


def normalize(rows):
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-7)


def response_vectors(counts):
    features = neural_features(counts)
    means = features.mean(axis=1)
    n, repeats, width = features.shape
    residuals = (features - means[:, None]).reshape(-1, width)
    cov = residuals.T @ residuals / (n * (repeats - 1))
    cov = 0.5 * cov + 0.5 * np.diag(cov.diagonal())
    cov.flat[::width + 1] += 0.02
    chol = np.linalg.cholesky(cov)
    return normalize(solve_triangular(chol, (means - means.mean(0)).T, lower=True).T)


def standardize_columns(values):
    return (values - values.mean(0)) / np.maximum(values.std(0), 1e-5)


def landmark_scores(source, query, probabilities):
    n = len(query)
    confidence = probabilities.max(1)
    ordered = np.argsort(confidence, kind='stable')
    rng = np.random.default_rng(78)
    actual = np.empty_like(probabilities)
    shuffled = np.empty_like(probabilities)
    all_anchors = []
    for side in (0, 1):
        rows = ordered[side::2]
        anchors = ordered[1-side::2][-128:]
        assert not np.intersect1d(rows, anchors).size
        all_anchors.append(anchors)
        target_profile = standardize_columns(query[rows] @ query[anchors].T)
        expected = probabilities[anchors]
        source_profile = np.mean([
            standardize_columns(day @ normalize(expected @ day).T) for day in source
        ], axis=0)
        weight = np.sqrt(confidence[anchors])
        target_profile = normalize(target_profile * weight)
        for scores, columns in ((actual, np.arange(len(anchors))),
                                (shuffled, rng.permutation(len(anchors)))):
            scores[rows] = target_profile @ normalize(source_profile[:, columns] * weight).T
    assert actual.shape == (n, len(source[0])) and np.isfinite(actual).all()
    return actual, shuffled, np.concatenate(all_anchors)


def demo():
    paths = load_paths()
    entry = json.loads((paths.demo / 'catalog.json').read_text())['blocks']
    entry = next(v for v in entry if v['split'] == 'train')
    data = load_block(paths.demo / entry['path'], entry['n_units'], windows=[(i, i+1) for i in range(25)])
    # Demo supplies one trial per glyph. Tile it only for the repeat-axis interface check.
    raw = np.repeat(data['X'].reshape(-1, 1, entry['n_units'], 25), 4, axis=1)
    src = response_vectors(raw[:, :3])
    query = response_vectors(raw)
    probs = posterior(query @ src.T, 0.2)
    actual, _, anchors = landmark_scores([src], query, probs)
    perm = np.random.default_rng(78).permutation(len(src))
    rotated = landmark_scores([src], query[perm], probs[perm])[0]
    np.testing.assert_allclose(actual, rotated[np.argsort(perm)], atol=1e-5)
    assert np.isfinite(actual).all() and len(anchors) > 0


def run(fold, root, images, split, entries):
    ids = split.seen_targets
    assert (len(ids), len(split.unseen_targets)) == (2408, 340)
    kernel, _ = prepare_stimuli(images[ids], images[split.unseen_targets])
    utility = np.load(RUNS / 'exp40_expected_utility' / f'utility_f{fold}.npy', mmap_mode='r')
    memo = ExactPairOCFMemo(RUNS / 'exp77_independent_decoders' / f't2_pairs{fold}.npz')
    memo.path = OUT / f'pairs{fold}.npz'
    if memo.path.exists():
        memo.load()
    archived = np.load(RUNS / 'exp77_independent_decoders' / f't2_f{fold}.npz')['values']
    all_scores, all_top1, all_top100, anchor_precision, geometry_top1 = [], [], [], [], []
    for m, mouse in enumerate(('mice1', 'mice2')):
        recordings = [read_recording(root, next(e for e in entries if e['split'] == 'train'
                      and (e['mouse'], e['session']) == (mouse, day)))[0][ids]
                      for day in [*split.train_sessions, split.heldout_session]]
        train = [x[:, :3] for x in recordings[:3]]
        query = recordings[-1]
        assert query.shape[:2] == (2408, 4)
        profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train]
        fit, days = zip(*(time_bank(x, profile) for x, profile in zip(train, profiles)))
        counts, timeline = time_bank(query, np.mean(profiles, 0))
        incumbent = evidence(fit, days, counts, timeline, kernel, train, query, images[ids], 760 + 2*fold + m)[1]
        base_p = posterior(incumbent, .2)
        perm = np.random.default_rng(7800 + 2*fold + m).permutation(len(ids))
        aligned, shuffled, anchors = landmark_scores([response_vectors(x) for x in train],
                                                     response_vectors(query)[perm], base_p[perm])
        anchor_rows = perm[anchors]
        anchor_precision.append(float(np.mean(base_p[anchor_rows].argmax(1) == anchor_rows)))
        inverse = np.argsort(perm)
        alternatives = (aligned[inverse], shuffled[inverse])
        geometry_top1.append([float(np.mean(a.argmax(1) == np.arange(len(ids)))) for a in alternatives])
        probabilities = [base_p, *[posterior(add_evidence(incumbent, a, .15), .2) for a in alternatives]]
        choices = [ids[(p @ utility.T).argmax(1)] for p in probabilities]
        scores, _ = score_choices(choices, ids, images, memo)
        np.testing.assert_array_equal(scores[0], archived[m, 0])
        truth = np.arange(len(ids))
        all_scores.append(scores)
        all_top1.append([p.argmax(1) == truth for p in probabilities])
        all_top100.append([(np.argpartition(p, -100, axis=1)[:, -100:] == truth[:, None]).any(1)
                           for p in probabilities])
        print('verified', fold, mouse, flush=True)
    scores = np.array(all_scores)
    per_glyph = scores.mean(0, dtype=np.float64)
    result = {'held_day': split.heldout_session, 'queries': int(scores[:, 0].size),
              'anchor_precision': anchor_precision, 'geometry_top1': geometry_top1}
    for i, arm in enumerate(ARMS):
        result[arm] = dict(ocf=float(per_glyph[i].mean()), top1=float(np.mean(np.asarray(all_top1)[:, i])),
                           top100=float(np.mean(np.asarray(all_top100)[:, i])),
                           mouse_deltas=(scores[:, i]-scores[:, 0]).mean(1).tolist(),
                           **paired_sample_bootstrap_z(per_glyph[i], per_glyph[0], seed=78 + fold))
    result['paired_vs_shuffle'] = paired_sample_bootstrap_z(per_glyph[1], per_glyph[2], seed=78 + fold)
    np.savez_compressed(OUT / f'fold{fold}.npz', ids=ids, scores=scores, top1=all_top1, top100=all_top100)
    (OUT / f'fold{fold}.json').write_text(json.dumps(result, indent=2))
    print(fold, [(arm, result[arm]['ocf']) for arm in ARMS], flush=True)


if __name__ == '__main__':
    torch.set_num_threads(4)
    demo()
    print('demo passed', flush=True)
    root = load_paths().official
    raw_images = np.load(root / 'train/pictures.npz')['images']
    images = np.uint8(raw_images >= 128) * 255
    entries = json.loads((root / 'catalog.json').read_text())['blocks']
    for fold, split in enumerate(make_fold_splits(raw_images, seed=0)):
        run(fold, root, images, split, entries)
