"""Fit confidence-based Task 2 selection on a source day excluded from both encoders."""
import json

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.exp77_contour import gate_features
from scripts.exp77_exact import score_choices
from scripts.exp77_sophon import (
    OUT, RUNS, ExactPairOCFMemo, add_evidence, eval_ocf_closed_bank, evidence,
    load_paths, make_fold_splits, match, paired_sample_bootstrap_z, posterior,
    prepare_stimuli, read_recording, time_bank,
)


def actions(training, query, gallery, kernel, utility, seed, neural_seed):
    sources = [recording[:, :3] for recording in training]
    profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in sources]
    fit, days = zip(*(time_bank(x, profile) for x, profile in zip(sources, profiles)))
    counts, timeline = time_bank(query, np.mean(profiles, 0))
    control = evidence(fit, days, counts, timeline, kernel, sources, query, gallery, seed)[1]
    alternate = match(sources, query, gallery, neural_seed)
    probabilities = [posterior(scores, .2) for scores in
                     (control, alternate, add_evidence(control, alternate, .1))]
    choices = [(p @ utility.T).argmax(1) for p in probabilities]
    features = np.column_stack([
        gate_features(probabilities[0], probabilities[i], choices[0], choices[i])
        for i in (1, 2)
    ])
    return features, choices


def evaluate(fold, split, root, pictures, entries):
    ids = split.seen_targets
    assert len(ids) == 2408
    gallery = pictures[ids]
    kernel, _ = prepare_stimuli(gallery, pictures[split.unseen_targets])
    utility = np.load(RUNS / 'exp40_expected_utility' / f'utility_f{fold}.npy', mmap_mode='r')
    memo = ExactPairOCFMemo(OUT / f't2_pairs{fold}.npz')
    memo.path = OUT / f't2_gate_pairs{fold}.npz'
    if memo.path.exists():
        memo.load()
    examples, responses, outer = [], [], []
    for mouse_index, mouse in enumerate(('mice1', 'mice2')):
        sessions = [*split.train_sessions, split.heldout_session]
        raw = [read_recording(root, next(e for e in entries if e['split'] == 'train'
               and (e['mouse'], e['session']) == (mouse, day)))[0][ids] for day in sessions]
        for inner in (True, False):
            train = raw[:2] if inner else raw[:3]
            query = raw[2] if inner else raw[3]
            offset = 100 * int(inner) + 2 * fold + mouse_index
            stage = "inner" if inner else "outer"
            checkpoint = OUT / f't2_gate_features{fold}_{mouse}_{stage}.npz'
            if checkpoint.exists():
                with np.load(checkpoint) as z:
                    features, scores = z['features'], z['scores']
            else:
                features, choices = actions(train, query, gallery, kernel, utility, 760 + offset, 770 + offset)
                gallery_scores, _ = score_choices([ids[c] for c in choices], ids, pictures, memo)
                scores = np.column_stack(gallery_scores)
                np.savez_compressed(checkpoint, features=features, scores=scores)
            if inner:
                examples.append(features)
                responses.append(scores[:, 1:] - scores[:, :1])
            else:
                outer.append((features, scores))
    selector = make_pipeline(StandardScaler(), Ridge(alpha=200))
    selector.fit(np.concatenate(examples), np.concatenate(responses))
    confidence, selected, evaluated, replay_changes = [], [], [], []
    with np.load(OUT / f't2_f{fold}.npz') as z:
        for mouse_index, (features, scores) in enumerate(outer):
            archived = z['values'][mouse_index, [0, 2, 4]].T
            np.testing.assert_array_equal(scores[:, 0], archived[:, 0])
            # Evaluate the same refit that supplied the confidence features. Log variability
            # of the transformer and its blend against the original standalone experiment.
            replay_changes.append(dict(changed=(scores != archived).sum(0).tolist(),
                                       mean_delta=(scores-archived).mean(0).tolist()))
            gains = selector.predict(features)
            decision = np.column_stack([np.zeros(len(ids)), gains]).argmax(1)
            selected.append(decision)
            confidence.append(features[:, 0])
            evaluated.append(scores[np.arange(len(ids)), decision])
    decisions = np.array(selected)
    with np.load(OUT / f't2_f{fold}.npz') as z:
        base = z['values'][:, 0].mean(0)
    candidate = np.mean(evaluated, axis=0)
    result = dict(ocf=float(candidate.mean()), **paired_sample_bootstrap_z(candidate, base, seed=77+fold),
                  choices=np.bincount(decisions.ravel(), minlength=3).tolist(), refit=replay_changes)
    np.savez_compressed(OUT / f't2_gate{fold}.npz', scores=evaluated, choices=decisions, confidence=confidence)
    (OUT / f't2_gate{fold}.json').write_text(json.dumps(result, indent=2))
    print('selector', fold, result, flush=True)


if __name__ == '__main__':
    torch.set_num_threads(4)
    root = load_paths().official
    images = np.load(root / 'train/pictures.npz')['images']
    pictures = np.uint8(images >= 128) * 255
    entries = json.loads((root / 'catalog.json').read_text())['blocks']
    for fold, split in enumerate(make_fold_splits(images, seed=0)):
        if not (OUT / f't2_gate{fold}.json').exists():
            evaluate(fold, split, root, pictures, entries)
