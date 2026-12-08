"""EXP166: Task3 block-bijection decoding on the shipped exp70 `revised` posteriors.

Decode-only. Each CV block (mouse x held-out repeat x session) holds every seen
glyph exactly once (2408 here; 2748 per mouse-session block on the Task3 test).
The shipped decode is per-row argmax(revised @ utility.T) and ignores that.

Arms (per block):
  A  control: per-row MBR argmax(revised @ utility.T)            (= exp70 pred, asserted)
  B  Hungarian maximizing sum E, E = revised @ utility.T
  C  Hungarian maximizing sum log(revised)                        (MAP permutation)
  D  log-domain Sinkhorn on revised^(1/tau), 30 iters, then per-row MBR
     tau grid {0.05,0.1,0.2,0.5}; tau selected on fold 0 only, fold 1 read once.

Scoring: eval_ocf_closed_bank (PNG parity memo), full 7224 rows per mouse,
paired glyph-clustered bootstrap z as in exp70.

Usage: python -m scripts.run_exp166_t3_hungarian [--folds 0 1]
"""
import argparse
import json
import pickle
import shutil
import time

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp

from scripts.exp70_union_reranker import (
    RUNS, load_paths, make_fold_splits, prepare_stimuli, corrected_utility,
    ExactPairOCFMemo, read_recording, episodes, train_model, ranker, rescore,
    posterior, eval_ocf_closed_bank, paired_sample_bootstrap_z,
)

OUT = RUNS / 'exp166_t3_hungarian'
CACHE = OUT / 'cache'
EXP70 = RUNS / 'exp70_union_reranker'
TAUS = (0.05, 0.1, 0.2, 0.5)
SINKHORN_ITERS = 30
N_SEEN, N_UNSEEN = 2408, 340


def fold_context(f):
    root = load_paths().official
    img = np.load(root / 'train/pictures.npz')['images']
    pix = ((img >= 128) * 255).astype('B')
    sp = make_fold_splits(img, seed=0)[f]
    ids = sp.seen_targets
    n = len(ids)
    assert (len(sp.unseen_targets), n, 3 * n) == (N_UNSEEN, N_SEEN, 3 * N_SEEN)
    ink = pix[ids].reshape(n, 16, 4, 16, 4).mean((2, 4)).reshape(n, -1).astype('f')
    ink -= ink.mean(0)
    ink /= np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8)
    ink = torch.from_numpy(ink * 16)
    kernel, _ = prepare_stimuli(pix[ids], pix[sp.unseen_targets])
    u = np.load(RUNS / 'exp40_expected_utility' / f'utility_f{f}.npy', mmap_mode='r')
    with np.load(RUNS / 'exp43_matrix_completion' / f'correction_f{f}.npz') as z:
        utility = corrected_utility(u, dict(z))
    blocks = json.loads((root / 'catalog.json').read_text())['blocks']
    return dict(f=f, root=root, pix=pix, sp=sp, ids=ids, n=n, ink=ink, kernel=kernel,
                utility=utility, blocks=blocks)


def mouse_raw(ctx, mouse):
    root, blocks, sp, ids = ctx['root'], ctx['blocks'], ctx['sp'], ctx['ids']
    raw = [read_recording(root, next(e for e in blocks if e['split'] == 'train' and
           (e['mouse'], e['session']) == (mouse, s)))[0][ids] for s in sp.train_sessions]
    return raw, [x[:, :3] for x in raw]


def shipped_seed(f, mouse):
    return 690 + f * 2 + int(mouse[-1])


def get_ranker(ctx, mouse, train):
    """exp70 ranker (seed+1000), cached so exp167 can reuse it."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f'ranker_f{ctx["f"]}_{mouse}.pkl'
    if path.exists():
        with open(path, 'rb') as fh:
            return pickle.load(fh)
    model = ranker(train, ctx['kernel'], ctx['ink'], shipped_seed(ctx['f'], mouse) + 1000)
    with open(path, 'wb') as fh:
        pickle.dump(model, fh)
    return model


def block_inputs(ctx, raw, train):
    """Yield (q, g, base) per CV block (3 sessions, held-out repeat 4)."""
    return list(episodes(train, [x[:, 3:4] for x in raw], ctx['kernel']))


def other_posteriors(net, blocks_in, ink):
    out = []
    for q, g, _ in blocks_in:
        with torch.no_grad():
            out.append(posterior(net(q, g, ink).numpy(), .36))
    return out


# ---------------------------------------------------------------- decoders
def decode_mbr(p, utility):
    return np.argmax(p @ utility.T, axis=1)


def decode_hungarian(score):
    rows, cols = linear_sum_assignment(score, maximize=True)
    assert (rows == np.arange(len(score))).all()
    return cols


def sinkhorn(p, tau, iters=SINKHORN_ITERS):
    L = np.log(np.maximum(p, 1e-30)) / tau
    for _ in range(iters):
        L = L - logsumexp(L, axis=1, keepdims=True)
        L = L - logsumexp(L, axis=0, keepdims=True)
    L = L - logsumexp(L, axis=1, keepdims=True)   # rows are distributions for MBR
    return np.exp(L)


def decode_arms(revised, utility, taus):
    E = revised @ utility.T
    out = {'A': np.argmax(E, axis=1),
           'B': decode_hungarian(E),
           'C': decode_hungarian(np.log(np.maximum(revised, 1e-30)))}
    for tau in taus:
        out[f'D{tau:g}'] = decode_mbr(sinkhorn(revised, tau), utility)
    return out


def score_arm(pred_idx, ctx, memo):
    ids = ctx['ids']
    truth = np.tile(ids, 3)
    s = eval_ocf_closed_bank(ids[pred_idx], truth, ctx['pix'], memo, n_workers=6)
    assert len(s) == 3 * N_SEEN
    return s


def stats(cand, ctrl, n, seed):
    """Glyph-clustered paired bootstrap (rows reshaped (k, n) then averaged per glyph)."""
    a = cand.reshape(-1, n).mean(0)
    b = ctrl.reshape(-1, n).mean(0)
    return dict(control=float(ctrl.mean()), candidate=float(cand.mean()),
                **paired_sample_bootstrap_z(a, b, seed=seed))


def build_revised(ctx, mouse):
    """Retrain exp70 (same seeds) and return per-block revised, asserting exact reproduction."""
    f = ctx['f']
    raw, train = mouse_raw(ctx, mouse)
    model = get_ranker(ctx, mouse, train)
    net, losses = train_model(train, ctx['kernel'], ctx['ink'], shipped_seed(f, mouse))
    blocks_in = block_inputs(ctx, raw, train)
    others = other_posteriors(net, blocks_in, ctx['ink'])
    revised, blends = [], []
    for (q, g, base), other in zip(blocks_in, others):
        r, b = rescore(model, base, other, q.numpy(), g.numpy())
        revised.append(r)
        blends.append(b)
    ctrl = np.concatenate([decode_mbr(r, ctx['utility']) for r in revised])
    blend_ctrl = np.concatenate([decode_mbr(b, ctx['utility']) for b in blends])
    with np.load(EXP70 / f'f{f}_{mouse}.npz') as z:
        np.testing.assert_array_equal(ctx['ids'][ctrl], z['pred'])
        exp70_score = z['score']
    with np.load(RUNS / 'exp69_contrastive_retrieval' / f'f{f}_{mouse}.npz') as z:
        np.testing.assert_array_equal(ctx['ids'][blend_ctrl], z['pred'])
    print(f'f{f} {mouse}: exp70 control reproduced exactly (losses {np.round(losses, 4).tolist()})',
          flush=True)
    np.savez_compressed(CACHE / f'revised_f{f}_{mouse}.npz',
                        revised=np.stack(revised).astype(np.float32), losses=np.array(losses))
    return revised, exp70_score, losses


def open_memo(f):
    memo = ExactPairOCFMemo(EXP70 / f'pairs_f{f}.npz')
    path = OUT / f'pairs_f{f}.npz'
    if not path.exists():
        shutil.copy(EXP70 / f'pairs_f{f}.npz', path)
    memo.path = path
    memo.load()
    return memo


def run_fold(f, taus):
    ctx = fold_context(f)
    n = ctx['n']
    memo = open_memo(f)
    per_mouse = {}
    for mouse in ('mice1', 'mice2'):
        t0 = time.time()
        revised, exp70_score, _ = build_revised(ctx, mouse)
        preds = {}
        for r in revised:
            for k, v in decode_arms(r, ctx['utility'], taus).items():
                preds.setdefault(k, []).append(v)
        preds = {k: np.concatenate(v) for k, v in preds.items()}
        scores = {k: score_arm(v, ctx, memo) for k, v in preds.items()}
        np.testing.assert_allclose(scores['A'], exp70_score, atol=1e-4)
        np.savez_compressed(OUT / f'f{f}_{mouse}.npz',
                            **{f'pred_{k}': ctx['ids'][v] for k, v in preds.items()},
                            **{f'score_{k}': v for k, v in scores.items()},
                            truth=np.tile(ctx['ids'], 3))
        per_mouse[mouse] = scores
        perm_ok = {k: bool(all(np.array_equal(np.sort(v.reshape(3, n)[b]), np.arange(n))
                               for b in range(3))) for k, v in preds.items()}
        print(f'f{f} {mouse} ({time.time() - t0:.0f}s):',
              {k: round(float(v.mean()), 3) for k, v in scores.items()}, 'perm', perm_ok, flush=True)
    report = {}
    arms = list(per_mouse['mice1'])
    for arm in arms:
        entry = {}
        for mouse, sc in per_mouse.items():
            entry[mouse] = stats(sc[arm], sc['A'], n, seed=166 + f)
        both = lambda k: np.concatenate([per_mouse[m][k] for m in ('mice1', 'mice2')])
        entry['both'] = stats(both(arm), both('A'), n, seed=166 + f)
        report[arm] = entry
    (OUT / f'f{f}.json').write_text(json.dumps(report, indent=2))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds', type=int, nargs='+', default=[0, 1])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    sel_path = OUT / 'tau_selection.json'
    for f in args.folds:
        if f == 0:
            rep = run_fold(0, TAUS)
            best = max(TAUS, key=lambda t: rep[f'D{t:g}']['both']['candidate'])
            sel_path.write_text(json.dumps(dict(selected_tau=best, fold0={
                f'D{t:g}': rep[f'D{t:g}']['both']['candidate'] for t in TAUS}), indent=2))
            print('selected tau (fold 0 only):', best, flush=True)
        else:
            best = json.loads(sel_path.read_text())['selected_tau']   # fold 0 must run first
            run_fold(f, (best,))


if __name__ == '__main__':
    main()
