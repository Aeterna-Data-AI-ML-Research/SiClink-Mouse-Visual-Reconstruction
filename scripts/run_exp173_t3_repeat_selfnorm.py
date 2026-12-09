"""EXP173: Task-3 repeat-block gain self-normalisation (TRANSDUCTIVE, label-free).

Why: every T3 evidence term (view Gaussian, GEVP time term, Retriever features)
standardises the single-trial query with the *training* repeats' statistics of
that session. A T3 query block (one mouse-session, one held-out repeat) contains
every glyph exactly once, on the CV folds (2408) and on the test (2748). Its own
per-unit mean rate is therefore directly comparable to the training repeats'
mean over the same glyphs, with no labels. If the held-out repeat drifts in gain
(adaptation, slow drift over the session), rescaling it removes that offset.
EXP170b found the same kind of label-free correction worth +0.35 to +0.76 on T2;
the T3 stack has no such step.

Stage 0 (diagnostic): per mouse x session, gain of each repeat vs the others.

Arms (per mouse, per fold; decode = shipped per-row MBR):
  ctrl  shipped exp70 (asserted reproduced exactly)
  Eq    query-only, per-unit gain: query repeat counts x g_u, g_u = mean_train/mean_query.
        Ranker + Retriever are the cached shipped ones (only the outer query changes).
  Bu    all repeats, per-unit gain: every repeat (train 0-2 and query 3) rescaled to the
        pooled training-repeat mean; ranker + Retriever retrained on the rescaled data.
  Cw    as Bu, but gain per unit x 6 time windows.
Gains are clipped to [0.5, 2] with a +1 count prior.

No arm is tuned; each is read once per fold. Promotion follows docs/submission_log.md
rule 1 (pooled delta > 0, z >= 1.5, worst mouse >= -0.5, no negative fold).

Usage: python -m scripts.run_exp173_t3_repeat_selfnorm --folds 0 1 --arms Eq Bu Cw
"""
import argparse
import json
import pickle
import time

import numpy as np
import torch

from scripts.exp69_contrastive_retrieval import Retriever
from scripts.run_exp166_t3_hungarian import (
    RUNS, EXP70, N_SEEN, fold_context, mouse_raw, shipped_seed, get_ranker,
    other_posteriors, rescore, train_model, ranker, episodes, decode_mbr, stats,
    open_memo, eval_ocf_closed_bank,
)

OUT = RUNS / 'exp173_t3_repeat_selfnorm'
CACHE = OUT / 'cache'
EXP167_CACHE = RUNS / 'exp167_t3_seed_ensemble' / 'cache'
WINDOWS6 = [(0, 3), (3, 7), (7, 11), (11, 16), (16, 23), (23, 25)]
N_WORKERS = 4


def block_gain(block, ref, mode):
    """block (n,U,T) counts of one repeat block; ref (n,R,U,T) training repeats.
    Returns multiplicative gain (U,T) mapping block's mean rate onto ref's."""
    b = block.astype('f8')
    r = ref.astype('f8')
    R = r.shape[1]
    U, T = b.shape[-2:]
    g = np.ones((U, T))
    spans = [(0, T)] if mode == 'unit' else WINDOWS6
    for a, z in spans:
        num = r[..., a:z].sum((0, 1, 3)) / R
        den = b[..., a:z].sum((0, 2))
        g[:, a:z] = np.clip((num + 1) / (den + 1), .5, 2)[:, None]
    return g.astype('f4')


def normalise(raw, mode, scope):
    """raw: list (per session) of (n,4,U,T). Returns float copies."""
    out = []
    for x in raw:
        y = x.astype('f4').copy()
        ref = x[:, :3]
        reps = [3] if scope == 'query' else [0, 1, 2, 3]
        for r in reps:
            y[:, r] *= block_gain(x[:, r], ref, mode)
        out.append(y)
    return out


def diagnostic(raw):
    """Per session: per-repeat gain stats (each repeat vs mean of the other three)."""
    rows = []
    for s, x in enumerate(raw):
        xs = x.astype('f8')
        for r in range(4):
            others = np.delete(xs, r, axis=1)
            unit_rate = xs[:, r].sum((0, 2))
            other_rate = others.sum((0, 1, 3)) / 3
            logg = np.log((other_rate + 1) / (unit_rate + 1))
            rows.append(dict(session=s, repeat=r,
                             total_ratio=float(unit_rate.sum() / other_rate.sum()),
                             median_abs_log_gain=float(np.median(np.abs(logg))),
                             p90_abs_log_gain=float(np.quantile(np.abs(logg), .9))))
    return rows


def cached_net(f, mouse, train, kernel, ink, seed, tag):
    """Shipped single-seed Retriever: reuse EXP167 seed-0 cache when tag == 'ctrl'."""
    paths = [CACHE / f'net_{tag}_f{f}_{mouse}.pt']
    if tag == 'ctrl':
        paths.insert(0, EXP167_CACHE / f'net_f{f}_{mouse}_s{seed}.pt')
    for path in paths:
        if path.exists():
            blob = torch.load(path)
            net = Retriever(blob['width'])
            net.load_state_dict(blob['state'])
            return net.eval()
    net, losses = train_model(train, kernel, ink, seed)
    assert sum(p.numel() for p in net.parameters()) >= 300_000
    assert losses[-1] < losses[0], losses
    torch.save(dict(state=net.state_dict(), width=net.encoder[1].in_features,
                    losses=losses), paths[-1])
    return net


def cached_ranker(f, mouse, train, kernel, ink, seed, tag):
    path = CACHE / f'ranker_{tag}_f{f}_{mouse}.pkl'
    if path.exists():
        with open(path, 'rb') as fh:
            return pickle.load(fh)
    model = ranker(train, kernel, ink, seed + 1000)
    with open(path, 'wb') as fh:
        pickle.dump(model, fh)
    return model


def predict(ctx, raw, train, model, net):
    preds = []
    for q, g, base in episodes(train, [x[:, 3:4] for x in raw], ctx['kernel']):
        with torch.no_grad():
            other = posterior_of(net, q, g, ctx['ink'])
        revised, _ = rescore(model, base, other, q.numpy(), g.numpy())
        preds.append(decode_mbr(revised, ctx['utility']))
    return np.concatenate(preds)


def posterior_of(net, q, g, ink):
    from scripts.run_exp166_t3_hungarian import posterior
    return posterior(net(q, g, ink).numpy(), .36)


def score(pred_idx, ctx, memo):
    ids = ctx['ids']
    s = eval_ocf_closed_bank(ids[pred_idx], np.tile(ids, 3), ctx['pix'], memo, n_workers=N_WORKERS)
    assert len(s) == 3 * N_SEEN
    return s


ARMS = {'Eq': ('unit', 'query'), 'Bu': ('unit', 'all'), 'Cw': ('window', 'all')}


def run_fold(f, arms):
    ctx = fold_context(f)
    n = ctx['n']
    memo = open_memo(f)
    memo.path = OUT / f'pairs_f{f}.npz'
    per_mouse, diag = {}, {}
    for mouse in ('mice1', 'mice2'):
        t0 = time.time()
        raw, train = mouse_raw(ctx, mouse)
        diag[mouse] = diagnostic(raw)
        seed = shipped_seed(f, mouse)
        scores = {}
        # control: shipped exp70, cached ranker (EXP166) + cached net (EXP167 seed 0)
        model0 = get_ranker(ctx, mouse, train)
        net0 = cached_net(f, mouse, train, ctx['kernel'], ctx['ink'], seed, 'ctrl')
        p0 = predict(ctx, raw, train, model0, net0)
        with np.load(EXP70 / f'f{f}_{mouse}.npz') as z:
            np.testing.assert_array_equal(ctx['ids'][p0], z['pred'])
        scores['ctrl'] = score(p0, ctx, memo)
        preds = {'ctrl': p0}
        for arm in arms:
            mode, scope = ARMS[arm]
            rawn = normalise(raw, mode, scope)
            if scope == 'query':
                model, net, trn = model0, net0, train
            else:
                trn = [x[:, :3] for x in rawn]
                model = cached_ranker(f, mouse, trn, ctx['kernel'], ctx['ink'], seed, arm)
                net = cached_net(f, mouse, trn, ctx['kernel'], ctx['ink'], seed, arm)
            preds[arm] = predict(ctx, rawn, trn, model, net)
            scores[arm] = score(preds[arm], ctx, memo)
            print(f'f{f} {mouse} {arm}: {scores[arm].mean():.3f} vs ctrl {scores["ctrl"].mean():.3f} '
                  f'({(preds[arm] != p0).mean()*100:.1f}% rows changed, {time.time()-t0:.0f}s)', flush=True)
        np.savez_compressed(OUT / f'f{f}_{mouse}.npz',
                            **{f'pred_{k}': ctx['ids'][v] for k, v in preds.items()},
                            **{f'score_{k}': v for k, v in scores.items()},
                            truth=np.tile(ctx['ids'], 3))
        per_mouse[mouse] = scores
    report = dict(diagnostic=diag, arms={})
    for arm in arms:
        sub = {m: stats(sc[arm], sc['ctrl'], n, seed=173 + f) for m, sc in per_mouse.items()}
        both = lambda k: np.concatenate([per_mouse[m][k] for m in ('mice1', 'mice2')])
        sub['both'] = stats(both(arm), both('ctrl'), n, seed=173 + f)
        report['arms'][arm] = sub
    (OUT / f'f{f}.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report['arms'], indent=1), flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds', type=int, nargs='+', default=[0, 1])
    ap.add_argument('--arms', nargs='+', default=['Eq', 'Bu', 'Cw'])
    ap.add_argument('--diag-only', action='store_true')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if args.diag_only:
        for f in args.folds:
            ctx = fold_context(f)
            d = {m: diagnostic(mouse_raw(ctx, m)[0]) for m in ('mice1', 'mice2')}
            (OUT / f'diag_f{f}.json').write_text(json.dumps(d, indent=1))
            for m, rows in d.items():
                for r in rows:
                    print(f, m, r, flush=True)
        return
    for f in args.folds:
        run_fold(f, args.arms)


if __name__ == '__main__':
    main()
