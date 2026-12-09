"""EXP176: Task-3 cross-session MAPPED templates as new base evidence.

Motivation (EXP175): T3 base OCF climbs +0.6..+1.0 from 2 -> 3 same-session repeats,
but only +0.2..+0.4 from 2 -> 3 gallery sessions (3 more trials per glyph). An
other-session trial is worth roughly 10x less than a same-session trial: the cross-day
templates are mismatched (representational drift), and the shipped stack only smears
them in (0.5 same-day + 0.5 shared mean).

Unlike T2, the T3 query session is labelled (its training repeats), so the drift can be
learned with supervision: for every other session s', fit a ridge map of glyph templates
M_s' -> M_j (feature space = shipped 4-window sqrt counts, per-session standardised),
cross-fitted over 5 glyph folds so a glyph's mapped template never sees its own M_j.
Template T_g = w*M_j,g + (1-w)*mean_s' map_s'(M_s',g). Score = diagonal Gaussian LL with
the session's pooled within-glyph variance (+ template variance). The new score is added
to the shipped base logits (add_evidence, weight alpha) BEFORE the shipped posterior;
the rest of exp70 (shipped ranker, shipped Retriever, rescore, per-row MBR) is unchanged.

Protocol (locked):
  inner: hold each training repeat r in {0,1,2} as the query, templates from the other 2,
         base from the other 2 (same code path); grid alpha x w; decode base' with MBR;
         select ONE (alpha, w) on pooled inner exact OCF (both mice).
  outer: repeat 3 query, 3 training repeats, selected (alpha, w); alpha=0 asserts
         exp70 control reproduced exactly; glyph-clustered paired bootstrap vs exp70.
Diagnostics: standalone R@1/R@20/R@100 of same-only, smear (shipped-style) and mapped
templates on the outer blocks.
Usage: python -m scripts.run_exp176_t3_mapped_templates --folds 0 1
"""
import argparse
import itertools
import json
import pickle
import time

import numpy as np
import torch

import scripts.exp69_contrastive_retrieval as e69
import scripts.exp70_union_reranker as e70
from scripts.exp66_visual_retrieval import neural_features
from scripts.exp63_task3_retrieval import top
from scripts.exp69_contrastive_retrieval import (
    view, time_bank, time_components, score_time, add_evidence, posterior,
)
from scripts.run_exp166_t3_hungarian import (
    RUNS, EXP70, N_SEEN, fold_context, mouse_raw, shipped_seed, decode_mbr, stats,
    open_memo, eval_ocf_closed_bank,
)

OUT = RUNS / 'exp176_t3_mapped_templates'
ALPHAS = (0., .15, .3, .5)
WS = (.5, .75)
RIDGE = 100.
N_GLYPH_FOLDS = 5


def ridge_map(src, dst, lam, rng_seed=0):
    """Cross-fitted ridge prediction of dst (n,D) from src (n,D) with intercept."""
    n, d = src.shape
    folds = np.random.default_rng(rng_seed).permutation(n) % N_GLYPH_FOLDS
    out = np.zeros_like(dst)
    for k in range(N_GLYPH_FOLDS):
        tr, te = folds != k, folds == k
        mx, my = src[tr].mean(0), dst[tr].mean(0)
        X, Y = src[tr] - mx, dst[tr] - my
        W = np.linalg.solve(X.T @ X + lam * np.eye(d), X.T @ Y)
        out[te] = (src[te] - mx) @ W + my
    return out


def gauss_ll(q, T, var):
    """q (n,D), T (n,D), var (D,) -> (n_query, n_glyph) diagonal Gaussian log-likelihood."""
    iv = 1. / var
    qq = (q * q * iv).sum(1)[:, None]
    tt = (T * T * iv).sum(1)[None, :]
    return -.5 * (qq - 2 * (q * iv) @ T.T + tt)


def blocks(train, queries, kernel):
    """Mirror of exp69.episodes that also returns pre-posterior logits and feature stats."""
    feats = [neural_features(x) for x in train]
    means = [x.mean((0, 1)) for x in feats]
    scales = [np.maximum(.12, x.std((0, 1))) for x in feats]
    z = [(x - m) / s for x, m, s in zip(feats, means, scales)]
    M = [(x.mean(1) - m) / s for x, m, s in zip(feats, means, scales)]   # exactly as exp69.episodes
    shared = np.mean(M, axis=0)
    profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train]
    fit, days = zip(*(time_bank(x, p) for x, p in zip(train, profiles)))
    filters = time_components(days, 't3')
    for j, trial in enumerate(queries):
        q, y = time_bank(trial, profiles[j])
        logits = add_evidence(view(fit, q, kernel, j)[2], score_time(days, filters, y, kernel, j), .35)
        obs = (neural_features(trial)[:, 0] - means[j]) / scales[j]
        yield dict(j=j, logits=logits, obs=obs.astype('f8'), M=M, z=z, shared=shared,
                   q_t=torch.from_numpy(obs), g_t=torch.from_numpy(.5 * M[j] + .5 * shared))


def mapped_template(b, w, lam=RIDGE):
    j, M = b['j'], b['M']
    if 'mapped' not in b:
        others = [ridge_map(M[s].astype('f8'), M[j].astype('f8'), lam, rng_seed=s)
                  for s in range(len(M)) if s != j]
        b['mapped'] = np.mean(others, axis=0)
    return w * M[j].astype('f8') + (1 - w) * b['mapped']


def noise_var(b):
    x = b['z'][b['j']].astype('f8')
    r = x.shape[1]
    within = x.var(1, ddof=1).mean(0)
    return np.maximum(within * (1 + 1. / r), 1e-3)


def evidence_terms(b):
    var = noise_var(b)
    cache = {}
    for w in WS:
        key = ('map', w)
        cache[key] = gauss_ll(b['obs'], mapped_template(b, w), var)
    return cache


def base_prime(b, terms, alpha, w):
    if alpha == 0:
        return posterior(b['logits'], .36)
    return posterior(add_evidence(b['logits'], terms[('map', w)], alpha), .36)


def inner_select(ctx, memo, raws):
    """raws: {mouse: list of (n,4,U,T)}; returns selected (alpha, w) and the inner table."""
    ids, n = ctx['ids'], ctx['n']
    preds = {(a, w): [] for a in ALPHAS for w in WS if not (a == 0 and w != WS[0])}
    truths = []
    for mouse, raw in raws.items():
        train = [x[:, :3] for x in raw]
        for hold in range(3):
            src = [np.delete(x, hold, axis=1) for x in train]
            qs = [x[:, hold:hold + 1] for x in train]
            for b in blocks(src, qs, ctx['kernel']):
                terms = evidence_terms(b)
                for (a, w) in preds:
                    preds[(a, w)].append(decode_mbr(base_prime(b, terms, a, w), ctx['utility']))
                truths.append(ids)
    truth = np.concatenate(truths)
    table = {}
    for key, p in preds.items():
        s = eval_ocf_closed_bank(ids[np.concatenate(p)], truth, ctx['pix'], memo, n_workers=4)
        table[f'a{key[0]:g}_w{key[1]:g}'] = float(s.mean())
        print('inner', key, round(float(s.mean()), 4), flush=True)
    best = max(preds, key=lambda k: table[f'a{k[0]:g}_w{k[1]:g}'])
    return best, table


def standalone(b, n):
    rows = np.arange(n)[:, None]
    var = noise_var(b)
    out = {}
    for name, T in (('same', b['M'][b['j']]), ('smear', .5 * b['M'][b['j']] + .5 * b['shared']),
                    ('map_w.5', mapped_template(b, .5)), ('map_w.75', mapped_template(b, .75)),
                    ('map_w0', mapped_template(b, 0.))):
        ll = gauss_ll(b['obs'], T.astype('f8'), var)
        out[name] = dict(r1=float((ll.argmax(1) == np.arange(n)).mean()),
                         r20=float((top(ll, 20) == rows).any(1).mean()),
                         r100=float((top(ll, 100) == rows).any(1).mean()))
    return out


def run_fold(f):
    ctx = fold_context(f)
    ids, n = ctx['ids'], ctx['n']
    memo = open_memo(f)
    memo.path = OUT / f'pairs_f{f}.npz'
    raws = {m: mouse_raw(ctx, m)[0] for m in ('mice1', 'mice2')}
    t0 = time.time()
    (alpha, w), table = inner_select(ctx, memo, raws)
    print(f'f{f} inner selected alpha {alpha} w {w} ({time.time()-t0:.0f}s)', flush=True)
    per_mouse, diag = {}, {}
    for mouse, raw in raws.items():
        train = [x[:, :3] for x in raw]
        seed = shipped_seed(f, mouse)
        model = pickle.load(open(RUNS / 'exp166_t3_hungarian' / 'cache' / f'ranker_f{f}_{mouse}.pkl', 'rb'))
        blob = torch.load(RUNS / 'exp167_t3_seed_ensemble' / 'cache' / f'net_f{f}_{mouse}_s{seed}.pt')
        net = e69.Retriever(blob['width'])
        net.load_state_dict(blob['state'])
        net.eval()
        p_ctrl, p_new, diag[mouse] = [], [], []
        for b in blocks(train, [x[:, 3:4] for x in raw], ctx['kernel']):
            terms = evidence_terms(b) if alpha > 0 else None
            with torch.no_grad():
                other = posterior(net(b['q_t'], b['g_t'], ctx['ink']).numpy(), .36)
            q, g = b['q_t'].numpy(), b['g_t'].numpy()
            base0 = posterior(b['logits'], .36)
            p_ctrl.append(decode_mbr(e70.rescore(model, base0, other, q, g)[0], ctx['utility']))
            b1 = base_prime(b, terms, alpha, w) if alpha > 0 else base0
            p_new.append(decode_mbr(e70.rescore(model, b1, other, q, g)[0], ctx['utility']))
            diag[mouse].append(standalone(b, n))
        p_ctrl, p_new = np.concatenate(p_ctrl), np.concatenate(p_new)
        with np.load(EXP70 / f'f{f}_{mouse}.npz') as z:
            np.testing.assert_array_equal(ids[p_ctrl], z['pred'])
            ctrl = z['score'].astype('f4')
        s = eval_ocf_closed_bank(ids[p_new], np.tile(ids, 3), ctx['pix'], memo, n_workers=4)
        per_mouse[mouse] = dict(ctrl=ctrl, new=s)
        np.savez_compressed(OUT / f'f{f}_{mouse}.npz', pred=ids[p_new], score=s, ctrl=ctrl)
        print(f'f{f} {mouse}: new {s.mean():.3f} vs exp70 {ctrl.mean():.3f}; '
              f'{(p_new != p_ctrl).mean()*100:.1f}% rows changed', flush=True)
        print(f'f{f} {mouse} standalone:', json.dumps(diag[mouse]), flush=True)
    rep = {m: stats(v['new'], v['ctrl'], n, seed=176 + f) for m, v in per_mouse.items()}
    both = lambda k: np.concatenate([per_mouse[m][k] for m in ('mice1', 'mice2')])
    rep['both'] = stats(both('new'), both('ctrl'), n, seed=176 + f)
    report = dict(selected=dict(alpha=alpha, w=w), inner=table, outer=rep, standalone=diag)
    (OUT / f'f{f}.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(selected=report['selected'], outer=rep), indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds', type=int, nargs='+', default=[0, 1])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    for f in args.folds:
        run_fold(f)


if __name__ == '__main__':
    main()
