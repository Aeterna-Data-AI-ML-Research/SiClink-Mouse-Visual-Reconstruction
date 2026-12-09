"""Shared harness for EXP186-188: fuse one new evidence term into the shipped T3 posterior.

Stack: exp69 Retriever + exp70 union reranker, whose per-block `revised`
posteriors are cached by EXP166 (runs/exp166_t3_hungarian/cache). For each CV
block (mouse x train session, held-out repeat 4 as query, all 2408 seen glyphs):

    p_alpha = softmax_row( log(revised) + alpha * zscore_row(term) )
    pred    = argmax_row( p_alpha @ utility.T )          (shipped MBR decode)

alpha = 0 is the shipped exp70 decode (asserted equal to exp70 preds and scores).
log(revised) has median row-std ~3.3 and top1-top2 gap ~0.34, so the alpha grid
{0, .05, .1, .2, .35} moves logits by up to ~1 top1-top2 gap per term SD.

Protocol: full 7,224 rows per mouse; fold 0 selects alpha on both-mice mean
OCF (alpha*=0 -> KILL, fold 1 not read); fold 1 is read once at alpha*.
Scoring: eval_ocf_closed_bank with the shared exp166 pair memo (PNG parity);
paired glyph-clustered bootstrap vs control (exp166 `stats`).
"""
from __future__ import annotations

import json
import resource
import subprocess
import time

import numpy as np
from scipy.special import softmax

from scripts.run_exp166_t3_hungarian import (
    CACHE as C166, EXP70, N_SEEN, decode_mbr, fold_context, mouse_raw, open_memo, stats,
)
from scripts.exp70_union_reranker import eval_ocf_closed_bank

ALPHAS = (0.0, 0.05, 0.1, 0.2, 0.35)


def log(tag, *a):
    print(f'[{time.strftime("%H:%M:%S")}|{tag}]', *a, flush=True)


def free_pct():
    try:
        out = subprocess.run(['memory_pressure'], capture_output=True, text=True).stdout
        return int(out.strip().splitlines()[-1].split(':')[-1].strip().rstrip('%'))
    except Exception:
        return -1


def zrow(t):
    t = t - t.mean(1, keepdims=True)
    return t / np.maximum(t.std(1, keepdims=True), 1e-8)


def fuse(revised, term, alpha):
    if alpha == 0:
        return revised
    return softmax(np.log(np.maximum(revised.astype(np.float64), 1e-30)) + alpha * zrow(term), axis=1)


def run_fold(tag, out, f, term_fn, alphas, workers=4):
    """term_fn(ctx, mouse) -> list of 3 (n, n) term matrices (block order = sp.train_sessions)."""
    ctx = fold_context(f)
    n, ids = ctx['n'], ctx['ids']
    assert n == N_SEEN
    memo = open_memo(f)
    truth = np.tile(ids, 3)
    per_mouse, diag = {}, {}
    for mouse in ('mice1', 'mice2'):
        t0 = time.time()
        with np.load(C166 / f'revised_f{f}_{mouse}.npz') as z:
            revised = z['revised']
        assert revised.shape == (3, n, n)
        terms = term_fn(ctx, mouse)
        assert len(terms) == 3 and all(t.shape == (n, n) for t in terms)
        # standalone diagnostic: term top-1 / top-100 identity hit rate
        t1 = np.mean([np.mean(np.argmax(t, 1) == np.arange(n)) for t in terms])
        rk = np.mean([np.mean((t > np.diag(t)[:, None]).sum(1) < 100) for t in terms])
        diag[mouse] = dict(term_top1=float(t1), term_top100=float(rk))
        log(tag, f'f{f} {mouse} term standalone top1 {100 * t1:.2f}% top100 {100 * rk:.2f}% '
                 f'({time.time() - t0:.0f}s, free {free_pct()}%)')
        preds = {a: np.concatenate([decode_mbr(fuse(r, t, a), ctx['utility'])
                                    for r, t in zip(revised, terms)]) for a in alphas}
        with np.load(EXP70 / f'f{f}_{mouse}.npz') as z:
            if 0.0 in preds:
                np.testing.assert_array_equal(ids[preds[0.0]], z['pred'])
            ctrl_pred, ctrl_score = z['pred'], z['score']
        scores = {a: eval_ocf_closed_bank(ids[v], truth, ctx['pix'], memo, n_workers=workers)
                  for a, v in preds.items()}
        if 0.0 in scores:
            np.testing.assert_allclose(scores[0.0], ctrl_score, atol=1e-4)
        scores[0.0] = ctrl_score.astype(np.float32)
        assert all(len(s) == 3 * n for s in scores.values())
        per_mouse[mouse] = scores
        np.savez_compressed(out / f'f{f}_{mouse}.npz', truth=truth,
                            **{f'pred_a{a:g}': ids[v] for a, v in preds.items()},
                            **{f'score_a{a:g}': s for a, s in scores.items()})
        chg = {a: int((ids[v] != ctrl_pred).sum()) for a, v in preds.items()}
        log(tag, f'f{f} {mouse} ({time.time() - t0:.0f}s):',
            {f'{a:g}': round(float(s.mean()), 3) for a, s in scores.items()}, 'changed', chg)
    rep = {'diag': diag, 'alpha': {}}
    for a in per_mouse['mice1']:
        e = {m: stats(sc[a], sc[0.0], n, seed=186 + f) for m, sc in per_mouse.items()}
        both = lambda k: np.concatenate([per_mouse[m][k] for m in ('mice1', 'mice2')])
        e['both'] = stats(both(a), both(0.0), n, seed=186 + f)
        rep['alpha'][f'{a:g}'] = e
    (out / f'f{f}.json').write_text(json.dumps(rep, indent=2))
    return rep


def main(tag, out, term_fn, folds=(0, 1), workers=4):
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rep0 = run_fold(tag, out, 0, term_fn, ALPHAS, workers)
    curve = {a: {k: rep0['alpha'][a][k]['candidate'] - rep0['alpha'][a][k]['control']
                 for k in ('mice1', 'mice2', 'both')} | {'z': rep0['alpha'][a]['both'].get('z')}
             for a in rep0['alpha']}
    for a, c in curve.items():
        log(tag, f'f0 alpha {a}: mice1 {c["mice1"]:+.3f} mice2 {c["mice2"]:+.3f} '
                 f'both {c["both"]:+.3f} z {c["z"] if c["z"] is None else round(c["z"], 2)}')
    best = max(rep0['alpha'], key=lambda a: rep0['alpha'][a]['both']['candidate'])
    sel = dict(selected_alpha=float(best), fold0_curve=curve, diag_f0=rep0['diag'])
    if float(best) == 0.0 or 1 not in folds:
        sel['verdict'] = 'KILL_F0' if float(best) == 0.0 else 'F0_ONLY'
    else:
        rep1 = run_fold(tag, out, 1, term_fn, (0.0, float(best)), workers)
        r = rep1['alpha'][best]
        sel['fold1'] = {k: dict(delta=r[k]['candidate'] - r[k]['control'], z=r[k].get('z'))
                        for k in ('mice1', 'mice2', 'both')}
        sel['diag_f1'] = rep1['diag']
        d, z = sel['fold1']['both']['delta'], sel['fold1']['both']['z'] or 0.0
        worst = min(sel['fold1']['mice1']['delta'], sel['fold1']['mice2']['delta'])
        sel['verdict'] = ('PASS' if d > 0 and z >= 2.0 and worst > 0 else
                          'WEAK_POSITIVE' if d > 0 else 'KILL_F1')
        log(tag, f'f1 read alpha {best}: {sel["fold1"]}')
    sel['wall_min'] = round((time.time() - t0) / 60, 1)
    sel['peak_rss_mb'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 0)
    (out / 'selection.json').write_text(json.dumps(sel, indent=2))
    log(tag, f'verdict {sel["verdict"]} alpha* {best} ({sel["wall_min"]} min)')
    return sel


def train_blocks(ctx, mouse):
    """(train, queries): train[s] (n,3,U,25) repeats 1-3, queries[s] (n,U,25) repeat 4."""
    raw, train = mouse_raw(ctx, mouse)
    return train, [x[:, 3] for x in raw]
