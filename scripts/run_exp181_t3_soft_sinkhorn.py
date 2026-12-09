"""EXP181: Task-3 soft Sinkhorn posterior (tau >= 0.5) before per-row MBR, on cached exp70 `revised`.

EXP166 arm D sharpened the posterior (p^(1/tau), tau in .05-.5) before Sinkhorn and lost, but its curve
rose monotonically with tau (22.56 / 22.64 / 22.78 / 23.29 vs control 24.38 on f0 mice1) and never
tested the unsharpened (tau = 1) or flattened (tau > 1) Bayesian marginal. Each T3 CV block holds every
glyph exactly once, so the column constraint is real evidence; MBR stays per row (keeps hub reuse).

Arms (decode only, posteriors fixed):
  A           control: per-row MBR on revised (= shipped exp70, asserted)
  S{t}_i{k}   log-Sinkhorn on revised^(1/t), k iterations, rows renormalised, then per-row MBR
  M{t}_l{l}   geometric mix: rows of revised^(1-l) * S{t}_i30^l (shrink toward the Sinkhorn marginal)
Selection on fold 0 only (best mean over both mice); fold 1 is one read of that single arm plus control.
Full 7,224 rows per mouse, exact PNG-parity OCF via the shared exp166 pair memo.
Output: runs/exp181_t3_soft_sinkhorn/ (gitignored).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
from scipy.special import logsumexp

from scripts.exp70_union_reranker import RUNS, eval_ocf_closed_bank
from scripts.run_exp166_t3_hungarian import CACHE as C166, EXP70, decode_mbr, fold_context, open_memo, stats

OUT = RUNS / 'exp181_t3_soft_sinkhorn'
TAUS = (0.75, 1.0, 1.5, 2.0, 3.0)
ITERS = (1, 3, 30)
MIX_TAUS = (1.0, 2.0)
LAMS = (0.25, 0.5)


def sinkhorn_log(logp, tau, iters):
    L = logp / tau
    for _ in range(iters):
        L = L - logsumexp(L, axis=0, keepdims=True)          # each glyph used once per block
        L = L - logsumexp(L, axis=1, keepdims=True)          # each row a distribution
    return L


def arms(revised, f0_selected=None):
    logp = np.log(np.maximum(revised.astype(np.float64), 1e-30))
    yield 'A', revised
    if f0_selected is not None:
        keys = [f0_selected]
    else:
        keys = [f'S{t:g}_i{k}' for t in TAUS for k in ITERS] + [f'M{t:g}_l{l:g}' for t in MIX_TAUS for l in LAMS]
    for key in keys:
        if key == 'A':
            continue
        if key.startswith('S'):
            t, k = key[1:].split('_i')
            L = sinkhorn_log(logp, float(t), int(k))
        else:
            t, l = key[1:].split('_l')
            S = sinkhorn_log(logp, float(t), 30)
            L = (1 - float(l)) * logp + float(l) * S
            L = L - logsumexp(L, axis=1, keepdims=True)
        yield key, np.exp(L)


def run_fold(f, selected, workers):
    ctx = fold_context(f)
    n, ids = ctx['n'], ctx['ids']
    memo = open_memo(f)
    truth = np.tile(ids, 3)
    per_mouse = {}
    for mouse in ('mice1', 'mice2'):
        t0 = time.time()
        with np.load(C166 / f'revised_f{f}_{mouse}.npz') as z:
            revised = z['revised']
        preds = {}
        for r in revised:
            for k, p in arms(r, selected):
                preds.setdefault(k, []).append(decode_mbr(p, ctx['utility']))
        preds = {k: np.concatenate(v) for k, v in preds.items()}
        with np.load(EXP70 / f'f{f}_{mouse}.npz') as z:
            np.testing.assert_array_equal(ids[preds['A']], z['pred'])
        scores = {k: eval_ocf_closed_bank(ids[v], truth, ctx['pix'], memo, n_workers=workers)
                  for k, v in preds.items()}
        assert all(len(s) == 3 * n for s in scores.values())
        per_mouse[mouse] = scores
        print(f'f{f} {mouse} ({time.time() - t0:.0f}s):',
              {k: round(float(v.mean()), 3) for k, v in scores.items()}, flush=True)
    report = {}
    for arm in per_mouse['mice1']:
        entry = {m: stats(sc[arm], sc['A'], n, seed=181 + f) for m, sc in per_mouse.items()}
        both = lambda k: np.concatenate([per_mouse[m][k] for m in ('mice1', 'mice2')])
        entry['both'] = stats(both(arm), both('A'), n, seed=181 + f)
        report[arm] = entry
    (OUT / f'f{f}.json').write_text(json.dumps(report, indent=2))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=3)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rep0 = run_fold(0, None, args.workers)
    best = max(rep0, key=lambda k: rep0[k]['both']['candidate'])
    (OUT / 'selection.json').write_text(json.dumps(dict(selected=best, fold0={
        k: dict(both=v['both']['candidate'], m1=v['mice1']['candidate'], m2=v['mice2']['candidate'])
        for k, v in rep0.items()}), indent=2))
    print('fold-0 selected:', best, rep0[best]['both'], flush=True)
    if best == 'A':
        print('control wins on fold 0: KILL, fold 1 not read', flush=True)
        return
    rep1 = run_fold(1, best, args.workers)
    print('fold-1 read:', best, rep1[best]['both'], {m: rep1[best][m]['delta_mean'] for m in ('mice1', 'mice2')},
          flush=True)


if __name__ == '__main__':
    main()
