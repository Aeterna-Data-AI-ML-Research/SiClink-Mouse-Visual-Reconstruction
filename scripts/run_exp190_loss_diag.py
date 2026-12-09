"""EXP190: where T2/T3 OCF is lost — diagnostic figures from existing CV outputs (no training).

T3: shipped exp70 CV rows (runs/exp70_union_reranker/f{0,1}_{mouse}.npz: pred, truth,
score; 7,224 rows per mouse-fold) + cached exp70 revised posteriors (EXP166 cache) for
the posterior rank of the truth glyph.
T2: runs/exp168_t2_self_train/f{0,1}/outer_per_sample.npz (per-sample OCF only, 2408
rows per mouse x session; no preds/ranks were saved, so T2 gets the hit/miss split only).

Figures -> runs/exp190_loss_diag/figs/, numbers -> runs/exp190_loss_diag/REPORT.json.
Usage: python -m scripts.run_exp190_loss_diag
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from scripts.exp70_union_reranker import RUNS, load_paths, make_fold_splits

OUT = RUNS / 'exp190_loss_diag'
FIGS = OUT / 'figs'


def complexity(b):
    """Ink boundary pixels (4-neighbour) — a stroke-count/complexity proxy."""
    return (b & ~ndimage.binary_erosion(b)).sum((1, 2))


def t3_rows(img):
    rows = []
    for f in (0, 1):
        ids = make_fold_splits(img, seed=0)[f].seen_targets
        n = len(ids)
        for mouse in ('mice1', 'mice2'):
            with np.load(RUNS / 'exp70_union_reranker' / f'f{f}_{mouse}.npz') as z:
                pred, truth, score = z['pred'], z['truth'], z['score']
            with np.load(RUNS / 'exp166_t3_hungarian' / 'cache' / f'revised_f{f}_{mouse}.npz') as z:
                rev = z['revised']
            np.testing.assert_array_equal(truth, np.tile(ids, 3))
            j = np.arange(n)
            rank = np.concatenate([(r > r[j, j][:, None]).sum(1) for r in rev])   # 0 = truth is top-1
            ptrue = np.concatenate([r[j, j] for r in rev])
            rows.append(dict(f=np.full(3 * n, f), mouse=np.full(3 * n, int(mouse[-1])), pred=pred,
                             truth=truth, score=score.astype(np.float64), rank=rank, ptrue=ptrue))
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


def binned(x, y, edges):
    q = np.digitize(x, edges)
    return [float(y[q == i].mean()) if (q == i).any() else None for i in range(len(edges) + 1)]


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    img = np.load(load_paths().official / 'train/pictures.npz')['images']
    b = img >= 128
    ink, cx = b.mean((1, 2)), complexity(b)
    t3 = t3_rows(img)
    hit = t3['pred'] == t3['truth']
    s = t3['score']
    t2 = []
    for f in (0, 1):
        with np.load(RUNS / 'exp168_t2_self_train' / f'f{f}' / 'outer_per_sample.npz') as z:
            t2 += [z[k] for k in z.files]
    t2 = np.concatenate(t2)
    t2hit = t2 >= 99.999
    rep = dict(
        T3=dict(rows=int(len(s)), mean=float(s.mean()), exact_hit_rate=float(hit.mean()),
                mean_hit=float(s[hit].mean()), mean_miss=float(s[~hit].mean()),
                share_of_score_from_hits=float(s[hit].sum() / s.sum()),
                ceiling_if_all_hit=100.0,
                miss_ocf_pct={p: float(np.percentile(s[~hit], p)) for p in (10, 25, 50, 75, 90)},
                truth_rank_recall={k: float((t3['rank'] < k).mean()) for k in (1, 5, 10, 50, 100, 200, 500)},
                mean_ocf_by_truth_rank={f'<{k}': float(s[(t3['rank'] < k) & (t3['rank'] >= lo)].mean())
                                        for lo, k in ((0, 1), (1, 5), (5, 20), (20, 100), (100, 500), (500, 99999))},
                per_mouse={m: dict(mean=float(s[t3['mouse'] == m].mean()),
                                   hit=float(hit[t3['mouse'] == m].mean())) for m in (1, 2)}),
        T2=dict(rows=int(len(t2)), mean=float(t2.mean()), exact_hit_rate=float(t2hit.mean()),
                mean_miss=float(t2[~t2hit].mean()),
                share_of_score_from_hits=float(t2[t2hit].sum() / t2.sum())))
    miss = ~hit
    tink, tcx = ink[t3['truth']], cx[t3['truth']]
    ie, ce = np.quantile(tink, [.2, .4, .6, .8]), np.quantile(tcx, [.2, .4, .6, .8])
    rep['T3']['miss_ocf_by_truth_ink_quintile'] = binned(tink[miss], s[miss], ie)
    rep['T3']['hit_rate_by_truth_ink_quintile'] = binned(tink, hit.astype(float), ie)
    rep['T3']['miss_ocf_by_truth_complexity_quintile'] = binned(tcx[miss], s[miss], ce)
    rep['T3']['hit_rate_by_truth_complexity_quintile'] = binned(tcx, hit.astype(float), ce)
    pink = ink[t3['pred']]
    rep['T3']['miss_pred_minus_truth_ink_mean'] = float((pink - tink)[miss].mean())
    (OUT / 'REPORT.json').write_text(json.dumps(rep, indent=2))

    bins = np.arange(0, 101, 2)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, (name, x, h) in zip(axes, [('T3 (exp70 CV, 28,896 rows)', s, hit), ('T2 (exp168 outer, per sample)', t2, t2hit)]):
        ax.hist(x[~h], bins=bins, color='#c0504d', alpha=.8, label=f'miss {100 * (~h).mean():.1f}% (mean {x[~h].mean():.1f})')
        ax.hist(x[h], bins=bins, color='#4a6fa5', alpha=.8, label=f'exact hit {100 * h.mean():.1f}%')
        ax.set(title=name, xlabel='row OCF', ylabel='rows')
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / 'ocf_hit_vs_miss.png', dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, (x, lab, e) in zip(axes, [(tink, 'truth ink fraction', ie), (tcx, 'truth boundary pixels (complexity)', ce)]):
        ax.scatter(x[miss], s[miss], s=1, alpha=.08, color='#c0504d')
        q = np.digitize(x[miss], e)
        mids = [np.median(x[miss][q == i]) for i in range(5)]
        ax.plot(mids, [s[miss][q == i].mean() for i in range(5)], 'k-o', label='quintile mean (misses)')
        ax2 = ax.twinx()
        qa = np.digitize(x, e)
        ax2.plot([np.median(x[qa == i]) for i in range(5)], [100 * hit[qa == i].mean() for i in range(5)],
                 's--', color='#4a6fa5', label='exact-hit %')
        ax2.set_ylabel('exact-hit %', color='#4a6fa5')
        ax.set(xlabel=lab, ylabel='miss OCF', title=f'T3 misses vs {lab}')
        ax.legend(loc='lower left')
    fig.tight_layout()
    fig.savefig(FIGS / 't3_miss_vs_ink_complexity.png', dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    r = t3['rank']
    edges = np.unique(np.round(np.logspace(0, np.log10(2408), 25)).astype(int))
    q = np.digitize(r + 1, edges)
    xs = [np.exp(np.log(r[q == i] + 1).mean()) for i in range(len(edges) + 1) if (q == i).any()]
    ys = [s[q == i].mean() for i in range(len(edges) + 1) if (q == i).any()]
    axes[0].plot(xs, ys, 'o-')
    axes[0].set(xscale='log', xlabel='posterior rank of truth (1 = top)', ylabel='mean row OCF',
                title='T3: OCF vs where the truth sits in the posterior')
    ks = np.unique(np.round(np.logspace(0, np.log10(2408), 60)).astype(int))
    axes[1].plot(ks, [100 * (r < k).mean() for k in ks])
    axes[1].set(xscale='log', xlabel='k', ylabel='% rows with truth in top-k', title='T3 truth recall@k (exp70 revised)')
    for a in axes:
        a.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(FIGS / 't3_rank_vs_ocf.png', dpi=150)
    plt.close(fig)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
