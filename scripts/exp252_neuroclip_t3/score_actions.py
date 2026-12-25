"""EXP252: exact OCF of chosen glyphs, paired by query. Usage: score_actions.py ACTIONS.npz [variant ...] [--official]

By default pairs not already officially scored use the Apple-GPU scorer, which matched 4,096 official scores to within 0.05.
--official rescores everything missing with the untouched CPU scorer.
"""
import sys, json
import multiprocessing as mp
import numpy as np
from ocf_table import N, OUT, REPO, known, pix, score


def cpu(a):
    from src.ocf.score import score as official
    return official(pix[a[0]], pix[a[1]], device='cpu', batch_size=16)


def cpu_images(a):
    """official CPU score of arbitrary 0..1 images against binary targets, used by synth_eval.py --official"""
    from src.ocf.score import score as official
    return official(a[0], a[1], device='cpu', batch_size=16)


def main():
    z = np.load(OUT / sys.argv[1]); off = '--official' in sys.argv
    names = [v for v in sys.argv[2:] if not v.startswith('--')] or sorted({k.split('_', 3)[3] for k in z.files})
    rows = sorted({tuple(k.split('_', 3)[:3]) for k in z.files})
    ids = np.load(OUT / 'fold_ids.npz')
    T = np.full((N, N), np.nan, 'f4'); i, j, v = known(); T[i, j] = v; np.fill_diagonal(T, 100)
    memo = OUT / ('memo_official.npz' if off else 'memo_gpu.npz')
    if memo.exists():
        q = np.load(memo); T[q['i'], q['j']] = q['v']
    A = {n: np.stack([z['_'.join(r) + '_' + n] for r in rows]).astype(int) for n in names}
    G = np.stack([ids['f' + r[0]] for r in rows])
    key = np.unique(np.concatenate([(a * N + G)[np.isnan(T[a, G])] for a in A.values()]))
    print('pairs to score', len(key), 'official CPU' if off else 'GPU', flush=True)
    if len(key):
        a, b = np.divmod(key, N)
        if off:
            with mp.get_context('spawn').Pool(4) as pool:
                s = np.concatenate(pool.map(cpu, [(a[k:k+48], b[k:k+48]) for k in range(0, len(a), 48)], chunksize=1))
        else:
            s = score(a, b, 128)
        T[a, b] = s
        if memo.exists():
            a, b, s = np.r_[q['i'], a], np.r_[q['j'], b], np.r_[q['v'], s]
        np.savez(memo, i=a, j=b, v=s)
    base = None
    for n in names:
        x = T[A[n], G]; assert np.isfinite(x).all()
        m = {k: round(float(np.mean([x[c].mean() for c, r in enumerate(rows) if r[1] == k])), 3) for k in sorted({r[1] for r in rows})}
        s = f'{n:14s} OCF {x.mean():.3f} {m}'
        if base is not None:       # bootstrap over glyphs, which repeat across sessions, mice and folds
            d = x - base; g = np.zeros(N); c = np.zeros(N); np.add.at(g, G.ravel(), d.ravel()); np.add.at(c, G.ravel(), 1)
            k = c > 0; B = np.random.default_rng(0).integers(0, k.sum(), (2000, k.sum())); t = g[k][B].sum(1) / c[k][B].sum(1)
            s += f' | vs {names[0]} {d.mean():+.3f}, 95% {np.quantile(t, .025):+.3f} to {np.quantile(t, .975):+.3f}, z {d.mean()/t.std():.1f}'
        else:
            base = x
        print(s, flush=True)


if __name__ == '__main__':
    main()
