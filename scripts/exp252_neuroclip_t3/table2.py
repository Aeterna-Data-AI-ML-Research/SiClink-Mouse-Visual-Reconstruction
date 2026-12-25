"""EXP252: a better approximate [prediction, truth] OCF table, learned from the exactly scored pairs.

Features per pair: the two existing approximate tables, blurred pixel correlations, and oriented-stroke correlations maximised over
+-2 px shifts. Boosted trees are fit on exact scores. Checked on prediction glyphs left out of the fit.
  python table2.py features | fit
"""
import sys, time
import numpy as np
from scipy.ndimage import gaussian_filter
from nc import N, OUT, REPO, pictures
pix = (pictures()[0] >= 128).astype('f4'); F = OUT / 'table2_features.npy'


def fields(s):
    p = np.pad(pix, ((0, 0), (4, 4), (4, 4))); g = lambda a, b: gaussian_filter(p, (0, s, s), order=(0, a, b)); xx, yy, xy = g(0, 2), g(2, 0), g(1, 1); return np.stack([xx, .5 * (xx + yy) + xy, yy, .5 * (xx + yy) - xy], 1).astype('f4')


def main():
    t0 = time.time()
    if sys.argv[1] == 'features':
        out = [np.load(OUT / 'util_full.npy'), np.load(REPO.parent / 'Untitled/.cache_tmp/hybrid_exact_ocf_2748.npz')['S'].astype('f4')]
        for s, k in ((1, 1), (2, 2), (4, 4)):
            f = fields(s)[..., k // 2::k, k // 2::k] if k > 1 else fields(s); f /= np.linalg.norm(f.reshape(N, -1), axis=1)[:, None, None, None]; e = np.sqrt((f**2).sum(1)); e = e / np.linalg.norm(e.reshape(N, -1), axis=1)[:, None, None]; best = be = None
            sh = {1: [(y, x) for y in (-2, -1, 0, 1, 2) for x in (-2, -1, 0, 1, 2)], 2: [(y, x) for y in (-1, 0, 1) for x in (-1, 0, 1)], 4: [(0, 0)]}[k]
            for y, x in sh:
                c = f.reshape(N, -1) @ np.roll(f, (y, x), (2, 3)).reshape(N, -1).T; best = c if best is None else np.maximum(best, c); c = e.reshape(N, -1) @ np.roll(e, (y, x), (1, 2)).reshape(N, -1).T; be = c if be is None else np.maximum(be, c)
            out += [best, be]; print('scale', s, len(sh), 'shifts', f'{time.time()-t0:.0f}s', flush=True)
        L = np.stack([np.sqrt((fields(s)**2).sum((1, 2, 3))) for s in (1, 2, 4)], 1); L = np.log(L)
        for k in range(3): out += [np.broadcast_to(L[:, k:k+1], (N, N)), np.broadcast_to(L[:, k], (N, N))]
        np.save(F, np.stack(out, -1).astype('f4')); print('saved', time.time() - t0); return
    from sklearn.ensemble import HistGradientBoostingRegressor as H
    X = np.load(F); T = np.load(OUT / 'ocf_partial.npy'); print('loaded', round(time.time() - t0), 's', flush=True); i, j = np.nonzero(np.isfinite(T)); ok = i != j; i, j = i[ok], j[ok]; y = np.asarray(T)[i, j]; full = np.flatnonzero(np.bincount(i, minlength=N) >= N - 1); r = np.random.default_rng(0); test = np.isin(np.arange(N), np.r_[r.permutation(N)[:400], full[::2]])
    tr = np.flatnonzero(~test[i]); te = np.flatnonzero(test[i]); tr = r.permutation(tr)[:250000]; g = lambda k: np.asarray(X[i[k], j[k]]); m = H(max_iter=250, learning_rate=.1, max_leaf_nodes=63, min_samples_leaf=60, early_stopping=False).fit(g(tr), y[tr]); p = m.predict(g(te)); u = X[i[te], j[te], 0]
    rep = lambda q, n: print(f'{n}: mean abs error {abs(q - y[te]).mean():.3f}, corr {np.corrcoef(q, y[te])[0, 1]:.3f}, max {abs(q - y[te]).max():.1f}'); print('left-out prediction glyphs', test.sum(), 'pairs', len(te)); rep(u, 'current table'); rep(p, 'new table')
    for a in full[::2]:
        k = np.flatnonzero(i[te] == a)
        if a == full[0]: print('  complete left-out rows: bias of current vs new')
        print('   ', a, round(float((u[k] - y[te][k]).mean()), 2), round(float((p[k] - y[te][k]).mean()), 2), '| corr', round(float(np.corrcoef(u[k], y[te][k])[0, 1]), 3), round(float(np.corrcoef(p[k], y[te][k])[0, 1]), 3))
    al = r.permutation(len(i))[:400000]; m = H(max_iter=250, learning_rate=.1, max_leaf_nodes=63, min_samples_leaf=60, early_stopping=False).fit(g(al), y[al]); P = np.concatenate([m.predict(np.asarray(X[a:a+100]).reshape(-1, X.shape[-1])).reshape(-1, N) for a in range(0, N, 100)]).astype('f4'); P[i, j] = y; np.fill_diagonal(P, 100); np.save(OUT / 'table2.npy', P.clip(0, 100)); print('saved', round(time.time() - t0), 's')


main()
