"""EXP262: design.py continued. Where does the extra likeness among the 300 new shapes come from: a few broad directions (for example much or little ink), or groups of shapes that share parts?
A DIAGNOSIS on this computer: nothing goes back into a model, weight or drawing.
usage: design2.py mouse"""
import sys
import numpy as np
from pathlib import Path
T = Path('/tmp/siclink260')
m = sys.argv[1]
f, e = np.load(T / f'f_{m}_6.npz'), np.load(T / f'e_{m}_6_famb.npz')
W = e['W'].astype('f4')
tr, te = f['tr'].astype('f4') @ W, f['te'].astype('f4') @ W
c = tr.mean((0, 1))
rng = np.random.default_rng(0)
# broad directions of the TRAINING characters, from two halves of the repeats (free of noise bias)
a, b = tr[:, :2].mean(1) - c, tr[:, 2:].mean(1) - c
S = (a.T @ b + b.T @ a) / (2 * len(a))
ev, V = np.linalg.eigh(S)
ev, V = ev[::-1], V[:, ::-1]
print(f'{m}: signal variance of the training characters along their 8 broadest directions', np.round(ev[:8], 2).tolist(), '| all', round(float(ev.sum()), 1))
ta, tb = te[:, :10].mean(1) - c, te[:, 10:].mean(1) - c
pa, pb, qa, qb = ta @ V[:, :8], tb @ V[:, :8], a @ V[:, :8], b @ V[:, :8]
print('direction | training: mean, variance | new shapes: mean, variance (both free of noise bias) | new shapes: 5 / 25 / 50 / 75 / 95% points, training the same')
for k in range(8):
    x, y = (pa[:, k] + pb[:, k]) / 2, (qa[:, k] + qb[:, k]) / 2
    print(f'   {k + 1} | {y.mean():+.2f}, {np.mean((qa[:, k] - qa[:, k].mean()) * (qb[:, k] - qb[:, k].mean())):.2f} | {x.mean():+.2f}, {np.mean((pa[:, k] - pa[:, k].mean()) * (pb[:, k] - pb[:, k].mean())):.2f} | '
          + ' '.join(f'{v:+.1f}' for v in np.quantile(x, [.05, .25, .5, .75, .95])) + ' , ' + ' '.join(f'{v:+.1f}' for v in np.quantile(y, [.05, .25, .5, .75, .95])))


def tail(a, b, drop):
    """likeness of pairs after the `drop` broadest training directions are taken out and each set is centred on itself"""
    P = np.eye(V.shape[0], dtype='f4') - V[:, :drop] @ V[:, :drop].T if drop else np.eye(V.shape[0], dtype='f4')
    a, b = (a - a.mean(0)) @ P, (b - b.mean(0)) @ P
    n = len(a)
    G = (a @ b.T + b @ a.T) / 2
    R = G / (np.trace(G) / n)
    off = R[~np.eye(n, dtype=bool)]
    ev = np.linalg.eigvalsh(G)[::-1]
    return np.trace(G) / n, ev[:3].sum() / np.trace(G), ev[:10].sum() / np.trace(G), np.quantile(off, .99), np.quantile(off, .999), np.sort(R - 9 * np.eye(n), 1)[:, -1].mean()


def halves(x, k):
    i = np.argsort(rng.random(x.shape[:2]), 1)[:, :k]
    y = np.take_along_axis(x, i[:, :, None], 1) - c
    return y[:, :k // 2].mean(1), y[:, k // 2:].mean(1)


print('after taking out broad directions and centring each set on itself (4 repeats each): signal power | share of the 3 / 10 largest directions | likeness of pairs 99%, 99.9% | mean likeness to the most alike other shape')
for drop in (0, 1, 3, 10, 30):
    r = np.array([tail(*halves(te, 4), drop) for _ in range(12)])
    t = np.array([tail(*halves(tr[rng.choice(2748, 300, replace=False)][:, :4], 4), drop) for _ in range(24)])
    g = lambda v: f'{v[0]:.2f} | {v[1]:.3f} / {v[2]:.3f} | {v[3]:.2f}, {v[4]:.2f} | {v[5]:.2f}'
    print(f'   {drop:2d} directions out: new shapes {g(r.mean(0))}   training {g(t.mean(0))}   difference in spreads of training sets', np.round((r.mean(0) - t.mean(0)) / t.std(0), 1).tolist())
# groups among the new shapes with all 20 repeats: joined step by step (average linkage on the noise-free likeness)
from scipy.cluster.hierarchy import linkage, fcluster
x = te.mean(1) - c
x = x - x.mean(0)
G = (ta - ta.mean(0)) @ (tb - tb.mean(0)).T
G = (G + G.T) / 2
p = np.clip(np.diag(G), np.median(np.diag(G)) * .2, None)
R = G / np.sqrt(p[:, None] * p[None])
D = 1 - np.clip(R, -1, 1)
np.fill_diagonal(D, 0)
Z = linkage(D[np.triu_indices(300, 1)], 'average')
for thr in (.3, .5, .7):
    lab = fcluster(Z, thr, 'distance')
    sz = np.sort(np.bincount(lab))[::-1]
    print(f'groups of new shapes at a distance below {thr}: {np.sum(sz > 1)} groups with more than one shape, sizes {sz[:14].tolist()}, shapes alone {int(np.sum(sz == 1))}')
np.save(f'/tmp/siclink262/design_R_{m}.npy', R.astype('f4'))
