"""EXP260: would realfit.py notice shapes of a sort that is missing from the practice set? One sort at a time is taken out, shapes of that sort are simulated and their error at the best remaining practice image is compared
with the error of the real shapes. A diagnosis only, on this computer only.      usage: unknown.py mouse"""
import sys
import numpy as np
from dec import T, data
m, M, rng = sys.argv[1], 300, np.random.default_rng(0)
d = data(m, 6, '_F', M, .5, None, 'ooff')
k = np.load(T / 'poolo.npz')['kind']
L = np.linalg.cholesky(np.linalg.inv((d['H'] @ d['H'].T + np.diag(d['noise']**2 / 20)).astype('f8'))).astype('f4')
w = np.flatnonzero(k < 4)
X, Q, k = d['P'][w] @ L, d['Q'] @ L, k[w]


def err(q, ok):
    x = X[ok]
    return ((q**2).sum(1) - 2 * (q @ x.T - .5 * (x**2).sum(1)).max(1)) / M


print(m, 'features', np.load(T / f'f_{m}_6.npz')['te'].shape, 'real shapes, all sorts', round(float(err(Q, k >= 0).mean()), 3))
for q, a in ((3, 'strokes'), (2, 'recombined')):
    v = rng.choice(np.flatnonzero(k == q), 400, replace=False)
    s = X[v] + rng.normal(size=(400, M)).astype('f4')
    full = []
    for i in range(0, 400, 100):
        x = np.ones(len(k), bool); x[v[i:i + 100]] = False
        full.append(err(s[i:i + 100], x))
    print(f'{m} {a}: simulated, sort in the set {np.concatenate(full).mean():.3f}, sort missing {err(s, k != q).mean():.3f}; real shapes without this sort in the set {err(Q, k != q).mean():.3f}')
