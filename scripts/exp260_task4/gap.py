"""EXP260: is the limit the information in the responses or the fixed set of practice images? For simulated responses (true image known, left out of the candidates) and for known characters kept out:
how much better does the true image explain the response than the best practice image (in nats)? A large lead means that a search beyond the practice images would find better drawings.
usage: gap.py mouse recording enc"""
import sys
import numpy as np
from dec import T, data
m, j, enc = sys.argv[1], int(sys.argv[2]), sys.argv[3]
d = data(m, j, enc, 300)
kind = np.load(T / 'pool.npz')['kind']
rng = np.random.default_rng(0)
f = lambda a, b: -.5 * ((a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T)
for n in (20, d['K']):
    S = d['H'] @ d['H'].T + np.diag(d['noise']**2 / n)
    L = np.linalg.cholesky(np.linalg.inv(S.astype('f8')))
    X = d['P'] @ L
    sets = [(f'simulated, {q}', rng.choice(np.flatnonzero(kind == k), 200)) for k, q in ((1, 'font characters'), (2, 'recombined'), (3, 'random strokes'))] if n == 20 else [('known characters kept out, REAL responses', d['held'])]
    for name, i in sets:
        Q = X[i] + rng.normal(size=(len(i), X.shape[1])) if n == 20 else d['Y'][i] @ L
        ll = f(Q, X)
        own = ll[np.arange(len(i)), i].copy()
        ll[:, d['held']] = -1e9
        ll[np.arange(len(i)), i] = -1e9
        g = own - ll.max(1)
        print(f'{m} {j} {name}, {n} repeats: lead of the true image over the best practice image, median {np.median(g):.1f} nats (10% {np.quantile(g, .1):.1f}, 90% {np.quantile(g, .9):.1f}); it wins in {np.mean(g > 0):.2f}')
