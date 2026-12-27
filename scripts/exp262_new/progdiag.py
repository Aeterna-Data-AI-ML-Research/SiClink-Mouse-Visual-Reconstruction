"""EXP262: does a sample of a drawing program look like the real shapes? (1) distance of the two clouds of responses (kernel distance MMD, several widths, unbiased, x 1000; 0 = same cloud); (2) shares of the sorts (shares.py) and their total difference to the real ones.
Controls: real characters with the stroke counts of the real shapes; random halves of the real shapes against each other.      A DIAGNOSIS on this computer, nothing is fed back.      usage: progdiag.py mouse pool tag"""
import sys, importlib
import numpy as np
from diag import load, lme, ev, em, D
T = '/tmp/siclink260/'; m, pool, tag = sys.argv[1:4]; d = load(m); P, lab, fam, ink, q = d['P'], d['lab'].copy(), d['fam'], d['ink'], d['q']; rng = np.random.default_rng(0); N = 2748
u = np.load(D / f'up_e/lin_{m}.npz'); X = (np.load(T + f'e_{m}_6{tag}.npz')['pred'][N:].astype('f4') @ u['lin'] + u['off']) @ d['L']; code = np.load(T + f'{pool}.npz')['code'][N:]
names = [' '.join(x) for x in importlib.import_module(sys.argv[4] if len(sys.argv) > 4 else 'programs').PROG]
lab[lab == 0] = 1; S = {f: np.flatnonzero((lab == i) & (ink < .22)) for i, f in enumerate(fam) if i > 0}; W = {k: np.asarray(P[np.sort(rng.choice(j, min(len(j), 8000), replace=False))]) for k, j in S.items() if len(j) > 300}
def shares(x): return em(np.array([lme(ev(x, w)) for w in W.values()]).T)
no = lambda n: rng.normal(size=(n, 300)).astype('f4'); sq = lambda a, b: (a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T
s0 = np.median(sq(q, q)[np.triu_indices(300, 1)])
def mmd(a, b, same=False):
    o = 0.
    for f in (.25, .5, 1., 2.):
        k = lambda x, y: np.exp(-sq(x, y) / (f * s0)); A, B, C = k(a, a), k(b, b), k(a, b); n, p = len(a), len(b)
        o += (A.sum() - n) / n / (n - 1) + (B.sum() - p) / p / (p - 1) - 2 * C.mean()
    return 1e3 * o / 4
r = shares(q); print(f'{m} {"":26s}  MMD   sorts | ' + ' '.join(f'{k[:9]:>9s}' for k in W)); f = lambda n, a, x: print(f'   {n:28s} {a:6.1f} {50 * np.abs(x - r).sum():5.0f}% | ' + ' '.join(f'{100 * v:9.0f}' for v in x), flush=True)
f('REAL', 0, r); h = [rng.permutation(300) for _ in range(20)]; v = [mmd(q[i[:150]], q[i[150:]]) for i in h]; print(f'   halves of the real shapes against each other: {np.mean(v):.1f} +- {np.std(v):.1f}')
z = np.load(D / f'strokes_{m}.npz')['W']; i0 = np.flatnonzero(d['lab'] <= 1); a = np.flatnonzero(z[:len(i0)] > 0); i = i0[rng.choice(a, 500, p=z[a] / z[a].sum())]; x = np.asarray(P[np.sort(i)]) + no(500); f('characters, same strokes', mmd(q, x), shares(x))
for k in W: x = W[k][rng.choice(len(W[k]), 500)] + no(500); f('all of: ' + k, mmd(q, x), shares(x))
for p, n in enumerate(names): x = X[code == p] + no(int((code == p).sum())); f(n, mmd(q, x), shares(x))
