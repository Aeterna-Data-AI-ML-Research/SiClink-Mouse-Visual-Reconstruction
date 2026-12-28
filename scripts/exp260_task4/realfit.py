"""EXP260, checks from an outside plan (Dec 25): (1) do the real Task 4 shapes fit the practice set as well as shapes made from it? A shape of an unknown sort would leave a larger error at its best practice image.
(2) which mixture of sorts explains the real shapes? (3) is the trial noise of the test trials the same as in training? (4) would weighting trials by their gain, or leaving out odd ones, make better averages?
A diagnosis only: nothing here is fed back into the drawings. On this computer only.      usage: realfit.py mouse"""
import sys
import numpy as np
from scipy.optimize import nnls
from scipy.special import logsumexp
from dec import T, data
m, M, rng = sys.argv[1], 300, np.random.default_rng(0)
d = data(m, 6, '_F', M, .5, None, 'ooff')
p = np.load(T / 'poolo.npz')
kind = p['kind']
use = np.array([1, 1, 1, .5, 0, 0, 0, 0, 0, 0])[kind]
w = np.flatnonzero(use > 0)
L = np.linalg.cholesky(np.linalg.inv((d['H'] @ d['H'].T + np.diag(d['noise']**2 / 20)).astype('f8'))).astype('f4')
X, Q = d['P'][w] @ L, d['Q'] @ L
n2, lp, k = (X**2).sum(1), np.log(use[w]).astype('f4'), kind[w]


def look(q, own=None):
    l = q @ X.T - .5 * n2
    if own is not None:
        l[np.arange(len(q)), own] = -1e9
    r = ((q**2).sum(1) - 2 * l.max(1)) / M
    return r, k[(l + lp).argmax(1)]


N = ['known', 'font', 'recombined', 'strokes']
r, b = look(Q)
real = np.bincount(b, minlength=4) / len(b)
print(f'{m} real shapes: error at the best practice image {r.mean():.3f} (10% {np.quantile(r, .1):.2f}, 90% {np.quantile(r, .9):.2f}), size of the response {(Q**2).sum(1).mean() / M:.2f}; best image is ' + ', '.join(f'{a} {x:.0%}' for a, x in zip(N, real)))
C = []
for q in range(4):
    v = rng.choice(np.flatnonzero(k == q), 600, replace=False)
    s = X[v] + rng.normal(size=(600, M)).astype('f4')
    a, c = look(s, v)
    C.append(np.bincount(c, minlength=4) / 600)
    print(f'{m} simulated {N[q]:10s}: error {a.mean():.3f} (10% {np.quantile(a, .1):.2f}, 90% {np.quantile(a, .9):.2f}), size {(s**2).sum(1).mean() / M:.2f}; best image is ' + ', '.join(f'{x} {y:.0%}' for x, y in zip(N, C[-1])))
A = np.array(C).T
z = nnls(np.r_[A, 10 * np.ones((1, 4))], np.r_[real, 10])[0]
print(f'{m} mixture that explains the real shapes: ' + ', '.join(f'{a} {x:.0%}' for a, x in zip(N, z / z.sum())))
f = np.load(T / f'f_{m}_6.npz')
W = np.load(T / f'e_{m}_6_F.npz')['W']
tr, te = f['tr'] @ W, f['te'] @ W
vt, ve = tr.var(1, ddof=1).mean(0), te.var(1, ddof=1).mean(0)
print(f'{m} noise of one trial, test / training: {ve.sum() / vt.sum():.3f} (single directions 10% to 90%: {np.quantile(ve / vt, .1):.2f} to {np.quantile(ve / vt, .9):.2f})')
o = np.load(T / f'ooff_{m}.npz')
i = o['ids']
Z, F_ = d['one'][i], None                                                        # [character, 5, M] single trials in the space of the drawings
P0 = o['pred'].astype('f4') @ W
c = d['P'] * 0
V = np.linalg.lstsq((tr[i[:900]].reshape(-1, W.shape[0]) - tr[i[:900]].reshape(-1, W.shape[0]).mean(0)), Z[:900].reshape(-1, M) - Z[:900].reshape(-1, M).mean(0), rcond=None)[0]
P0 = P0 @ V
g = f['tr'][i].reshape(len(i), 5, -1)
raw = g.mean(2) - g.mean() + 1.                                                  # overall activity of a trial, around 1
raw = np.clip(1 + (raw - raw.mean(1, keepdims=True)) , .3, 3)
dist = ((Z - Z.mean(1, keepdims=True))**2).sum(2)
odd = (dist.argsort(1).argsort(1) < 4).astype('f4')
half = rng.permutation(len(i)) < len(i) // 2


def bits(Y):
    s = []
    for a, b_ in ((half, ~half), (~half, half)):
        pa, ya = P0[a], Y[a]
        g_ = ((pa - pa.mean(0)) * (ya - ya.mean(0))).sum() / ((pa - pa.mean(0))**2).sum()
        e = ya - ya.mean(0) - g_ * (pa - pa.mean(0))
        S = np.cov(e.T)
        S = .5 * S + .5 * np.diag(np.diag(S))
        R = np.linalg.cholesky(np.linalg.inv(S))
        x, y = (g_ * (P0[b_] - pa.mean(0))) @ R, (Y[b_] - ya.mean(0)) @ R
        l = y @ x.T - .5 * (x**2).sum(1)
        l = l - logsumexp(l, 1, keepdims=True)
        s += list(np.diag(l) / np.log(2) + np.log2(b_.sum()))
    return np.array(s)


base = bits(Z.mean(1))
print(f'{m} evidence for the true character with plain averages {base.mean():.2f} bits of {np.log2(half.sum()):.1f}')
for name, q in (('trials weighted by their activity', raw), ('weighted against it', 1 / raw), ('oddest of the 5 trials left out', odd)):
    y = (Z * q[..., None]).sum(1) / q.sum(1)[:, None]
    e = bits(y) - base
    print(f'{m}   {name}: {e.mean():+.3f} +- {e.std() / len(e)**.5:.3f} bits')
