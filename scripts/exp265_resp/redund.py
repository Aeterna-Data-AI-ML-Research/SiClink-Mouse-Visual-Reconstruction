"""EXP265: what is the repeatable TIME COURSE of the units (the part the vision models miss most)? Two checks on session 6 training trials:
(1) does it follow from the measured strength of the response? Totals of repeats 0-1 (all units, linear and squared, ridge) -> time course of repeats 2-4, fitted on half the characters, judged on the other half;
    control: time course of repeats 0-1 -> time course of repeats 2-4 (limit set by the noise of two repeats).
(2) is it tied to the picture? Average time course of the 20 most similar pictures (blurred pixels) as prediction, next to the same for the totals.
Share of the repeatable part explained, noise-whitened space.     usage: redund.py mouse"""
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
T = Path('/tmp/siclink260'); m = sys.argv[1]
f, o = np.load(T / f'f_{m}_6.npz'), np.load(T / f'oofg_{m}.npz')
ids = o['ids']; x = f['tr'].astype('f8')[ids]; n, K, D = x.shape; U = D // 12
x = x - x.mean((0, 1)); Y = x.mean(1)
r = (x - Y[:, None]).reshape(-1, D); S = r.T @ r / (n * (K - 1)); del r
l, E = np.linalg.eigh(S); l = l.clip(1e-9); l2 = .55 * l + .45 * l.mean(); Wh = E / np.sqrt(l2)
tot = np.kron(np.eye(U), np.ones((12, 12)) / 12); Mt, Mc = tot @ Wh, (np.eye(D) - tot) @ Wh
def share(target, pred, M, k):                                               # target: average of k repeats
    noise = (M.T @ (S / k) @ M).trace(); yw, pw = target @ M, pred @ M
    return 1 - (((yw - pw)**2).sum(1).mean() - noise) / ((yw**2).sum(1).mean() - noise)
a, b = x[:, :2].mean(1), x[:, 2:].mean(1)
rng = np.random.default_rng(2); pm = rng.permutation(n); fit, sel = pm[:n // 2], pm[n // 2:]
def rr(X, y, lam):
    X1 = np.c_[X, np.ones(len(X))]; G = X1.T @ X1; R_ = lam * np.trace(G) / len(G) * np.eye(len(G)); R_[-1, -1] = 0
    return lambda Z: np.c_[Z, np.ones(len(Z))] @ np.linalg.solve(G + R_, X1.T @ y)
sa = a.reshape(n, U, 12).sum(2); sa = (sa - sa.mean(0)) / sa.std(0)
for name, X in (('measured totals of repeats 0-1, linear', sa), ('the same with squares', np.c_[sa, sa**2]), ('control: time course of repeats 0-1', a @ (np.eye(D) - tot))):
    best = max((share(b[sel], rr(X[fit], b[fit], lam)(X[sel]), Mc, 3), lam) for lam in (.01, .1, 1, 10))
    print(f'{m} (1) {name:40s} -> time course of repeats 2-4: {best[0]:+.3f} (ridge {best[1]})', flush=True)
best = max((share(b[sel], rr(sa[fit], b[fit], lam)(sa[sel]), Mt, 3), lam) for lam in (.01, .1, 1, 10))
print(f'{m}     for comparison, measured totals -> totals of repeats 2-4: {best[0]:+.3f}')
img = np.load(T / 'pool.npz')['images'][:2748][ids].astype('f4') / 255
X = gaussian_filter(img, (0, 1.5, 1.5)).reshape(n, -1).astype('f8'); s = (X * X).sum(1); D2 = (s[:, None] + s[None] - 2 * X @ X.T).clip(0); md = np.median(np.sort(D2, 1)[:, 1])
Kn = np.exp(-D2 / (.5 * md)); np.fill_diagonal(Kn, 0); th = -np.partition(-Kn, 20, 1)[:, 20:21]; Kn = Kn * (Kn > th); Yh = Kn @ Y / Kn.sum(1, keepdims=True)
for name, M in (('totals', Mt), ('time course', Mc)):
    yw, pw = Y @ M, Yh @ M; g = (pw * yw).sum() / (pw**2).sum()
    print(f'{m} (2) 20 most similar pictures predict the {name}: {share(Y, g * Yh, M, K):+.3f}')
P = o['pred'].astype('f8'); P = P - P.mean(0)
for name, M in (('totals', Mt), ('time course', Mc)):
    yw, pw = Y @ M, P @ M; g = (pw * yw).sum() / (pw**2).sum(); print(f'{m}     vision models, one common slope, {name}: {share(Y, g * P, M, K):+.3f}')
