"""EXP265: second stage for the response model. The vision models explain a unit's total response well (.83 / .86 of the information) but its time course poorly (.26 to .31 where most of it sits).
If the time course follows from how strongly the unit is driven (stronger drive, earlier and sharper response), a small model from the PREDICTED responses to the measured ones can add it.
Honest predictions oofg; fitted on one half of the characters, judged on the other (both ways). Measure: share of the repeatable response explained in the noise-whitened space (trace, no choice of directions),
all features / unit totals / time course. Training recordings only.         usage: stage2.py mouse"""
import sys, time
from pathlib import Path
import numpy as np
T, t0 = Path('/tmp/siclink260'), time.time(); m = sys.argv[1]
f, o = np.load(T / f'f_{m}_6.npz'), np.load(T / f'oofg_{m}.npz')
ids = o['ids']; x = f['tr'].astype('f8')[ids]; n, K, D = x.shape; U = D // 12
x = x - x.mean((0, 1)); P = o['pred'].astype('f8'); P = P - P.mean(0); Y = x.mean(1)
r = (x - Y[:, None]).reshape(-1, D); S = r.T @ r / (n * (K - 1)); del r
l, E = np.linalg.eigh(S); l = l.clip(1e-9); l2 = .55 * l + .45 * l.mean(); Wh = E / np.sqrt(l2); nz = (l / l2) / K
tot = np.kron(np.eye(U), np.ones((12, 12)) / 12); spaces = {'all': np.eye(D), 'totals': tot, 'time course': np.eye(D) - tot}
def share(pred, sel):                                                        # explained share per space, whitening of the whole feature space
    out = []
    for A in spaces.values():
        M = A @ Wh; nn = np.einsum('dk,k,dk->', M, nz, M) if False else ((M**2) * nz).sum() if False else None
        yw, pw = Y[sel] @ M, pred @ M
        noise = (((Wh.T @ A.T @ (S / K) @ A @ Wh)).trace())
        rep = (yw**2).sum(1).mean() - noise; err = ((yw - pw)**2).sum(1).mean() - noise
        out.append((1 - err / rep, rep))
    return out
def ridge(X, y, lam):
    X1 = np.c_[X, np.ones(len(X))]; G = X1.T @ X1; R_ = lam * np.trace(G) / len(G) * np.eye(len(G)); R_[-1, -1] = 0
    return np.linalg.solve(G + R_, X1.T @ y)
def ap(X, w): return np.c_[X, np.ones(len(X))] @ w
rng = np.random.default_rng(1); pm = rng.permutation(n); halves = (pm[:n // 2], pm[n // 2:])
pt = P.reshape(n, U, 12); s = pt.sum(2)                                      # predicted totals
z = (s - s.mean(0)) / s.std(0)
ev, V = np.linalg.eigh(np.cov(z.T)); pc = z @ V[:, ::-1][:, :20]            # population drive: 20 main directions of the predicted totals
def feats(kind, u):
    a = [pt[:, u]]
    if kind >= 1: a += [z[:, u:u + 1]**2, z[:, u:u + 1]**3, pt[:, u] * z[:, u:u + 1], pt[:, u] * z[:, u:u + 1]**2]
    if kind >= 2: a += [pc, pc**2]
    return np.concatenate(a, 1)
names = ['one slope per feature (as now)', 'own 12 predicted parts, linear', '+ own drive squared and cubed, with the parts', '+ population drive (20 directions and squares)']
res = {k: [] for k in names}
for fit, sel in (halves, halves[::-1]):
    g = (P[fit] * Y[fit]).sum(0) / (P[fit]**2).sum(0).clip(1e-12); res[names[0]].append(share(P[sel] * g, sel))
    for kind in (0, 1, 2):
        best = None
        for lam in (1e-3, 1e-2, 1e-1):
            pr = np.zeros((len(sel), D)); inner = fit[:len(fit) // 5]; rest = fit[len(fit) // 5:]; pin = np.zeros((len(inner), D))
            for u in range(U):
                X = feats(kind, u); sl = slice(u * 12, u * 12 + 12)
                pin[:, sl] = ap(X[inner], ridge(X[rest], Y[rest, sl], lam))
            e_ = ((Y[inner] - pin) @ Wh)**2
            sc = e_.sum()
            if best is None or sc < best[0]: best = (sc, lam)
        lam = best[1]; pr = np.zeros((len(sel), D))
        for u in range(U):
            X = feats(kind, u); sl = slice(u * 12, u * 12 + 12); pr[:, sl] = ap(X[sel], ridge(X[fit], Y[fit, sl], lam))
        res[names[kind + 1]].append(share(pr, sel))
    print(f'half done | {time.time() - t0:.0f}s', flush=True)
print(f'{m}: share of the repeatable response explained on the other half (mean of both ways): all features / unit totals / time course; information per trial {[round(v[1], 1) for v in res[names[0]][0]]}')
for k, v in res.items():
    a = np.mean([[q[0] for q in w] for w in v], 0); d = np.array([[q[0] for q in w] for w in v])
    print(f'  {k:48s} {a[0]:.3f} / {a[1]:.3f} / {a[2]:.3f}    (the two halves, all features: {d[0, 0]:.3f}, {d[1, 0]:.3f})')
