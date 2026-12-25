"""EXP259: how good are our estimates of a character's typical response, and how good could they get?
Evidence of a repeat-3 trial y for its own character with template t (noise whitened): y.t - |t|^2/2, nats per trial. With the true template this is tr(signal covariance)/2, which pairs of
different repeats give without bias. Templates are built from repeats 0-2 of four recordings and Task 2; the image models never saw repeat 3; image predictions are cross-fitted over characters.
usage: templ.py mouse"""
import sys
import time
import numpy as np
sys.path.insert(0, '../exp256_order_v2')
from nce import OUT
from passchain import G
from bnet2 import places
m = sys.argv[1]
t0 = time.time()
TW = ((0, 25), (25, 50), (50, 100), (100, 150), (150, 200), (200, 250))
tot, n, Yt, W2 = None, np.zeros(G), [], 0.
for j in range(1, 6):
    e = np.load(OUT / f'ev_{m}_{j}.npz')
    t, u, lab, kind, U = e['t'], e['u'], e['label'], e['kind'], int(e['units'])
    if j < 5:
        i = np.where(kind == 0)[0]
        i = i[np.argsort(lab[i], kind='stable')].reshape(G, 4)
    else:
        i = np.where(kind == 3)[0]
        i = i[np.argsort(lab[i], kind='stable')]
        at = places(m, 5, '', s5={'mice1': '', 'mice2': '_n3'}[m])
        i = np.where(at >= 0, i[at.clip(0)], -1).T
    g, k = np.where(i >= 0)
    r_ = i[g, k]
    x = np.zeros((len(g), len(TW), U), 'f4')
    tt, uu = t[r_], u[r_]
    r, c = np.where(tt >= 0)
    ms = tt[r, c] / 30.
    for w, (a, b) in enumerate(TW):
        s = (ms >= a) & (ms < b)
        x[:, w] = np.sqrt(np.bincount(r[s] * U + uu[r[s], c[s]], minlength=len(g) * U).reshape(-1, U))
    x = x.reshape(len(g), -1)
    x = (x - x.mean(0)) / x.std(0).clip(.05)
    if j < 5:
        Yt.append(x[k == 3])                               # judged trials, characters 0..G-1
        x, g = x[k < 3], g[k < 3]
    if tot is None:
        tot = np.zeros((G, x.shape[1]), 'f8')
    np.add.at(tot, g, x)
    n += np.bincount(g, minlength=G)
    W2 = W2 + (x.T.astype('f8') @ x)
D = tot.shape[1]
mean = tot / n[:, None]
between = (tot.T / n) @ tot
N = (W2 - between) / (n.sum() - G)                         # noise: spread around the character's mean
ev, Ev = np.linalg.eigh(.95 * N + .05 * np.diag(np.diag(N)))
K = Ev / np.sqrt(ev)                                       # whitening
M = mean @ K
Y = np.stack([y @ K for y in Yt])                          # [recording, character, D]
print(f'{m}: {int(n.sum())} trials for the averages ({n.mean():.1f} per character), {D} numbers per trial | {time.time()-t0:.0f}s', flush=True)
M = M - M.mean(0)
Y = Y - Y.mean(1, keepdims=True)


def gain(T):
    """best single scale is fitted on half of the characters and used on the other half"""
    a, b = (Y.mean(0) * T).sum(1), (T**2).sum(1)
    h = np.arange(G) % 2
    o = np.empty(G)
    for q in (0, 1):
        c = a[h != q].sum() / b[h != q].sum()
        o[h == q] = c * a[h == q] - c * c * b[h == q] / 2
    return o


ceil = .5 * np.mean([(Y[a] * Y[b]).sum(1).mean() for a in range(4) for b in range(a)])
ceil2 = .5 * (Y.mean(0) * M).sum(1).mean()                 # same from judged trials against averages
show = lambda name, o: print(f'  {name:62s} {o.mean():6.3f} +- {o.std() / G**.5:.3f} nats = {o.mean() / ceil2:5.1%} of the perfect template', flush=True)
print(f'  perfect template: {ceil:.3f} (judged trials among themselves), {ceil2:.3f} (against the averages) nats per trial')


def wiener(R, prior=0.):
    """R: average minus prior; signal covariance of what is left = spread of the averages minus the noise"""
    C = R.T @ R / G - np.eye(D) * np.mean(1 / n)
    l, V = np.linalg.eigh(C)
    l = l.clip(0)
    k = l / (l + (1 / n)[:, None])
    return prior + ((R @ V) * k) @ V.T


show('raw average', gain(M))
show('average, cleaned (Wiener filter)', gain(wiener(M)))
z = np.load(OUT / f't2_ad_{m}.npz')
V, k_ = z['V'].astype('f8'), z['k'].astype('f8')
st = lambda A: (A - A.mean(0)) / A.std() / A.shape[1]**.5
sets = {'image kernel': st(k_), 'image embeddings': st(V), 'both': np.c_[st(V), st(k_)]}
fold = np.random.default_rng(3).permutation(G) % 8
best = None
for name, F in sets.items():
    res = {}
    A, B = F.T @ F, F.T @ M
    s = np.trace(A) / len(A)
    for lam in (1e-2, 3e-2, .1, .3, 1., 3., 10.):
        P = np.zeros_like(M)
        for f in range(8):
            q = fold == f
            P[q] = F[q] @ np.linalg.solve(A - F[q].T @ F[q] + lam * s * np.eye(len(A)), B - F[q].T @ M[q])
        res[lam] = (((M - P)**2).sum(1).mean(), P)          # chosen on the averages, not on the judged trials
    lam = min(res, key=lambda l: res[l][0])
    P = res[lam][1]
    show(f'{name} alone, ridge {lam}', gain(P))
    show(f'{name} + own average (Wiener on the rest)', gain(wiener(M - P, P)))
    if best is None or res[lam][0] < best[0]:
        best = res[lam] + (name,)
np.savez(OUT.parent / f'exp259_overnight/templ_{m}.npz', K=K, M=M, P=best[1], n=n)
print(f'{time.time()-t0:.0f}s')
