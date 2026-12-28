"""EXP262, research only: where does the part of the noise come from that repeats at the same place in other recordings (sameplace.py)? Labelled training trials only.      usage: whysame.py mouse"""
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
O, T, m, G, P = Path('/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2'), Path('/tmp/siclink260'), sys.argv[1], 2748, 5
X = {j: np.load(T / f'f_{m}_{j}.npz')['tr'].astype('f4') for j in range(1, 5)}
Z, J = np.load(O / f'passes_t3_{m}.npz'), np.load(O / 'joint_g3r.npz')
nx = np.where(J['p'] > .5, J['j'], -1)
R = sum(np.einsum('gka,gkb->ab', q, q) / (G * 3) / 4 for q in (X[j] - X[j].mean(1, keepdims=True) for j in X))
S = np.cov(np.mean([X[j].mean(1) for j in X], 0).T) - R / 16
ev, V = eigh(S, R + 1e-3 * np.trace(R) / len(R) * np.eye(len(R)))
V, w = V[:, ::-1][:, :60], ev[::-1][:60].clip(0)
w = w / w.sum()
E = np.full((5, P, G, 60), np.nan, 'f4')                                             # [recording, pass, character]: rest of the trial at that place
for j in X:
    f = Z[f'post{j}']
    a, sure = f.argmax(2), f.max(2) > .8
    y = X[j] @ V
    e = (y - (y.sum(1, keepdims=True) - y) / 3) * .75**.5
    g, k = np.nonzero(sure)
    E[j, a[g, k], g] = e[g, k]
E -= np.nanmean(E, (1, 2), keepdims=True)
has = ~np.isnan(E[..., 0])
E0 = np.nan_to_num(E)


def step(k):
    """[pass, character] -> the character k places later, -1 unknown"""
    c = np.tile(np.arange(G), (P, 1))
    for _ in range(k):
        c = np.where(c >= 0, np.take_along_axis(nx, np.maximum(c, 0), 1), -1)
    return c


def share(pairs):
    t, n = 0., 0
    for a, b, ok in pairs:
        t, n = t + (a[ok] * b[ok]).sum(0), n + ok.sum()
    v = w * t / n
    return f'{v.sum():6.2%} (+- {(w**2).sum()**.5 / n**.5:.2%})'


two = [(a, b) for a in X for b in X if a < b]
print(m, 'same place, other recording        ', share((E0[a], E0[b], has[a] & has[b]) for a, b in two))
for k in (1, 2, 3, 5, 10, 20, 40):
    c = step(k)
    q = np.maximum(c, 0)
    far = lambda j: (np.take_along_axis(E0[j], q[..., None], 1), np.take_along_axis(has[j], q, 1) & (c >= 0))
    print(m, f'{k:2d} places apart: other recording     ', share((E0[a], far(b)[0], has[a] & far(b)[1]) for a in X for b in X if a != b), '| same recording', share((E0[a], far(a)[0], has[a] & far(a)[1]) for a in X))
pairs, same = [], []
for p in range(P):
    for r in range(P):
        if p != r:
            ok = (nx[p] >= 0) & (nx[r] >= 0)
            i, l = np.maximum(nx[p], 0), np.maximum(nx[r], 0)
            pairs += [(E0[a][p][i], E0[b][r][l], ok & has[a][p][i] & has[b][r][l]) for a in X for b in X if a != b]
print(m, 'after the same character, other pass ', share(pairs))
for p in range(P):                                                                   # the character is the same, other pass
    for r in range(P):
        if p < r:
            same += [(E0[a][p], E0[b][r], has[a][p] & has[b][r]) for a in X for b in X if a != b]
print(m, 'same character, other pass           ', share(same))
