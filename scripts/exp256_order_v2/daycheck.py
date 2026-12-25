"""EXP258: how alike are the responses to a character within a session and between sessions? Signal covariance = mean product of two different trials of the same character,
so noise cancels. The ratio between/within says how much of the response survives from one session to another. usage: daycheck.py mouse"""
import sys
import numpy as np
from nce import OUT
from passchain import G
from bnet2 import places
m = sys.argv[1]
TW = ((0, 25), (25, 50), (50, 100), (100, 150), (150, 200), (200, 250))
Y = []
for j in range(1, 6):
    e = np.load(OUT / f'ev_{m}_{j}.npz')
    t, u, lab, kind, U = e['t'], e['u'], e['label'], e['kind'], int(e['units'])
    if j < 5:
        i = np.where(kind == 0)[0]
        i = i[np.argsort(lab[i], kind='stable')].reshape(G, 4)[:, :3]              # repeat 3 is used for judging elsewhere
    else:
        i = np.where(kind == 3)[0]
        i = i[np.argsort(lab[i], kind='stable')]
        at = places(m, 5, '', s5={'mice1': '', 'mice2': '_n2'}[m])                     # [pass, character] -> trial
        ok = (at >= 0).sum(0) >= 3
        i = np.stack([i[np.sort(at[:, c][at[:, c] >= 0])[:3]] if ok[c] else np.full(3, -1) for c in range(G)])
    x = np.zeros((G, 3, len(TW), U), 'f4')
    for k in range(3):
        good = i[:, k] >= 0
        tt, uu = t[i[good, k]], u[i[good, k]]
        r, c = np.where(tt >= 0)
        ms = tt[r, c] / 30.
        for w, (a, b) in enumerate(TW):
            s = (ms >= a) & (ms < b)
            q = np.bincount(r[s] * U + uu[r[s], c[s]], minlength=good.sum() * U).reshape(-1, U)
            x[good, k, w] = np.sqrt(q)
    good = i[:, 0] >= 0
    x[good] = (x[good] - x[good].mean((0, 1))) / x[good].std((0, 1)).clip(.05)
    x[~good] = np.nan
    Y.append(x.reshape(G, 3, -1))
C = np.zeros((5, 5))
for a in range(5):
    for b in range(5):
        v = [np.nanmean(Y[a][:, p] * Y[b][:, q], 0) for p in range(3) for q in range(3) if a != b or p != q]
        C[a, b] = np.mean(v)
print(m, 'signal covariance (share of the variance of a single trial), sessions 1-4 and Task 2\n', np.round(100 * C, 2))
n = C / np.sqrt(np.outer(np.diag(C), np.diag(C)))
print('normalised: 1 = same responses in both sessions\n', np.round(n, 2))
