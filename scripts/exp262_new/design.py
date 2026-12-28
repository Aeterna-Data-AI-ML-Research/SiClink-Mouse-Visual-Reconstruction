"""EXP262: do the 300 new shapes of a mouse form a DESIGN (shapes that share parts, every part used many times)? A DIAGNOSIS on this computer: nothing goes back into a model, weight or drawing.
If the hosts built the shapes from a small set of parts, shapes sharing a part would answer alike, and the 300 mean responses would fall into groups. Compared with sets of 300 training characters
(5 repeats each; the new shapes are cut to 5 of their 20 repeats so that the noise is the same).
usage: design.py mouse"""
import sys
import numpy as np
from pathlib import Path
T = Path('/tmp/siclink260')
m = sys.argv[1]
f, e = np.load(T / f'f_{m}_6.npz'), np.load(T / f'e_{m}_6_famb.npz')
W = e['W'].astype('f4')
tr, te = f['tr'].astype('f4') @ W, f['te'].astype('f4') @ W            # [2748, 5, d], [300, 20, d], noise about 1 per direction
c = tr.mean((0, 1))
rng = np.random.default_rng(0)
print(f'{m}: training {tr.shape}, new shapes {te.shape}')


def look(a, b):
    """a, b: two independent halves of the repeats [n, d], centred. Returns what tells groups: the largest shares of the signal covariance among shapes, and the tail of the likeness between pairs"""
    n = len(a)
    G = (a @ b.T + b @ a.T) / 2                                         # noise of different halves is independent: the diagonal too is free of noise bias
    sig = np.trace(G) / n                                               # mean signal power per shape
    R = G / sig
    off = R[~np.eye(n, dtype=bool)]
    ev = np.linalg.eigvalsh(G)[::-1]
    return sig, ev[:3].sum() / np.trace(G), ev[:10].sum() / np.trace(G), ev[:30].sum() / np.trace(G), np.quantile(off, .99), np.quantile(off, .999), np.mean(off > .5), np.sort(R - 9 * np.eye(n), 1)[:, -1].mean()


def halves(x, k):
    """x [n, K, d] -> two halves of k repeats drawn at random"""
    i = np.argsort(rng.random(x.shape[:2]), 1)[:, :k]
    y = np.take_along_axis(x, i[:, :, None], 1) - c
    h = k // 2
    return y[:, :h].mean(1), y[:, h:].mean(1)


names = 'signal power | share of the 3 / 10 / 30 largest directions among shapes | likeness of pairs: 99% point, 99.9% point, share above .5 | mean likeness to the most alike other shape'
print(names)
fmt = lambda v: f'{v[0]:.3f} | {v[1]:.3f} / {v[2]:.3f} / {v[3]:.3f} | {v[4]:.3f}, {v[5]:.3f}, {v[6]:.5f} | {v[7]:.3f}'
real = np.array([look(*halves(te, 4)) for _ in range(20)])
ctrl = np.array([look(*halves(tr[rng.choice(2748, 300, replace=False)][:, :4], 4)) for _ in range(40)])
print('new shapes, 4 of 20 repeats :', fmt(real.mean(0)), '   spread over draws', np.round(real.std(0), 3).tolist())
print('300 training characters, 4  :', fmt(ctrl.mean(0)), '   spread over sets ', np.round(ctrl.std(0), 3).tolist())
print('difference in spreads of the training sets:', np.round((real.mean(0) - ctrl.mean(0)) / ctrl.std(0), 1).tolist())
full = look(te[:, :10].mean(1) - c, te[:, 10:].mean(1) - c)
print('new shapes, all 20 repeats  :', fmt(full))
# groups: how many shapes have a partner far more alike than training characters ever are (20 repeats, split in halves)
a, b = te[:, :10].mean(1) - c, te[:, 10:].mean(1) - c
G = (a @ b.T + b @ a.T) / 2
d = np.sqrt(np.clip(np.diag(G), 1e-9, None))
R = G / d[:, None] / d[None]
np.fill_diagonal(R, -9)
best = R.max(1)
ta, tb = tr[:, :2].mean(1) - c, tr[:, 2:4].mean(1) - c
k = rng.choice(2748, 300, replace=False)
Gt = (ta[k] @ tb[k].T + tb[k] @ ta[k].T) / 2
dt = np.sqrt(np.clip(np.diag(Gt), 1e-9, None))
Rt = Gt / dt[:, None] / dt[None]
np.fill_diagonal(Rt, -9)
print('correlation with the most alike other shape, quantiles 10/50/90/99%: new shapes (20 repeats)', np.round(np.quantile(best, [.1, .5, .9, .99]), 3).tolist(), '| training characters (4 repeats, noisier)', np.round(np.quantile(Rt.max(1), [.1, .5, .9, .99]), 3).tolist())
