"""EXP265: two checks on restransfer.py. (1) Sanity: the same leave-one-out kernel regression must predict the RESPONSE itself from similar pictures.
(2) Is the missed part shared by all five repeats alike? Cross-covariance of the residual between repeat i and repeat j (summed over directions), next to the same for the predicted part.
If the missed part were driven by the picture, all pairs would be alike; if it is a slow state shared by repeats shown close in time, it depends on the pair.     usage: rescheck.py mouse"""
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
T = Path('/tmp/siclink260'); m = sys.argv[1]; M = 300
f, e, o = np.load(T / f'f_{m}_6.npz'), np.load(T / f'e_{m}_6_AB.npz'), np.load(T / f'oofg_{m}.npz')
W, tr, ids = e['W'], f['tr'].astype('f4'), o['ids']; K = tr.shape[1]
P0 = e['pred'][:2748].astype('f4') @ W; c = P0.mean(0)
ev, V = np.linalg.eigh(np.cov((P0 - c).T)); V = np.ascontiguousarray(V[:, ::-1][:, :M])
one = ((tr[ids] @ W - c) @ V)                                                # characters x repeats x directions
Y = one.mean(1); P = (o['pred'].astype('f4') @ W - c) @ V
am, bm = P.mean(0), Y.mean(0); g = np.clip(((P - am) * (Y - bm)).mean(0) / ((P - am)**2).mean(0), 0, 1.5)
fit = g * (P - am) + bm
n = len(ids)
img = np.load(T / 'pool.npz')['images'][:2748][ids].astype('f4') / 255
X = gaussian_filter(img, (0, 1.5, 1.5)).reshape(n, -1); s = (X * X).sum(1); D2 = (s[:, None] + s[None] - 2 * X @ X.T).clip(0); md = np.median(np.sort(D2, 1)[:, 1])
Kn = np.exp(-D2 / (.5 * md)); np.fill_diagonal(Kn, 0); th = -np.partition(-Kn, 20, 1)[:, 20:21]; Kn = Kn * (Kn > th)
noise = ((one - Y[:, None])**2).sum((0, 1)) / (n * (K - 1)) / K
Yh = Kn @ (Y - bm) / Kn.sum(1, keepdims=True)
b = (Yh * (Y - bm)).mean(0) / (Yh**2).mean(0)
print(f'{m} sanity: neighbours predict the response itself: share of the repeatable variance {1 - ((((Y - bm) - b * Yh)**2).mean(0) - noise).sum() / (((Y - bm)**2).mean(0) - noise).sum():.3f}')
res = one - fit[:, None]                                                     # residual of every single repeat
res = res - res.mean(0)                                                      # each repeat's own mean out (drift between passes)
cc = np.array([[(res[:, i] * res[:, j]).sum(1).mean() for j in range(K)] for i in range(K)])
sg = one - one.mean(0); pc = np.array([[(sg[:, i] * (fit - fit.mean(0))).sum(1).mean() for i in range(K)]])
print('residual, covariance between repeats (diagonal = with itself, includes trial noise):'); print(cc.round(1))
off = cc[~np.eye(K, dtype=bool)]
print(f'off-diagonal mean {off.mean():.2f}, smallest {off.min():.2f}, largest {off.max():.2f}; predicted part with each repeat {pc.round(1)}')
# the same per block of directions: where does the shared residual sit?
for a, z in ((0, 10), (10, 30), (30, 100), (100, 300)):
    r = res[:, :, a:z]; x = np.mean([(r[:, i] * r[:, j]).sum(1).mean() for i in range(K) for j in range(K) if i != j]); p = ((fit - fit.mean(0))[:, a:z]**2).sum(1).mean()
    print(f'  directions {a}-{z}: shared residual {x:.2f}, predicted variance {p:.2f}, trial noise of one repeat {(noise[a:z] * K).sum():.2f}')
