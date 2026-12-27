"""EXP262, second part of cleanresp.py: what do the measured responses of the old recordings (16 repeats per character) add to the picture model's prediction of recording 6? Residual = measured average (5 trials) - out-of-fold prediction (oofu), ridge on the old responses, their picture part taken out by regression.
Judged on the 343 check characters (never seen by the networks nor here).  Training recordings only.      usage: cleanresp2.py mouse"""
import sys, time
import numpy as np
import torch
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / 'scripts/exp252_neuroclip_t3')); import v10_encoder as E
T, N, t0, m = Path('/tmp/siclink260'), 2748, time.time(), sys.argv[1]; torch.set_num_threads(4); te = np.random.default_rng(9).permutation(N)[:N // 8]
Y = np.load(T / f'f_{m}_6.npz')['tr'].astype('f4'); K = Y.shape[1]; W = E.compute_whitener((Y - Y.mean(1, keepdims=True)).reshape(-1, Y.shape[2]) * np.sqrt(K / (K - 1)), alpha=.45); Z = torch.as_tensor(Y @ W, dtype=torch.float32)
o = np.load(f'/tmp/siclink262/up_bd/oofu_{m}.npz'); ids = o['ids']; assert not np.isin(ids, te).any(); pr = np.zeros((N, Y.shape[2]), 'f4'); pr[ids] = o['pred']; pr[te] = np.load(T / f'e_{m}_6_pg2.npz')['pred'][:N][te]; use = np.r_[ids, te]
C = Z[ids] - Z[ids].mean((0, 1)); S = (C.sum(1).T @ C.sum(1) - torch.einsum('nki,nkj->ij', C, C)) / (len(ids) * K * (K - 1)); V = torch.linalg.eigh(((S + S.T) / 2).double())[1].flip(1).float()
A, P = Z.mean(1) @ V, torch.as_tensor(pr @ W, dtype=torch.float32) @ V; noise = ((Z[te] @ V - A[te][:, None])**2).sum() / (K - 1) / K; base = ((A[te] - A[ids].mean(0))**2).sum() - noise; share = lambda p: float(1 - (((A[te] - p)**2).sum() - noise) / base)
P = P + (A[ids] - P[ids]).mean(0); print(f'{m}: picture model alone {share(P[te]):.3f} | {time.time() - t0:.0f}s', flush=True)
one = torch.as_tensor(np.load(T / f'old_{m}.npz')['one'].astype('f4')); av = one.mean(1); a, b = torch.as_tensor(ids), torch.as_tensor(te)
def ridge(X, Yt, LAM=np.geomspace(1e-3, 300, 20)):
    X = X - X[a].mean(0); X = X / (X**2).sum(1).mean().sqrt(); G = (X @ X[a].T).double(); f = np.random.default_rng(5).permutation(len(a)) % 5; err = 0; Yd = Yt.double(); Ga = G[a]
    for k in range(5):
        i, j = np.flatnonzero(f != k), np.flatnonzero(f == k); l, Q = torch.linalg.eigh(Ga[i][:, i]); x, y = Ga[j][:, i] @ Q, Q.T @ Yd[a[i]]; err = err + torch.stack([((x / (l + z)) @ y - Yd[a[j]]).pow(2).sum(0) for z in LAM])
    p = torch.as_tensor(LAM)[err.argmin(0)]; l, Q = torch.linalg.eigh(Ga); return (G @ (Q @ ((Q.T @ Yd[a]) / (l[:, None] + p[None])))).float()
res = A - P; pic = ridge(P, av); D = av - av[a].mean(0) - pic                          # what the old recordings show beyond the picture model's view
for n, X in (('old responses', av), ('old responses, picture part removed', D)): d = ridge(X, res); print(f'   + {n:40s} {share((P + d)[te]):.3f} | {time.time() - t0:.0f}s', flush=True)
r = ridge(D, res); q = torch.cat([D / D.pow(2).sum(1).mean().sqrt(), P / P.pow(2).sum(1).mean().sqrt()], 1); print(f'   + both side by side {share((P + ridge(q, res))[te]):.3f}')
