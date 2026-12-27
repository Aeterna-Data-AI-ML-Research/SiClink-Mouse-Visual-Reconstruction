"""EXP262: do the 16 repeats per character of recordings 1 to 4 tell what recording 6 (5 repeats, own units) would show without noise? Ridge from the measured average responses of the old recordings to those of recording 6, judged on the 343 check characters
(share of the explainable variation, as fastpred.py: pictures alone reach .49 to .55). If yes, the training targets of the response model can be cleaned: less noise = more data.   Training recordings only.      usage: cleanresp.py mouse"""
import sys, time
import numpy as np
import torch
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / 'scripts/exp252_neuroclip_t3')); import v10_encoder as E
T, N, t0, m = Path('/tmp/siclink260'), 2748, time.time(), sys.argv[1]; torch.set_num_threads(4); te = np.random.default_rng(9).permutation(N)[:N // 8]; tr = np.setdiff1d(np.arange(N), te)
def white(Y, tr_=None):
    K = Y.shape[1]; W = E.compute_whitener((Y - Y.mean(1, keepdims=True)).reshape(-1, Y.shape[2]) * np.sqrt(K / (K - 1)), alpha=.45); return torch.as_tensor(Y @ W, dtype=torch.float32)
Z = white(np.load(T / f'f_{m}_6.npz')['tr']); K = Z.shape[1]; A, C = Z.mean(1), Z[tr] - Z[tr].mean((0, 1)); S = (C.sum(1).T @ C.sum(1) - torch.einsum('nki,nkj->ij', C, C)) / (len(tr) * K * (K - 1)); V = torch.linalg.eigh(((S + S.T) / 2).double())[1].flip(1).float()
A = A @ V; noise = ((Z[te] @ V - A[te][:, None])**2).sum() / (K - 1) / K; base = ((A[te] - A[tr].mean(0))**2).sum() - noise; share = lambda p: float(1 - (((A[te] - p)**2).sum() - noise) / base)
print(f'{m}: recording 6 ready | noise part of the average of 5 trials {float(noise / (base + noise)):.2f} of its variation | {time.time() - t0:.0f}s', flush=True)
X = torch.cat([white(np.load(T / f'f_{m}_{r}.npz')['tr']).mean(1) for r in (1, 2, 3, 4)], 1); one = X.reshape(N, 4, -1); av = one.mean(1)
np.savez(T / f'old_{m}.npz', one=one.numpy().astype('f2')); print(f'   old recordings ready {tuple(one.shape)} | {time.time() - t0:.0f}s', flush=True)
def ridge(X, name):
    X = X - X[tr].mean(0); X = X / (X**2).sum(1).mean().sqrt(); G = (X @ X.T).double(); a = torch.as_tensor(tr); f = np.random.default_rng(5).permutation(len(tr)) % 5; LAM = np.geomspace(1e-3, 30, 16); err = 0; Ad = A.double()
    for k in range(5):
        i, j = a[f != k], a[f == k]; l, Q = torch.linalg.eigh(G[i][:, i]); c = Ad[i].mean(0); x, y = G[j][:, i] @ Q, Q.T @ (Ad[i] - c); err = err + torch.stack([((c + (x / (l + z)) @ y - Ad[j])**2).sum(0) for z in LAM])
    p = torch.as_tensor(LAM)[err.argmin(0)]; l, Q = torch.linalg.eigh(G[a][:, a]); c = Ad[a].mean(0); P = (c + G[:, a] @ (Q @ ((Q.T @ (Ad[a] - c)) / (l[:, None] + p[None])))).float(); print(f'   {name:44s} share explained on the check characters {share(P[te]):.3f} | {time.time() - t0:.0f}s', flush=True); return P
P = ridge(av, 'average of 16 repeats, same units'); P4 = ridge(X, 'four recordings side by side'); r1 = ridge(one[:, 0], 'recording 1 alone (4 repeats)')
o = 'mice2' if m == 'mice1' else 'mice1'
if (T / f'old_{o}.npz').exists(): z = torch.as_tensor(np.load(T / f'old_{o}.npz')['one'].astype('f4')).mean(1); ridge(z, 'the OTHER mouse, average of 16'); n = lambda x: (x - x.mean(0)) / ((x - x.mean(0))**2).sum(1).mean().sqrt(); ridge(torch.cat([n(av), n(z)], 1), 'both mice')
