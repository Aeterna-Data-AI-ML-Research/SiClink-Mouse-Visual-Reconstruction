"""EXP260: clean.py on the graphics card for any eighth of the characters left out (part 0 = the check characters; -1: nothing left out, for the final models). Both mice alike, 10 folds.      usage: clean2.py part      writes t_{mouse}_p{part}.npz"""
import sys
from pathlib import Path
import numpy as np
import torch
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp252_neuroclip_t3'))
import v10_encoder as E
T, part, dev = Path('/tmp/siclink260'), int(sys.argv[1]), 'cuda'
N = 2748
te = np.array_split(np.random.default_rng(9).permutation(N), 8)[part] if part > 0 else np.random.default_rng(9).permutation(N)[:N // 8]
tr = np.setdiff1d(np.arange(N), te) if part >= 0 else np.arange(N)
X = []
for q in ('mice1', 'mice2'):
    w = sum(np.load(T / f'f_{q}_{s}.npz')['tr'].astype('f4').mean(1) / 4 for s in range(1, 5))
    w = torch.as_tensor(w - w.mean(0), device=dev).double()
    X.append(w / (w**2).sum(1).mean().sqrt())
G = (X[0] @ X[0].T + X[1] @ X[1].T) / 2
fold = np.random.default_rng(6).permutation(len(tr)) % 10
for m in ('mice1', 'mice2'):
    Y = np.load(T / f'f_{m}_6.npz')['tr'].astype('f4')
    K, D = Y.shape[1:]
    W = E.compute_whitener((Y - Y.mean(1, keepdims=True)).reshape(-1, D) * np.sqrt(K / (K - 1)), alpha=.45)
    Z = torch.as_tensor(Y @ W, device=dev).double()
    C = Z[tr] - Z[tr].mean((0, 1))
    S = (C.sum(1).T @ C.sum(1) - torch.einsum('nki,nkj->ij', C, C)) / (len(tr) * K * (K - 1))
    V = torch.linalg.eigh((S + S.T) / 2)[1].flip(1)
    Z = Z @ V
    A = Z.mean(1)
    noise = ((Z - A[:, None])**2).sum((0, 1)) / (N * (K - 1)) / K
    LAM = np.geomspace(.003, 1000, 18)
    o = torch.zeros(len(LAM), len(tr), D, device=dev, dtype=torch.float32)
    for f in range(10):
        a, b = tr[fold != f], tr[fold == f]
        l, Q = torch.linalg.eigh(G[a][:, a])
        mu = A[a].mean(0)
        x, y = G[b][:, a] @ Q, Q.T @ (A[a] - mu)
        for i, z in enumerate(LAM):
            o[i, torch.as_tensor(fold == f, device=dev)] = (mu + (x / (l + z)) @ y).float()
    err = ((o - A[tr][None])**2).mean(1)
    pick = err.argmin(0)
    p = o.gather(0, pick[None, None].expand(1, len(tr), D))[0].double()
    e2 = (err.min(0).values - noise).clamp_min(1e-6)
    g = e2 / (e2 + noise)
    y = A.clone()
    y[tr] = g * A[tr] + (1 - g) * p
    np.savez(T / f't_{m}_p{part}.npz' if part >= 0 else T / f't_{m}_all.npz', y=y.cpu().numpy().astype('f4'), V=V.cpu().numpy(), W=W, held=te)
    print(m, 'part', part, 'weight of the measured average in the first 60 directions', round(float(g[:60].mean()), 3), flush=True)
