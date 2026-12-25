"""EXP260: ridge.py on the graphics card (same method: one ridge strength per response direction, 6 folds, 343 check characters never used), without the blurred pixels, which were never chosen.
Then half and half with the network's own predictions. Shares are on the scale of ens.py.      usage: rg.py mouse vis_tag net_tag out_tag"""
import sys
import time
from pathlib import Path
import numpy as np
import torch
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp252_neuroclip_t3'))
import v10_encoder as E
T, t0, dev = Path('/tmp/siclink260'), time.time(), 'cuda' if torch.cuda.is_available() else 'cpu'
m, vis, net, out = sys.argv[1:5]
g = lambda x: torch.as_tensor(np.asarray(x, 'f8'), device=dev)
Y = np.load(T / f'f_{m}_6.npz')['tr'].astype('f4')
N, K, D = Y.shape
e = np.load(T / f'e_{m}_6_{net}.npz')
W, own = e['W'], e['pred'].astype('f4') @ e['W']
te = np.random.default_rng(9).permutation(N)[:N // 8]
assert (e['held'] == te).all()
tr = np.setdiff1d(np.arange(N), te)
Z = g(Y @ W)
A = Z.mean(1)
C = Z[tr] - Z[tr].mean((0, 1))
S = (C.sum(1).T @ C.sum(1) - torch.einsum('nki,nkj->ij', C, C)) / (len(tr) * K * (K - 1))
V = torch.linalg.eigh((S + S.T) / 2)[1].flip(1)
noise = ((Z[te] - A[te][:, None])**2).sum() / (K - 1) / K
A = A @ V
share = lambda p: float(1 - (((A[te] - p)**2).sum() - noise) / (((A[te] - A[tr].mean(0))**2).sum() - noise))
v = np.load(T / f'vis_{vis}.npz')
F = []
for k in 'abc':
    f = torch.as_tensor(v[k], device=dev)
    f = f - f[:N].mean(0)
    if k == 'a':
        f = f / f[:N].std(0).clamp_min(1e-3)
    F.append(f / (f[:N]**2).sum(1).mean().sqrt() / 3**.5)
F = torch.cat(F, 1)
G = F[:N].double() @ F[:N].double().T
LAM = torch.as_tensor(np.geomspace(.05, 1000, 20), device=dev)
fold, trt = np.random.default_rng(5).permutation(len(tr)) % 6, torch.as_tensor(tr, device=dev)
err = 0
for f in range(6):
    a, b = trt[torch.as_tensor(fold != f, device=dev)], trt[torch.as_tensor(fold == f, device=dev)]
    l, Q = torch.linalg.eigh(G[a][:, a])
    mu = A[a].mean(0)
    q, r = G[b][:, a] @ Q, Q.T @ (A[a] - mu)
    err = err + torch.stack([((mu + (q / (l + x)) @ r - A[b])**2).sum(0) for x in LAM])
pick = LAM[err.argmin(0)]
l, Q = torch.linalg.eigh(G[trt][:, trt])
mu = A[trt].mean(0)
pred = mu + (F @ (F[trt].double().T @ (Q @ ((Q.T @ (A[trt] - mu)) / (l[:, None] + pick[None])))).float()).double()
own = g(own) @ V
mix = .5 * own + .5 * pred
print(f'{m} {out}: network {share(own[te]):.3f}, regression {share(pred[te]):.3f}, half and half {share(mix[te]):.3f} | {time.time() - t0:.0f}s', flush=True)
np.savez(T / f'e_{m}_6{out}.npz', pred=(mix @ V.T @ torch.linalg.inv(g(W))).cpu().numpy().astype('f2'), held=te, W=W)
