"""EXP261: would the vision models of EXP260 predict the usual responses of recordings 1-4 better than the picture features the Task 3 networks use now (arnet6.py, predicted())?
Averages of 16 training repeats in 12 steps, unit-wise standardised; each character predicted by models that never saw it. Share of the repeatable part explained.      usage: corecheck.py mouse"""
import sys
from pathlib import Path
import numpy as np
import torch
m, R, T = sys.argv[1], Path(__file__).resolve().parents[2], Path('/tmp/siclink260')
dev = 'cuda'
tr = np.load(T / f'f_{m}_7.npz')['tr']
N, K = tr.shape[:2]
sd = (tr - tr.mean(1, keepdims=True)).std((0, 1)) + 1e-6
z = np.load(T / f'oofz_{m}.npz')
ids = z['ids']
Y = (tr.mean(1) / sd)[ids]
noise = ((tr[ids] / sd - Y[:, None])**2).sum() / (K - 1) / K
mu = Y.mean(0)
Y -= mu
share = lambda P: 1 - (((Y - P)**2).sum() - noise) / ((Y**2).sum() - noise)
st = lambda A: (A - A.mean(0)) / A.std() / A.shape[1]**.5
t = np.load(R / f'runs/exp256_order_v2/t2_ad_{m}.npz')
e = t['V'].shape[1] // int(t['nz'])
c = np.load(R / 'runs/exp259_overnight/crosspred.npz')
F0 = np.c_[st(t['V'][:, e:3 * e].astype('f8')), st(t['k'].astype('f8')), st(c[f'{m}_0'].astype('f8')), st(c[f'{m}_1'].astype('f8'))][ids]
P1 = z['pred'] / sd - mu
fold = np.random.default_rng(3).permutation(len(ids)) % 8


def ridge(F):
    F = torch.as_tensor(F - F.mean(0), device=dev)
    y, G, best = torch.as_tensor(Y.astype('f8'), device=dev), F @ F.T, None
    t_ = float(G.diagonal().mean())
    out = {q: torch.zeros_like(y) for q in (.3, 1., 3., 10., 30.)}
    for f in range(8):
        a, b = (torch.as_tensor(np.flatnonzero(q), device=dev) for q in (fold != f, fold == f))
        l, Q = torch.linalg.eigh(G[a][:, a])
        p = Q.T @ y[a]
        for q in out:
            out[q][b] = G[b][:, a] @ Q @ (p / (l + q * t_)[:, None])
    r = {q: float(share(p.cpu().numpy())) for q, p in out.items()}
    q = max(r, key=r.get)
    return r[q], q, out[q].cpu().numpy()


a, qa, Pa = ridge(F0)
b, qb, Pb = ridge(np.c_[F0, st(P1)])
print(m, 'explained: features used now', round(a, 4), qa, '| vision models r1-r7 themselves', round(float(share(P1)), 4), '| halves of both', round(float(share((Pa + P1) / 2)), 4), '| features and vision models', round(b, 4), qb)
