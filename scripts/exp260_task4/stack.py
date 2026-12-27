"""EXP260 (outside check 1): second level fitted on honest first-level predictions. Every training character is predicted by a core that never saw it (r1-r7): the session 6 responses and the responses of the neurons of recordings 1-4.
A ridge regression from these to the measured session 6 responses is then used on the averaged predictions of u1-u4 for the 343 check characters. Does it beat the predictions as they are (with one slope per direction)?
usage: stack.py"""
import sys, time
from pathlib import Path
import numpy as np
import torch
from resp import make, T, dev, E
t0, N = time.time(), 2748
img = np.load(T / 'pool.npz')['images'][:N]
parts = np.array_split(np.random.default_rng(9).permutation(N), 8)
f = T / 'stack.npz'
if not f.exists():
    out = {k: [None] * N for k in ('mice1', 'mice2', 'aux')}
    for k in range(8):
        p = make(['u1', 'u2', 'u3', 'u4'] if k == 0 else [f'r{k}'], k)(img[parts[k]], aux=True)
        for a in out:
            for i, v in zip(parts[k], p[a].cpu().numpy()):
                out[a][i] = v
        del p
        print(f'part {k} | {time.time() - t0:.0f}s', flush=True)
    np.savez(f, **{a: np.stack(v).astype('f4') for a, v in out.items()})
z = np.load(f)
te, tr = parts[0], np.sort(np.concatenate(parts[1:]))
g = lambda x: torch.as_tensor(np.asarray(x, 'f8'), device=dev)
LAM = torch.as_tensor(np.geomspace(1e-3, 1e4, 24), device=dev)
fold = torch.as_tensor(np.random.default_rng(5).permutation(len(tr)) % 6, device=dev)


def ridge(X, A):
    """X, A: all characters; strength per direction from 6 folds of the training characters -> predictions for the check characters"""
    G = X @ X[tr].T
    G = G / G[tr].diagonal().mean()
    K, Kt, At = G[tr], G[te], A[tr]
    err = 0
    for q in range(6):
        a, b = torch.where(fold != q)[0], torch.where(fold == q)[0]
        l, Q = torch.linalg.eigh(K[a][:, a])
        c = At[a].mean(0)
        u, v = K[b][:, a] @ Q, Q.T @ (At[a] - c)
        err = err + torch.stack([((c + (u / (l + x)) @ v - At[b])**2).sum(0) for x in LAM])
    i = err.argmin(0)
    l, Q = torch.linalg.eigh(K)
    c = At.mean(0)
    return c + (Kt @ Q @ ((Q.T @ (At - c)) / (l[:, None] + LAM[i][None])))


std = lambda x: (x - x[tr].mean(0)) / x[tr].std(0).clamp_min(1e-6) / x.shape[1]**.5
for m in ('mice1', 'mice2'):
    Y = np.load(T / f'f_{m}_6.npz')['tr'].astype('f4')
    K = Y.shape[1]
    W = E.compute_whitener((Y - Y.mean(1, keepdims=True)).reshape(-1, Y.shape[2]) * np.sqrt(K / (K - 1)), alpha=.45)
    Z = g(Y @ W)
    C = Z[tr] - Z[tr].mean((0, 1))
    S = (C.sum(1).T @ C.sum(1) - torch.einsum('nki,nkj->ij', C, C)) / (len(tr) * K * (K - 1))
    V = torch.linalg.eigh((S + S.T) / 2)[1].flip(1)[:, :300]
    A, P = Z.mean(1) @ V, g(z[m] @ W) @ V
    n = (((Z[te] @ V) - A[te][:, None])**2).sum((0, 1)) / (K - 1) / K
    def share(p, M):
        return float(1 - (((A[te] - p)**2).sum(0)[:M].sum() - n[:M].sum()) / (((A[te] - A[tr].mean(0))**2).sum(0)[:M].sum() - n[:M].sum()))
    a, b = P[tr], A[tr]
    s = ((a - a.mean(0)) * (b - b.mean(0))).sum(0) / ((a - a.mean(0))**2).sum(0)
    slope = b.mean(0) + s * (P[te] - a.mean(0))
    own = P - P[tr].mean(0)
    own = own / (own[tr]**2).sum(1).mean().sqrt()
    r = {'as they are': P[te], 'one slope per direction (used now)': slope}
    res = A - (A[tr].mean(0) + s * (P - a.mean(0)))
    aux = std(g(z['aux']))
    for name, X in (('session 6 predictions', own), ('neurons of recordings 1-4', aux), ('both', torch.cat([own, aux], 1))):
        r[f'ridge on {name}'] = ridge(X, A)
        r[f'slope + ridge of the rest on {name}'] = slope + ridge(X, res)
        r[f'half slope, half ridge on {name}'] = .5 * slope + .5 * r[f'ridge on {name}']
    print(f'{m} share explained on the check characters, first 200 / 300 directions: ' + '; '.join(f'{k} {share(p, 200):.3f} / {share(p, 300):.3f}' for k, p in r.items()) + f' | {time.time() - t0:.0f}s', flush=True)
