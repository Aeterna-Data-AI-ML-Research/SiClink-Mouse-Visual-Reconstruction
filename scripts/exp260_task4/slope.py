"""EXP260: why does the slope per direction (dec.data) lower the share explained on the check characters? Slopes come from single cores r1-r7, the predictions from the average of u1-u4. Every line: slope and share, for the same directions."""
import numpy as np
import torch
from resp import make, T, dev, E
N = 2748
img = np.load(T / 'pool.npz')['images'][:N]
parts = np.array_split(np.random.default_rng(9).permutation(N), 8)
te, tr = parts[0], np.sort(np.concatenate(parts[1:]))
z = np.load(T / 'stack.npz')
g = lambda x: torch.as_tensor(np.asarray(x, 'f8'), device=dev)
one = {t: {k: v.cpu().numpy() for k, v in make([t], 0)(img[te]).items()} for t in ('u1', 'u2')}
for m in ('mice1', 'mice2'):
    Y = np.load(T / f'f_{m}_6.npz')['tr'].astype('f4')
    K = Y.shape[1]
    W = E.compute_whitener((Y - Y.mean(1, keepdims=True)).reshape(-1, Y.shape[2]) * np.sqrt(K / (K - 1)), alpha=.45)
    Z = g(Y @ W)
    C = Z[tr] - Z[tr].mean((0, 1))
    S = (C.sum(1).T @ C.sum(1) - torch.einsum('nki,nkj->ij', C, C)) / (len(tr) * K * (K - 1))
    V = torch.linalg.eigh((S + S.T) / 2)[1].flip(1)[:, :300]
    A, P = Z.mean(1) @ V, g(z[m] @ W) @ V
    mean = A[tr].mean(0)

    def look(name, i, p, s=None):
        n = (((Z[i] @ V) - A[i][:, None])**2).sum() / (K - 1) / K
        a, b = p - p.mean(0), A[i] - A[i].mean(0)
        c = float((a * b).sum() / (a**2).sum())
        top = float((a * b)[:, :20].sum() / (a**2)[:, :20].sum())
        sh = lambda q: float(1 - (((A[i] - q)**2).sum() - n) / (((A[i] - mean)**2).sum() - n))
        bias = float(((A[i] - p).mean(0)**2).sum() / ((A[i] - mean).mean(0)**2 + n / len(i) / 300).sum())
        print(f'{m} {name}: slope {c:.3f} (first 20 directions {top:.3f}, others {float((a * b)[:, 20:].sum() / (a**2)[:, 20:].sum()):.3f}), spread of the predictions {float((a**2).sum() / len(i)):.2f}, of the repeatable response '
              f'{float((b**2).sum() / len(i) - n / len(i)):.2f}, share as it is {sh(p):.3f}, with this slope {sh(p.mean(0) + c * a):.3f}, difference of the averages {float(((A[i] - p).mean(0)**2).sum()):.3f}' + ('' if s is None else f', with slopes from the other parts {sh(s):.3f}'), flush=True)
        return c
    for k in range(1, 8):
        o = np.concatenate([parts[q] for q in range(1, 8) if q != k])
        a, b = P[o], A[o]
        s = ((a - a.mean(0)) * (b - b.mean(0))).sum(0) / ((a - a.mean(0))**2).sum(0)
        look(f'r{k} alone, its own part', parts[k], P[parts[k]], b.mean(0) + s * (P[parts[k]] - a.mean(0)))
    for t in one:
        look(f'{t} alone, check characters', te, g(one[t][m] @ W) @ V)
    look('u1-u4 averaged, check characters', te, P[te])
