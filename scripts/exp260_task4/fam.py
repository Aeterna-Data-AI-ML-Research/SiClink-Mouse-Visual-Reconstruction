"""EXP260: do vision models of another kind (arch.py) add something to u1-u4? Share of the repeatable response explained on the 343 check characters (as predict.py), alone, in equal mixtures, and how alike their errors are.
usage: fam.py tag,tag,... [mixtures as a+b+c ...]      the single predictions are kept in fam_{tag}.npz"""
import sys, time
import numpy as np
import torch
from resp import make, T, dev, E
t0, N = time.time(), 2748
tags = sys.argv[1].split(',')
img = np.load(T / 'poolo.npz')['images'][:N]
te = np.random.default_rng(9).permutation(N)[:N // 8]
tr = np.setdiff1d(np.arange(N), te)
P = {}
for t in tags:
    f = T / f'fam_{t}.npz'
    if not f.exists():
        p = make([t], 0)
        o = [p(img[te][i:i + 256]) for i in range(0, len(te), 256)]
        np.savez(f, **{m: torch.cat([x[m] for x in o]).cpu().numpy() for m in ('mice1', 'mice2')})
        del p
        torch.cuda.empty_cache()
    P[t] = dict(np.load(f))
g = lambda x: torch.as_tensor(np.asarray(x, 'f8'), device=dev)
res = {}
for m in ('mice1', 'mice2'):
    Y = np.load(T / f'f_{m}_6.npz')['tr'].astype('f4')
    K = Y.shape[1]
    W = g(E.compute_whitener((Y - Y.mean(1, keepdims=True)).reshape(-1, Y.shape[2]) * np.sqrt(K / (K - 1)), alpha=.45))
    Z = g(Y[te]) @ W
    A, c = Z.mean(1), (g(Y[tr].mean(1)) @ W).mean(0)
    n = ((Z - A[:, None])**2).sum() / (K - 1) / K
    q = {t: g(P[t][m]) @ W for t in tags}
    share = lambda p: float(1 - (((A - p)**2).sum() - n) / (((A - c)**2).sum() - n))
    res[m] = {t: share(q[t]) for t in tags}
    mean = lambda ts: sum(q[t] for t in ts) / len(ts)
    base = [t for t in tags if t[0] == 'u']
    mixes = [base] + [base + [t] for t in tags if t not in base] + [base[:2] + [t] for t in tags if t not in base] + [x.split('+') for x in sys.argv[2:]] + [tags]
    print(f'{m} alone: ' + ', '.join(f'{t} {v:.3f}' for t, v in res[m].items()))
    print(f'{m} mixed: ' + ', '.join(f'{"+".join(x)} {share(mean(x)):.4f}' for x in mixes))
    # errors: distance between two predictions compared with the model error itself
    b = mean(base)
    e = float(((A - b)**2).sum() - n)
    print(f'{m} squared distance to the average of {"+".join(base)}, as a share of its error: ' + ', '.join(f'{t} {float(((q[t] - b)**2).sum()) / e:.3f}' for t in tags) + f' | {time.time() - t0:.0f}s', flush=True)
