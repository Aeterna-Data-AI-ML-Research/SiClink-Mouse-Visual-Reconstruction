"""EXP256: were training, Task 1 and Task 3 trials mixed at random, or shown in blocks?

Only spikes from the first 40 ms are used: they are still driven by the previous character, so with random mixing nothing can tell the groups apart
(AUC 0.5). A later window is shown for comparison. Five-fold ridge classifier; the control uses shuffled group names.
usage: blocks.py mouse"""
import sys
import numpy as np
import torch
from nce import Rec, dev
from slow import counts


def auc(s, y):
    r = torch.empty_like(s)
    r[s.argsort()] = torch.arange(1, len(s) + 1, device=s.device, dtype=s.dtype)
    a, b = float(y.sum()), float((~y).sum())
    return (float(r[y].sum()) - a * (a + 1) / 2) / (a * b)


def cv(X, y, lam=300., seed=0):
    X = (X - X.mean(0)) / X.std(0).clamp_min(1e-3)
    f = torch.as_tensor(np.random.default_rng(seed).integers(0, 5, len(X)), device=dev)
    t = y.float() - y.float().mean()
    s = torch.zeros(len(X), device=dev)
    I = lam * torch.eye(X.shape[1], device=dev)
    for k in range(5):
        a = f != k
        w = torch.linalg.solve((X[a].T @ X[a] + I).cpu(), (X[a].T @ t[a]).cpu()).to(dev)
        s[~a] = X[~a] @ w
    return auc(s, y)


m = sys.argv[1]
for j in range(1, 5):
    r = Rec(m, j)
    kind = torch.as_tensor(np.asarray(r.kind), device=dev)
    out = []
    for lo, hi in ((0, 20), (0, 40), (100, 250)):
        X = counts(r, lo, hi)
        for name, a, b in (('train/T1', 0, 1), ('train/T3', 0, 2), ('T1/T3', 1, 2)):
            k = (kind == a) | (kind == b)
            y = kind[k] == b
            p = y[torch.as_tensor(np.random.default_rng(1).permutation(int(k.sum())), device=dev)]
            out.append(f'{name} {cv(X[k], y):.3f} (shuffled {cv(X[k], p):.3f})')
        out[-3] = f'\n   {lo}-{hi} ms: ' + out[-3]
    print(m, j, ' '.join(out), flush=True)
