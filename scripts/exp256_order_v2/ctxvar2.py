"""EXP256: do longer or smoother averages around a position help? usage: ctxvar2.py mouse (after ctxdump)"""
import sys
import numpy as np
import torch
exec(open('ctxvar.py').read().split("if __name__ == '__main__':")[0])
from slow import counts


def walkn(cur, step):
    pp, q = np.maximum(cur, 0) // G, np.maximum(cur, 0) % G
    n = step[pp, q]
    return np.where((cur >= 0) & (n >= 0), pp * G + n, -1)


far, ex = [], []
for r in range(4):
    x = Rec(m, r + 1)
    kind, lab = np.asarray(x.kind), np.asarray(x.label)
    i = np.where(kind == 0)[0]
    tr = torch.as_tensor(i[np.argsort(lab[i], kind='stable')], device=dev)
    c = counts(x, 0, 250)
    c = ((c - c.mean(0)) / c.std(0).clamp_min(.05))[tr]
    rows = np.where(KK[0] == r)[0]
    pos = KK[1, rows]
    at = np.full(G * P, -1)
    at[pos] = KK[2, rows]
    W = {'n1': lambda d: float(13 <= d <= 30), 'n2': lambda d: float(d > 30), 'e1': lambda d: np.exp(-d / 2), 'e2': lambda d: np.exp(-d / 6), 'e3': lambda d: np.exp(-d / 20)}
    acc = {k: torch.zeros(len(pos), c.shape[1], device=dev) for k in W}
    cnt = {k: torch.zeros(len(pos), 1, device=dev) for k in W}
    for st in (pv, nx):
        cur = pos.copy()
        for d in range(1, 61):
            cur = walkn(cur, st)
            t = np.where(cur >= 0, at[np.maximum(cur, 0)], -1)
            ok = torch.as_tensor(t >= 0, device=dev).float()[:, None]
            v = c[torch.as_tensor(np.maximum(t, 0), device=dev)] * ok
            for k, w in W.items():
                if w(d) > 1e-3:
                    acc[k] += float(w(d)) * v
                    cnt[k] += float(w(d))**2 * ok
    f = {k: acc[k] / cnt[k].clamp_min(1e-3)**.5 for k in W}
    far.append(torch.cat([f['n1'], f['n2']], 1))
    ex.append(torch.cat([f['e1'], f['e2'], f['e3']], 1))
far, ex = torch.cat(far), torch.cat(ex)
M, _ = ridge(XX, lam)
judge('Gaussian, current', gauss(M))
M1, _ = ridge(torch.cat([XX, far], 1), lam)
judge('+ averages 13-30 and 31-60 trials away', gauss(M1))
M2, _ = ridge(torch.cat([XX, far, ex], 1), lam)
judge('+ smooth averages', gauss(M2))
M3, _ = ridge(torch.cat([XX, far, 2 * ex], 1), lam)
judge('+ smooth averages, lighter penalty', gauss(M3))
W = white(YY - M3)
y, mu = YY @ W, M3 @ W
yy = y / ((1 + y.pow(2).mean(1, keepdim=True)) / 2).sqrt()
judge('+ trial gain normalised', lambda c, t: yy[t] @ mu[c].T - .5 * (mu[c]**2).sum(1))
cl = y.clamp(-3, 3)
judge('+ outliers clipped at 3 sd', lambda c, t: cl[t] @ mu[c].T - .5 * (mu[c]**2).sum(1))
