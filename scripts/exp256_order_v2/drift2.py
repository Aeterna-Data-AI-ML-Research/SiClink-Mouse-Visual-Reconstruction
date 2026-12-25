"""EXP256: best drift direction and the place of Task 1 / Task 3 along it. usage: drift2.py mouse session"""
import sys, numpy as np, torch
from nce import Rec, OUT, dev; from slow import counts
torch.set_num_threads(2); m, j = sys.argv[1], int(sys.argv[2]); r = Rec(m, j); kind, lab = np.asarray(r.kind), np.asarray(r.label); F = {'whole': counts(r, 0, 250).cpu().double(), 'two halves': torch.cat([counts(r, 0, 125), counts(r, 125, 250)], 1).cpu().double()}
srt = lambda k: torch.as_tensor((lambda i: i[np.argsort(lab[i], kind='stable')])(np.where(kind == k)[0])); o, o1, o3 = srt(0), srt(1), srt(2); G = 2748
def direction(D, lam):
    U = D.shape[2]; s = D.sum(1); A = torch.einsum('gku,gkv->uv', D, D); B = (s.T @ s - A) / (len(D) * 12); C = A / (len(D) * 4) + lam * torch.eye(U, dtype=torch.double); e, v = torch.linalg.eigh(C); W = v @ torch.diag(e**-.5) @ v.T; ev, q = torch.linalg.eigh(W @ B @ W); return W @ q[:, 0], ev[:3].numpy()
def icc(y, n): y = y.reshape(-1, n); y = (y - y.mean()) / y.std(); s = y.sum(1); return float((s**2 - (y**2).sum(1)).mean() / (n * (n - 1)))
best = None; txt = []
for name, X in F.items():
    X = (X - X[o].mean(0)) / X[o].std(0).clamp_min(1e-3); D = X[o].reshape(G, 4, -1); D = D - D.mean((0, 1))
    for lam in (.02, .3, 1., 3., 10.):
        sc = []
        for f in range(4):
            a = torch.as_tensor(np.arange(G) % 4 != f); w, _ = direction(D[a], lam); sc.append(icc(D[~a] @ w, 4))
        c = float(np.mean(sc)); txt.append(f'{name} {lam}: {c:+.3f}')
        if best is None or c < best[0]: best = (c, name, lam, X, D)
c, name, lam, X, D = best; w, ev = direction(D, lam); y = X @ w; mu, sd = y[o].mean(), y[o].std(); y = (y - mu) / sd; q = lambda a: np.round(np.percentile(a.numpy(), [5, 25, 50, 75, 95]), 2)
print(f'{m}_{j}: unseen repeat correlation (s.e. .0078) ' + ', '.join(txt) + f'\n   best {name} {lam} {c:+.3f} -> {100 * -4 * c:.0f}% of the variance is time | train {q(y[o])} | T3 {q(y[o3])} | T1 {q(y[o1])}, mean {float(y[o1].mean()):+.2f} sd {float(y[o1].std()):.2f}, T1 repeat correlation {icc(y[o1], 20):+.4f} (s.e. .0039)', flush=True)
np.savez(OUT / f'drift2_{m}_{j}.npz', y=y.numpy(), icc=c, w=w.numpy(), name=name, lam=lam)
