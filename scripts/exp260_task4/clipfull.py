"""EXP262: the matching networks of clip6.py (model=0) trained on ALL 2,748 training characters, for the 600 real shapes. Runs on the rented machine with training recordings only; the weights go back to the Mac, where realev.py applies them.
Every network leaves out a fifth of the characters; their responses give the fair correction. seeds sets of five networks.
usage: clipfull.py mouse [seeds=3] [steps=1200] [drop=.4] [wd=.05] [out=n2]  -> clipfull_{out}_{mouse}.pt"""
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import regev
from dec import T
m, dev, t0 = sys.argv[1], 'cuda', time.time()
arg = dict(a.split('=') for a in sys.argv[2:])
S, steps, drop, wd, out = int(arg.get('seeds', 3)), int(arg.get('steps', 1200)), float(arg.get('drop', .4)), float(arg.get('wd', .05)), arg.get('out', 'n2')
dim, hid, lr, mix = 256, 1024, .001, .5
p = np.load(T / 'pool.npz')
img, kind = p['images'], p['kind']
f = regev.features(img, dev)
g = lambda x: torch.as_tensor(np.asarray(x, 'f8'), device=dev)
tr_all = np.load(T / f'f_{m}_6.npz')['tr'].astype('f4')
W = np.load(T / f'e_{m}_6_E0.npz')['W']


class Side(nn.Module):
    def __init__(s, n):
        super().__init__()
        s.lin = nn.Linear(n, dim)
        s.net = nn.Sequential(nn.Dropout(drop), nn.Linear(n, hid), nn.GELU(), nn.Dropout(drop), nn.Linear(hid, dim))
        nn.init.zeros_(s.net[-1].weight)
        nn.init.zeros_(s.net[-1].bias)

    def forward(s, x):
        return s.lin(F.dropout(x, drop / 2, s.training)) + s.net(x)


class Match(nn.Module):
    def __init__(s, a, b):
        super().__init__()
        s.y, s.x = Side(a), Side(b)
        s.t, s.bias = nn.Parameter(torch.tensor(2.)), nn.Linear(dim, 1)


z = g(tr_all @ W)
q = z - z.mean((0, 1))
N, K = q.shape[:2]
C = (q.sum(1).T @ q.sum(1) - torch.einsum('nki,nkj->ij', q, q)) / (N * K * (K - 1))
V = torch.linalg.eigh((C + C.T) / 2)[1].flip(1)[:, :400]
z = z @ V
c0 = z.mean((0, 1))
sy = float(z.mean(1).std(0).mean())
Y = ((z - c0) / sy).float()
use = np.array([1, 1, 1, .5, 0, 0, 0, 0, 0, 0])[kind]
w = np.flatnonzero(use > 0)
mu = f[:N].mean(0)
ev, U = torch.linalg.eigh(torch.cov((f[torch.as_tensor(np.r_[np.arange(N), w[w >= 2748][::7]], device=dev)] - mu).T.double()))
U = U.flip(1)[:, :300]
G = (f[:N] - mu).double() @ U
sx = float(G.std(0).mean())
G = (G / sx).float() * 2
nets, folds, acc = [], [], []
for s in range(S):
    fold = np.random.default_rng(200 + s).permutation(N) % 5
    folds.append(fold)
    for j in range(5):
        torch.manual_seed(100 * s + j)
        a, b = torch.as_tensor(np.flatnonzero(fold != j), device=dev), torch.as_tensor(np.flatnonzero(fold == j), device=dev)
        net = Match(400, 300).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        lab = torch.arange(len(a), device=dev)
        for step in range(steps):
            for u in opt.param_groups:
                u['lr'] = lr * min(1, (step + 1) / 50) * .5 * (1 + np.cos(np.pi * step / steps))
            r = torch.rand(len(a), K, device=dev)
            n = torch.randint(1, K + 1, (len(a), 1), device=dev)
            sel = (r.argsort(1).argsort(1) < n).float()
            yb, gx = (Y[a] * sel[:, :, None]).sum(1) / n, G[a]
            if step % 2:
                pm, lam = torch.randperm(len(a), device=dev), torch.rand(len(a), 1, device=dev) * mix
                yb, gx = (1 - lam) * yb + lam * yb[pm], (1 - lam) * gx + lam * gx[pm]
            l = net.t.exp() * F.normalize(net.y(yb), dim=1) @ F.normalize(net.x(gx), dim=1).T
            loss = (F.cross_entropy(l, lab) + F.cross_entropy(l.T, lab)) / 2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            l = net.t.exp() * F.normalize(net.y(Y[b].mean(1)), dim=1) @ F.normalize(net.x(G[b]), dim=1).T
            acc.append(float(-F.cross_entropy(l, torch.arange(len(b), device=dev)) + np.log(len(b))) / np.log(2))
        nets.append({k: v.cpu() for k, v in net.state_dict().items()})
torch.save(dict(nets=nets, folds=np.array(folds), V=V.cpu().float(), c0=c0.cpu().float(), sy=sy, mu=mu.cpu(), U=U.cpu().float(), sx=sx, W=torch.as_tensor(W).float(), acc=acc, check=l[:5, :5].cpu(), drop=drop), f'/workspace/siclink/out/clipfull_{out}_{m}.pt')
print(f'{m}: {len(nets)} networks, information about left-out characters {np.mean(acc):.2f} +- {np.std(acc):.2f} bits of {np.log2(N / 5):.1f} | {time.time() - t0:.0f}s')
