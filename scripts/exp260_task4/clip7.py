"""EXP262: matching networks (clip6.py, model=0) trained on ALL recordings of both mice at once: one shared image network, one response network per group of recordings (session 6 of each mouse, recordings 1-4 of each mouse, aux_{mouse}.npz).
Same characters, so this only makes the image side less noisy. Same fair correction, same outputs ev_{tag}_{mouse}_{part}.npz, both mice.
usage: clip7.py [tag=m0] [parts=0-1] [steps=1500] [aux=1] [auxw=.5] [drop=.4] [dim=384] [hid=1024] [shift=0] [img=contour|both]"""
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import regev
from dec import T, data
dev, t0, N = 'cuda', time.time(), 2748
arg = dict(a.split('=') for a in sys.argv[1:])
tag, steps, aux, auxw, drop, dim, hid = arg.get('tag', 'm0'), int(arg.get('steps', 1500)), int(arg.get('aux', 1)), float(arg.get('auxw', .5)), float(arg.get('drop', .4)), int(arg.get('dim', 384)), int(arg.get('hid', 1024))
lr, wd, mix, SHIFT = float(arg.get('lr', .001)), float(arg.get('wd', .05)), .5, int(arg.get('shift', 0))
a_, b_ = (arg.get('parts', '0-1') + '-' + arg.get('parts', '0-1')).split('-')[:2]
AS = (.1, .2, .3, .45, .7, 1.)
MICE = ('mice1', 'mice2')
p = np.load(T / 'pool.npz')
img, kind = p['images'], p['kind']
f = regev.features(img, dev)
maps = F.normalize(f[:, :2048], dim=1)
moved = [f[:N]] + [regev.features(np.roll(img[:N], s, (1, 2)), dev) for s in ((1, 0), (-1, 0), (0, 1), (0, -1))] if SHIFT else [f[:N]]
g = lambda x: torch.as_tensor(np.asarray(x, 'f8'), device=dev)
raw = {m: g(np.load(T / f'f_{m}_6.npz')['tr'].astype('f4') @ np.load(T / f'e_{m}_6_E0.npz')['W']) for m in MICE}
AUX = {m: torch.as_tensor(np.load(T / f'aux_{m}.npz')['Y'].astype('f4'), device=dev) for m in MICE} if aux else {}
ids = np.load(T / 'oofE_mice1.npz')['ids']


class Side(nn.Module):
    def __init__(s, n, d):
        super().__init__()
        s.lin = nn.Linear(n, d)
        s.net = nn.Sequential(nn.Dropout(drop), nn.Linear(n, hid), nn.GELU(), nn.Dropout(drop), nn.Linear(hid, d))
        nn.init.zeros_(s.net[-1].weight)
        nn.init.zeros_(s.net[-1].bias)

    def forward(s, x):
        return s.lin(F.dropout(x, drop / 2, s.training)) + s.net(x)


class Match(nn.Module):
    def __init__(s, groups, nx):
        super().__init__()
        s.y = nn.ModuleDict({k: Side(400, dim) for k in groups})
        s.x = Side(nx, dim)
        s.own = nn.ModuleDict({k: nn.Linear(dim, dim, bias=False) for k in groups})      # every group sees its own part of the shared image description
        for v in s.own.values():
            nn.init.eye_(v.weight)
        s.t = nn.ParameterDict({k: nn.Parameter(torch.tensor(2.)) for k in groups})

    def forward(s, k, y, hx):
        return s.t[k].exp() * F.normalize(s.y[k](y), dim=1) @ F.normalize(s.own[k](hx), dim=1).T


rows, info = {}, {m: [] for m in MICE}


def judge(name, l, lt, S):
    r = lt - torch.logsumexp(torch.cat([l, lt[:, None]], 1), 1)
    rows.setdefault(name, []).append(torch.stack([r / np.log(2), (torch.softmax(l, 1) * S).sum(1).double()]).cpu().numpy())


for k in range(int(a_), int(b_) + 1):
    torch.manual_seed(k)
    D = {m: data(m, 6, f'_E{k}', 300, .5, None, 'oofE') for m in MICE}
    held = D['mice1']['held']
    assert (held == D['mice2']['held']).all()
    use = np.array([1, 1, 1, .5, 0, 0, 0, 0, 0, 0])[kind]
    use[held] = 0
    use[np.load(T / f'bad{k}.npy')] = 0
    w = np.flatnonzero(use > 0)
    ww, tr = np.r_[w, held], np.setdiff1d(ids, held)
    ti, hi = torch.as_tensor(tr, device=dev), torch.as_tensor(held, device=dev)
    S, lp = maps[hi] @ maps[torch.as_tensor(w, device=dev)].T, g(np.log(use[w]))
    Y = {}
    for m in MICE:
        q = raw[m][ti]
        q = q - q.mean((0, 1))
        K = q.shape[1]
        C = (q.sum(1).T @ q.sum(1) - torch.einsum('nki,nkj->ij', q, q)) / (len(tr) * K * (K - 1))
        z = raw[m] @ torch.linalg.eigh((C + C.T) / 2)[1].flip(1)[:, :400]
        Y[m] = ((z - z[ti].mean((0, 1))) / z.mean(1)[ti].std(0).mean()).float()
        if aux:
            Y['aux' + m] = (AUX[m] - AUX[m][ti].mean((0, 1))) / AUX[m].mean(1)[ti].std(0).mean()
    mu = f[ti].mean(0)
    ev, U = torch.linalg.eigh(torch.cov((f[torch.as_tensor(np.r_[tr, w[w >= N][::7]], device=dev)] - mu).T.double()))
    U = U.flip(1)[:, :300]
    G = torch.cat([(f[i:i + 8192] - mu).double() @ U for i in range(0, len(f), 8192)])
    sx = G[ti].std(0).mean()
    G = (G / sx).float() * 2
    GM = torch.stack([((v - mu).double() @ U / sx).float() * 2 for v in moved])
    fold = np.random.default_rng(100 + k).permutation(len(tr)) % 5
    Q, FA, acc = {m: 0 for m in MICE}, {m: 0 for m in MICE}, {m: [] for m in MICE}
    for j in range(5):
        a, b = ti[torch.as_tensor(fold != j, device=dev)], ti[torch.as_tensor(fold == j, device=dev)]
        net = Match(list(Y), G.shape[1]).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        lab = torch.arange(len(a), device=dev)
        for step in range(steps):
            for u in opt.param_groups:
                u['lr'] = lr * min(1, (step + 1) / 50) * .5 * (1 + np.cos(np.pi * step / steps))
            gx, loss = GM[torch.randint(0, len(GM), (len(a),), device=dev), a], 0
            pm, lam = (torch.randperm(len(a), device=dev), torch.rand(len(a), 1, device=dev) * mix) if step % 2 else (None, None)
            hx = net.x(gx if pm is None else (1 - lam) * gx + lam * gx[pm])
            for n_, y in Y.items():
                K = y.shape[1]
                n = torch.randint(1, K + 1, (len(a), 1), device=dev)
                sel = (torch.rand(len(a), K, device=dev).argsort(1).argsort(1) < n).float()
                yb = torch.einsum('nki,nk->ni', y[a], sel) / n
                if pm is not None:
                    yb = (1 - lam) * yb + lam * yb[pm]
                l = net(n_, yb, hx)
                loss = loss + (1. if n_ in MICE else auxw) * (F.cross_entropy(l, lab) + F.cross_entropy(l.T, lab)) / 2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            ex = torch.cat([net.x(G[torch.as_tensor(ww[i:i + 8192], device=dev)]) for i in range(0, len(ww), 8192)])
            for m in MICE:
                q_, t_ = net(m, Y[m][hi].mean(1), ex).double(), net(m, Y[m][b].mean(1), ex).double()
                own = net(m, Y[m][b].mean(1), net.x(G[b]))
                acc[m].append(float(-F.cross_entropy(own, torch.arange(len(b), device=dev)) + np.log(len(b))) / np.log(2))
                Q[m] = Q[m] + q_ / 5
                FA[m] = FA[m] + torch.stack([torch.logsumexp(v * t_, 0) - np.log(len(b)) for v in AS]) / 5
    n, i = len(held), torch.arange(len(held), device=dev)
    for m in MICE:
        d, t1 = D[m], 2.5 if m == 'mice1' else 1.5
        A = torch.linalg.cholesky(torch.linalg.inv(g(d['H'] @ d['H'].T + np.diag(d['noise']**2 / 5))))
        x, y, h = g(d['P'][w]) @ A, g(d['Y'][held]) @ A, g(d['P'][held]) @ A
        enc, enct = y @ x.T - .5 * (x**2).sum(1), (y * h).sum(1) - .5 * (h**2).sum(1)
        judge(f'{m} response model alone', enc / t1 + lp, enct / t1, S)
        for v, fa in zip(AS, FA[m]):
            l = v * Q[m] - fa
            judge(f'{m} + {tag} x {v}', enc / t1 + lp + l[:, :len(w)], enct / t1 + l[i, len(w) + i], S)
        np.savez(T / f'ev_{tag}_{m}_{k}.npz', q=Q[m].cpu().numpy().astype('f4'), fair=FA[m].cpu().numpy().astype('f4'), AS=np.array(AS), w=w, held=held)
        info[m].append(np.mean(acc[m]))
    print(f'part {k}: information about left-out training characters ' + ', '.join(f'{m} {np.mean(acc[m]):.2f}' for m in MICE) + f' bits | {time.time() - t0:.0f}s', flush=True)
R = {k: np.concatenate(v, 1) for k, v in rows.items()}
for q, v in R.items():
    e = v - R[q[:5] + ' response model alone']
    print(f'{q:36s} rank {v[0].mean():.3f} ({e[0].mean():+.3f} +- {e[0].std() / len(e[0])**.5:.3f}) | sim {v[1].mean():.4f} ({e[1].mean():+.4f} +- {e[1].std() / len(e[1])**.5:.4f})')
print(f'{tag} {" ".join(sys.argv[1:])} | bits {np.mean(info["mice1"]):.3f} {np.mean(info["mice2"]):.3f} | {time.time() - t0:.0f}s')
