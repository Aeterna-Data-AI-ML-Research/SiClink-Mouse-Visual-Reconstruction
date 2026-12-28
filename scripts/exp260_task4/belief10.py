"""EXP262: third round. The Gaussian evidence needs a temperature of 2.5 / 1.5, so its errors are described wrongly somewhere. Instead of one temperature: a weight for every group of directions (sorted by signal against error),
learned so that the true character gets the most belief among the practice images (cross entropy), few parameters (learn.py with a free 300 x 300 matrix overfitted at once). Learned on seven parts, judged on the eighth.
 w: one weight per group; wa: two weights per group, one for the product y * x and one for x * x / 2 (shrinkage of the prediction)
usage: belief10.py mouse [groups=12] [M=300]"""
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from dec import data
from ocfdiff import fields, filt
T, dev, t0 = Path('/tmp/siclink260'), 'cuda', time.time()
m = sys.argv[1]
arg = dict(a.split('=') for a in sys.argv[2:])
GR, M = int(arg.get('groups', 12)), int(arg.get('M', 300))
p = np.load(T / 'pool.npz')
img, kind = p['images'], p['kind']
out = []
with torch.no_grad():
    for i in range(0, len(img), 2048):
        x = torch.as_tensor(img[i:i + 2048].astype('f4') / 255, device=dev)
        v = []
        for s in (1, 2):
            f = fields(F.pad(x, (8,) * 4), s).square()[..., 8:72, 8:72].reshape(-1, 1, 64, 64)
            f = F.avg_pool2d(filt(f, 2), 4).clamp_min(0).sqrt().reshape(len(x), -1)
            v.append(f / f.norm(dim=1).mean())
        out.append(torch.cat(v, 1))
maps = F.normalize(torch.cat(out), dim=1)
g = lambda x: torch.as_tensor(np.asarray(x, 'f8'), device=dev)
use0 = np.array([1, 1, 1, .5, 0, 0, 0, 0, 0, 0])[kind]
t1 = 2.5 if m == 'mice1' else 1.5
P = []
for k in range(8):
    d = data(m, 6, f'_E{k}', M, .5, None, 'oofE')
    held = d['held']
    use = use0.copy()
    use[held] = 0
    use[np.load(T / f'bad{k}.npy')] = 0
    w = np.flatnonzero(use > 0)
    A = torch.linalg.cholesky(torch.linalg.inv(g(d['H'] @ d['H'].T + np.diag(d['noise']**2 / 5))))
    x = g(d['P'][w]) @ A
    ev, V = torch.linalg.eigh(torch.cov(x[::5].T))                     # directions of the predictions with equal, independent errors, most informative first
    V = V.flip(1)
    x, h, y = x @ V, g(d['P'][held]) @ A @ V, g(d['Y'][held]) @ A @ V
    cut = np.unique(np.round(np.geomspace(4, M, GR)).astype(int))
    a = np.r_[0, cut[:-1]]
    one = lambda u, v: torch.stack([u[:, i:j] @ v[:, i:j].T for i, j in zip(a, cut)])
    q2 = torch.stack([.5 * (x[:, i:j]**2).sum(1) for i, j in zip(a, cut)])
    P.append(dict(c=one(y, x).float(), q=q2.float(), ct=torch.stack([(y[:, i:j] * h[:, i:j]).sum(1) for i, j in zip(a, cut)]).float(), qt=torch.stack([.5 * (h[:, i:j]**2).sum(1) for i, j in zip(a, cut)]).float(),
                  lp=g(np.log(use[w])).float(), S=maps[torch.as_tensor(held, device=dev)] @ maps[torch.as_tensor(w, device=dev)].T))
n = len(cut)
print(f'{m}: groups end at {cut.tolist()} | {time.time() - t0:.0f}s', flush=True)


def logits(z, wa, wb, wp):
    l = torch.einsum('g,gbi->bi', wa, z['c']) - (wb[:, None] * z['q']).sum(0) + wp * z['lp']
    return l, (wa[:, None] * z['ct']).sum(0) - (wb[:, None] * z['qt']).sum(0)


def judge(z, par):
    l, lt = logits(z, *par)
    r = (lt - torch.logsumexp(torch.cat([l, lt[:, None]], 1), 1)) / np.log(2)
    return torch.stack([r, (torch.softmax(l, 1) * z['S']).sum(1)]).detach().cpu().numpy()


def par_of(u, mode):
    if mode == 'one':
        e = torch.exp(u[0]).expand(n)
        return e, e, torch.exp(u[1])
    if mode == 'w':
        e = torch.exp(u[:n])
        return e, e, torch.exp(u[n])
    return torch.exp(u[:n]), torch.exp(u[n:2 * n]), torch.exp(u[2 * n])


base = np.concatenate([judge(z, (torch.full((n,), 1 / t1, device=dev),) * 2 + (torch.tensor(1 / t1, device=dev),)) for z in P], 1)
print(f'{m} fixed temperature {t1}: rank {base[0].mean():.3f} sim {base[1].mean():.4f}')
for mode, size in (('one', 2), ('w', n + 1), ('wa', 2 * n + 1)):
    r, us = [], []
    for k in range(8):
        u = torch.full((size,), -float(np.log(t1)), device=dev, requires_grad=True)
        opt = torch.optim.Adam([u], lr=.05)
        for step in range(150):
            opt.zero_grad()
            for z in (P[j] for j in range(8) if j != k):
                l, lt = logits(z, *par_of(u, mode))
                (-(lt - torch.logsumexp(torch.cat([l, lt[:, None]], 1), 1)).mean() / 7).backward()
            (.002 * ((u + np.log(t1))**2).sum()).backward()
            opt.step()
        us.append(u.detach())
        r.append(judge(P[k], par_of(u, mode)))
    r = np.concatenate(r, 1)
    e = r - base
    print(f'{m} learned {mode}: rank {r[0].mean():.3f} ({e[0].mean():+.3f} +- {e[0].std() / len(e[0])**.5:.3f}) sim {r[1].mean():.4f} ({e[1].mean():+.4f} +- {e[1].std() / len(e[1])**.5:.4f}) | weights {torch.stack(us).mean(0).exp().cpu().numpy().round(2).tolist()} | {time.time() - t0:.0f}s', flush=True)
    for q in (.7, 1.4):                                                  # the same weights, all flatter or sharper
        s = np.concatenate([judge(P[k], [v * q for v in par_of(us[k], mode)]) for k in range(8)], 1) - base
        print(f'{m}    x {q}: rank {s[0].mean():+.3f} sim {s[1].mean():+.4f} +- {s[1].std() / len(s[1])**.5:.4f}')
