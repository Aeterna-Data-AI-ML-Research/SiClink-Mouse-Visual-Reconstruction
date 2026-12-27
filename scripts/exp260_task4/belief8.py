"""EXP262: ideas about the BELIEF, judged on all characters in seconds instead of drawing for hours. Part k is always scored with models, errors and regressions that never saw it.
 rank: log2 probability of the true character when it is added to the practice images; sim: similarity (contour energy maps, cosine) of the believed practice images to the true character, which is NOT among them
Ideas: temperature; E = one belief from the average of the two models, votes = average of two beliefs, sum = both evidences with their own errors;
 regression from the measured response to image features (real responses only) as extra evidence with weight a.
usage: belief8.py mouse [M=300] [pcs=150] [parts=8]"""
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
M, C, KP = int(arg.get('M', 300)), int(arg.get('pcs', 150)), int(arg.get('parts', 8))
p = np.load(T / 'pool.npz')
img, kind = p['images'], p['kind']
out = []
with torch.no_grad():
    for i in range(0, len(img), 2048):
        x = torch.as_tensor(img[i:i + 2048].astype('f4') / 255, device=dev)
        v = []
        for s, k in ((1, 4), (2, 4), (4, 8)):
            f = fields(F.pad(x, (8,) * 4), s).square()[..., 8:72, 8:72].reshape(-1, 1, 64, 64)
            f = F.avg_pool2d(filt(f, 2), k).clamp_min(0).sqrt().reshape(len(x), -1)
            v.append(f / f.norm(dim=1).mean())
        b = F.avg_pool2d(filt(x[:, None], 2), 4).flatten(1)
        v.append(b / b.norm(dim=1).mean())
        out.append(torch.cat(v, 1))
f = torch.cat(out)
maps = F.normalize(f[:, :2048], dim=1)
print(f'features of {len(f)} images {time.time() - t0:.0f}s', flush=True)
g = lambda x: torch.as_tensor(np.asarray(x, 'f8'), device=dev)
use0 = np.array([1, 1, 1, .5, 0, 0, 0, 0, 0, 0])[kind]
TEMPS = (1.75, 2.5, 3.5) if m == 'mice1' else (1.05, 1.5, 2.1)
t1 = TEMPS[1]
rows = {}


def judge(name, l, lt, S, t):
    q = l / t
    a = torch.cat([q, (lt / t)[:, None]], 1)
    r = (a[:, -1] - torch.logsumexp(a, 1)) / np.log(2)
    s = (torch.softmax(q, 1) * S).sum(1)
    rows.setdefault(name, []).append(torch.stack([r, s.double()]).cpu().numpy())


for k in range(KP):
    D = {v: data(m, 6, f'_{v}{k}', M, .5, None, f'oof{v}') for v in 'ERQ'}
    held = D['E']['held']
    use = use0.copy()
    use[held] = 0
    use[np.load(T / f'bad{k}.npy')] = 0
    w = np.flatnonzero(use > 0)
    lp, wt = g(np.log(use[w])), torch.as_tensor(w, device=dev)
    S = maps[torch.as_tensor(held, device=dev)] @ maps[wt].T
    L = {}
    for v, d in D.items():
        A = torch.linalg.cholesky(torch.linalg.inv(g(d['H'] @ d['H'].T + np.diag(d['noise']**2 / 5))))
        x, h, y = g(d['P'][w]) @ A, g(d['P'][held]) @ A, g(d['Y'][held]) @ A
        L[v] = (y @ x.T - .5 * (x**2).sum(1) + lp, (y * h).sum(1) - .5 * (h**2).sum(1))
    for t in TEMPS:
        judge(f'E temperature {t}', *L['E'], S, t)
    for v in 'RQ':
        judge(f'{v} alone', *L[v], S, t1)
    judge('sum of both evidences / 2', (L['R'][0] + L['Q'][0]) / 2, (L['R'][1] + L['Q'][1]) / 2, S, t1)
    for t in TEMPS[:2]:
        z = [torch.logsumexp(torch.cat([L[v][0] / t, (L[v][1] / t)[:, None]], 1), 1) for v in 'RQ']
        judge(f'votes, temperature {t}', torch.logsumexp(torch.stack([L[v][0] / t - a[:, None] for v, a in zip('RQ', z)]), 0), torch.logsumexp(torch.stack([L[v][1] / t - a for v, a in zip('RQ', z)]), 0), S, 1.)
    # regression from real responses to image features
    d = D['E']
    tr = np.setdiff1d(np.arange(2748), held)
    ti, hi = torch.as_tensor(tr, device=dev), torch.as_tensor(held, device=dev)
    mu = f[ti].mean(0)
    some = torch.as_tensor(np.r_[tr, w[w >= 2748][::7]], device=dev)
    V = torch.linalg.eigh(torch.cov((f[some] - mu).T.double()))[1].flip(1)[:, :C]
    G = torch.cat([(f[i:i + 8192] - mu).double() @ V for i in range(0, len(f), 8192)])
    G = G / G[ti].std(0)
    Y = g(d['Y'])
    X = (Y - Y[ti].mean(0)) / Y[ti].std(0).mean()
    r2 = ((X**2).sum(1)[:, None] + (X**2).sum(1)[None] - 2 * X @ X.T).clamp_min(0) / M
    kern = {'linear': X @ X.T / M, 'curved': torch.exp(-r2 / (2 * r2[ti][:, ti].median()))}
    fold = np.random.default_rng(3).permutation(len(tr)) % 6
    for name, K in kern.items():
        c, top = G[ti].mean(0), None
        for lam in ((.03, .1, .3, 1., 3., 10., 30.) if name == 'linear' else (.01, .03, .1, .3, 1.)):
            o = torch.zeros(len(tr), C, device=dev, dtype=torch.float64)
            for q in range(6):
                a, b = ti[torch.as_tensor(fold != q, device=dev)], ti[torch.as_tensor(fold == q, device=dev)]
                o[torch.as_tensor(fold == q, device=dev)] = c + K[b][:, a] @ torch.linalg.solve(K[a][:, a] + lam * torch.eye(len(a), device=dev), G[a] - c)
            s = float(1 - ((o - G[ti])**2).mean() / G[ti].var(0).mean())
            if top is None or s > top[0]:
                top = (s, lam, o)
        te = c + K[hi][:, ti] @ torch.linalg.solve(K[ti][:, ti] + top[1] * torch.eye(len(ti), device=dev), G[ti] - c)
        cov = lambda r: .7 * (r.T @ r / len(r)) + .3 * torch.diag((r**2).mean(0))
        A, B = (torch.linalg.cholesky(torch.linalg.inv(cov(r))) for r in (top[2] - G[ti], G[ti] - c))
        n = lambda q: .5 * (((q - c) @ B)**2).sum(1)
        x, y, h = G[wt] @ A, te @ A, G[hi] @ A
        lw = y @ x.T - .5 * (x**2).sum(1) - .5 * (y**2).sum(1)[:, None] + n(G[wt])
        lt = -.5 * ((y - h)**2).sum(1) + n(G[hi])
        if k == 0:
            print(f'{m} part 0, {name}: explains {top[0]:.3f} of the image features (left-out training characters), ridge {top[1]}; scored characters {float(1 - ((te - G[hi])**2).mean() / G[hi].var(0).mean()):.3f}', flush=True)
        judge(f'{name} regression alone', lw + lp, lt, S, 1.)
        for a in (.05, .1, .2, .3, .5):
            judge(f'E + {name} x {a}', L['E'][0] / t1 + a * lw, L['E'][1] / t1 + a * lt, S, 1.)
rows = {k: np.concatenate(v, 1) for k, v in rows.items()}
base = rows[f'E temperature {t1}']
np.savez(T / f'belief8_{m}.npz', **{k.replace(' ', '_'): v for k, v in rows.items()})
for k, v in rows.items():
    z = v - base
    e = z.std(1) / z.shape[1]**.5
    print(f'{m} {k:32s} rank {v[0].mean():7.3f} ({z[0].mean():+.3f} +- {e[0]:.3f}) | sim {v[1].mean():.4f} ({z[1].mean():+.4f} +- {e[1]:.4f})')
print(f'{base.shape[1]} characters, {time.time() - t0:.0f}s')
