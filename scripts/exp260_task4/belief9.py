"""EXP262: second round of ideas about the belief, all characters, parts scored with models that never saw them (see belief8.py for rank and sim).
 A: number of directions M, weight of the diagonal in the error covariance (shr), temperature
 B: the average prediction corrected by a regression of the HONEST errors of other characters on image features (contours, four scales): does the response model leave something that images explain?
usage: belief9.py mouse [parts=8] [do=AB]"""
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
KP, DO = int(arg.get('parts', 8)), arg.get('do', 'AB')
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
g = lambda x: torch.as_tensor(np.asarray(x, 'f8'), device=dev)
use0 = np.array([1, 1, 1, .5, 0, 0, 0, 0, 0, 0])[kind]
t1 = 2.5 if m == 'mice1' else 1.5
rows, share = {}, {}


def judge(name, l, lt, S, t):
    q = l / t
    a = torch.cat([q, (lt / t)[:, None]], 1)
    r = (a[:, -1] - torch.logsumexp(a, 1)) / np.log(2)
    rows.setdefault(name, []).append(torch.stack([r, (torch.softmax(q, 1) * S).sum(1).double()]).cpu().numpy())


def evidence(Pw, Ph, Yh, Sg, lp):
    A = torch.linalg.cholesky(torch.linalg.inv(Sg))
    x, h, y = Pw @ A, Ph @ A, Yh @ A
    return y @ x.T - .5 * (x**2).sum(1) + lp, (y * h).sum(1) - .5 * (h**2).sum(1)


for k in range(KP):
    d = data(m, 6, f'_E{k}', 300, .5, None, 'oofE')
    held = d['held']
    use = use0.copy()
    use[held] = 0
    use[np.load(T / f'bad{k}.npy')] = 0
    w = np.flatnonzero(use > 0)
    lp, wt = g(np.log(use[w])), torch.as_tensor(w, device=dev)
    S = maps[torch.as_tensor(held, device=dev)] @ maps[wt].T
    full = lambda q: g(q['H'] @ q['H'].T + np.diag(q['noise']**2 / 5))
    judge('base', *evidence(g(d['P'][w]), g(d['P'][held]), g(d['Y'][held]), full(d), lp), S, t1)
    if 'A' in DO:
        for M in (150, 300, 500, 800):
            if M > d['Y'].shape[1] and M > 816:
                continue
            for shr in (.15, .3, .5, .8):
                q = data(m, 6, f'_E{k}', M, shr, None, 'oofE')
                l = evidence(g(q['P'][w]), g(q['P'][held]), g(q['Y'][held]), full(q), lp)
                for t in (t1 * .8, t1, t1 * 1.25):
                    judge(f'M {M} shr {shr} temperature {t:.2f}', *l, S, t)
    if 'B' in DO:
        o = np.load(T / f'oofE_{m}.npz')
        tr = np.setdiff1d(o['ids'], held)
        R = g(d['res'])                                                 # honest errors of the other characters, same order as tr
        assert len(R) == len(tr)
        ti, hi = torch.as_tensor(tr, device=dev), torch.as_tensor(held, device=dev)
        mu = f[ti].mean(0)
        z = f - mu
        K = lambda a, b: torch.exp(-((z[a]**2).sum(1)[:, None] + (z[b]**2).sum(1)[None] - 2 * z[a] @ z[b].T).clamp_min(0) / (2 * wid * v0)).double()
        v0 = float((z[ti]**2).sum(1).mean())
        fold = torch.as_tensor(np.random.default_rng(4).permutation(len(tr)) % 5, device=dev)
        top = None
        for wid in (.5, 1., 2., 4.):
            Kt = K(ti, ti)
            for lam in (1., 3., 10., 30., 100.):
                c = torch.zeros_like(R)
                for q in range(5):
                    a, b = fold != q, fold == q
                    c[b] = Kt[b][:, a] @ torch.linalg.solve(Kt[a][:, a] + lam * torch.eye(int(a.sum()), device=dev), R[a])
                s = float(1 - ((R - c)**2).sum() / (R**2).sum())
                if top is None or s > top[0]:
                    top = (s, wid, lam, c)
        s, wid, lam, c = top
        co = torch.linalg.solve(K(ti, ti) + lam * torch.eye(len(ti), device=dev), R)
        add = torch.cat([K(torch.cat([wt, hi])[i:i + 8192], ti) @ co for i in range(0, len(wt) + len(hi), 8192)])
        Rh = g(d['Y'][held]) - g(d['P'][held])
        share.setdefault('left-out', []).append(s)
        share.setdefault('scored', []).append(float(1 - ((Rh - add[len(wt):])**2).sum() / (Rh**2).sum()))
        share.setdefault('choice', []).append((wid, lam))
        e = R - c
        C = e.T @ e / len(e)
        C = .5 * C + .5 * torch.diag(torch.diag(C))                    # contains the noise of 5 repeats already
        for a in (.5, 1.):
            for t in (t1 * .8, t1):
                judge(f'B corrected x {a} temperature {t:.2f}', *evidence(g(d['P'][w]) + a * add[:len(wt)], g(d['P'][held]) + a * add[len(wt):], g(d['Y'][held]), C if a == 1 else full(d), lp), S, t)
    print(f'{m} part {k} done {time.time() - t0:.0f}s', flush=True)
print(m, 'share of the honest errors that image features explain', share)
rows = {k: np.concatenate(v, 1) for k, v in rows.items()}
base = rows['base']
for k, v in sorted(rows.items(), key=lambda q: -q[1][1].mean()):
    z = v - base
    e = z.std(1) / z.shape[1]**.5
    print(f'{m} {k:40s} rank {v[0].mean():7.3f} ({z[0].mean():+.3f} +- {e[0]:.3f}) | sim {v[1].mean():.4f} ({z[1].mean():+.4f} +- {e[1]:.4f})')
print(f'{base.shape[1]} characters, {time.time() - t0:.0f}s')
