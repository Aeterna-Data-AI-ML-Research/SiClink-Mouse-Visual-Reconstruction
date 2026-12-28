"""EXP262, milestone 4: evidence from the other direction. A regression from the measured response to image features (blurred contour energy in 4 directions and blurred ink, principal components), trained on real responses only,
gives every practice image a likelihood ratio log N(F; prediction, error) - log N(F; mean, spread); it is added with weight a to the evidence of the response model.
Judged on check characters (never used by any part): tuning on every 4th, confirmation on the rest.
 rank: log2 probability of the true character when it is added to the practice images (higher = better)
 sim: similarity (cosine of the contour energy maps) between the believed practice images and the true character (true one NOT included)
usage: dec_ev.py mouse temperature [pcs=150]      (features of the practice images are cached in /tmp/siclink262/feat.npz)"""
import sys
import time
from pathlib import Path
import numpy as np
sys.path.insert(0, '/tmp/siclink262/scripts/exp260_task4')
from dec import T, data
m, t0 = sys.argv[1], time.time()
temp = float(sys.argv[2])
arg = dict(a.split('=') for a in sys.argv[3:])
C, M = int(arg.get('pcs', 150)), 300
p = np.load(T / 'pool.npz')
img = p['images']
FT = Path('/tmp/siclink262/feat.npz')
if not FT.exists():
    import torch
    from torch.nn import functional as F
    from ocfdiff import fields, filt
    torch.set_num_threads(3)
    out = []
    with torch.no_grad():
        for i in range(0, len(img), 1024):
            x = torch.as_tensor(img[i:i + 1024].astype('f4') / 255)
            v = []
            for s, k in ((1, 4), (2, 4), (4, 8)):
                f = fields(F.pad(x, (8,) * 4), s).square()[..., 8:72, 8:72].reshape(-1, 1, 64, 64)
                f = F.avg_pool2d(filt(f, 2), k).clamp_min(0).sqrt().reshape(len(x), -1)
                v.append(f / f.norm(dim=1).mean())
            b = F.avg_pool2d(filt(x[:, None], 2), 4).flatten(1)
            v.append(b / b.norm(dim=1).mean())
            out.append(torch.cat(v, 1).numpy().astype('f4'))
    np.savez(FT, f=np.concatenate(out))
    print(f'features {time.time() - t0:.0f}s', flush=True)
f = np.load(FT)['f']
d = data(m, 6, '_AB', M, .5, None, 'oofu')
held = d['held']
tr = np.setdiff1d(np.arange(2748), held)
mu = f[tr].mean(0)
ev, V = np.linalg.eigh(np.cov((f[np.r_[tr, np.arange(2748, len(f), 7)]] - mu).T))
V = V[:, ::-1][:, :C]
G = (f - mu) @ V                                                       # every practice image in C coordinates
sd = G[tr].std(0)
G = G / sd
Y = d['Y'].astype('f8')                                                # measured averages, noise-whitened directions
yc, ys = Y[tr].mean(0), Y[tr].std(0).mean()
X = (Y - yc) / ys


def ridge(K, A, y, lam):
    return K @ np.linalg.solve(A + lam * np.eye(len(A)), y)


fold = np.random.default_rng(3).permutation(len(tr)) % 6
res = {}
lin = X @ X.T / M
r2 = ((X[:, None, :0]).sum(-1) if False else (X**2).sum(1)[:, None] + (X**2).sum(1)[None] - 2 * X @ X.T) / M
for name, K in (('linear', lin), ('curved', np.exp(-r2 / (2 * 1.0 * np.median(r2))))):
    best = None
    for lam in ((.03, .1, .3, 1., 3., 10., 30.) if name == 'linear' else (.01, .03, .1, .3, 1.)):
        o = np.zeros((len(tr), C))
        for k in range(6):
            a, b = tr[fold != k], tr[fold == k]
            c = G[a].mean(0)
            o[fold == k] = c + ridge(K[np.ix_(b, a)], K[np.ix_(a, a)], G[a] - c, lam)
        s = 1 - ((o - G[tr])**2).mean() / G[tr].var(0).mean()
        if best is None or s > best[0]:
            best = (s, lam, o)
    c = G[tr].mean(0)
    te = c + ridge(K[np.ix_(held, tr)], K[np.ix_(tr, tr)], G[tr] - c, best[1])
    res[name] = (best[2], te)
    print(f'{m} {name}: explains {best[0]:.3f} of the image features (left-out training characters), ridge {best[1]}; check characters {1 - ((te - G[held])**2).mean() / G[held].var(0).mean():.3f} | {time.time() - t0:.0f}s', flush=True)
use = np.array([1, 1, 1, .5, 0, 0, 0, 0, 0, 0])[p['kind']]
use[held] = 0
w = np.flatnonzero(use > 0)
lp = np.log(use[w])
L = np.linalg.cholesky(np.linalg.inv((d['H'] @ d['H'].T + np.diag(d['noise']**2 / 5)).astype('f8')))
E = lambda q, y: (y @ L) @ (q @ L).T - .5 * ((q @ L)**2).sum(1)
enc_w, enc_t = E(d['P'][w], d['Y'][held]), E(d['P'][held], d['Y'][held])[np.arange(len(held)), np.arange(len(held))]
half = lambda S: np.linalg.cholesky(np.linalg.inv(S))
cov = lambda r: .7 * (r.T @ r / len(r)) + .3 * np.diag((r**2).mean(0))
prior = half(cov(G[tr] - G[tr].mean(0)))


def dec(o, te):
    A = half(cov(o - G[tr]))
    n = lambda q: -.5 * ((((q - G[tr].mean(0)) @ prior)**2).sum(1))
    a = te @ A
    b = G @ A
    l = a @ b[w].T - .5 * (b[w]**2).sum(1) - .5 * (a**2).sum(1)[:, None] - n(G[w])
    return l, -.5 * ((a - b[held])**2).sum(1) - n(G[held])


maps = f[:, :1024 + 1024]                                              # contour energy, two finer scales
maps = maps / np.linalg.norm(maps, axis=1, keepdims=True)
S = maps[held] @ maps[w].T
tune = np.arange(len(held)) % 4 == 0


def judge(l, lt, t):
    q = (l + lp) / t
    mx = q.max(1, keepdims=True)
    e = np.exp(q - mx)
    rank = np.log2(np.exp((lt / t)[:, None] - mx)[:, 0] / (e.sum(1) + np.exp((lt / t)[:, None] - mx)[:, 0]))
    return rank, (e * S).sum(1) / e.sum(1)


base = {t: judge(enc_w, enc_t, t) for t in (temp * .7, temp, temp * 1.4)}
for t, (r, s) in base.items():
    print(f'{m} response model alone, temperature {t:.2f}: tuning rank {r[tune].mean():.2f} sim {s[tune].mean():.4f} | rest rank {r[~tune].mean():.2f} sim {s[~tune].mean():.4f}')
r0, s0 = base[temp]
for name, (o, te) in res.items():
    lw, lt = dec(o, te)
    for a in (.05, .1, .2, .3, .5):
        for t in (temp, temp * 1.2):
            r, s = judge(enc_w + a * temp * lw, enc_t + a * temp * lt, t)
            z = lambda x, k: f'{x[k].mean():+.4f} +- {x[k].std() / k.sum()**.5:.4f}'
            print(f'{m} + {name} x {a}, temperature {t:.2f}: tuning rank {z(r - r0, tune)} sim {z(s - s0, tune)} | rest rank {z(r - r0, ~tune)} sim {z(s - s0, ~tune)}', flush=True)
print(f'{time.time() - t0:.0f}s')
