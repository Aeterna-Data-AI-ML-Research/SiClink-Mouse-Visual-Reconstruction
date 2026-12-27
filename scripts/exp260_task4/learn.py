"""EXP260: the error model learned for its purpose. So far: Gaussian errors measured on characters the vision model never saw, and a temperature because the result is too sure of itself. Here the matrix H of the model error, a weight for
every direction and the temperature are improved by gradient so that the TRUE image gets the most belief among 1 + 20,000 images (cross entropy). Positives: the 2,404 characters that are not scored, each predicted by a model that never saw it;
the other images are font and recombined ones, predicted by the same model. Number of steps by cross-validation over the parts. The noise of the trials stays apart, so the result can be used for 20 repeats.
usage: learn.py mouse [steps=240] [neg=20000] [lr=.003] -> learned_{mouse}.npz (H, scale of the directions, temperature)"""
import sys, time
import numpy as np
import torch
from torch.nn import functional as F
from dec import T, data
from resp import make
m, t0, dev, M = sys.argv[1], time.time(), 'cuda', 300
arg = dict(a.split('=') for a in sys.argv[2:])
steps, neg, lr = int(arg.get('steps', 240)), int(arg.get('neg', 20000)), float(arg.get('lr', .003))
d = data(m, 6, '_U', M, .5, None, 'oofu')
g = lambda x: torch.as_tensor(np.asarray(x, 'f4'), device=dev)
lin, off, noise, H0 = g(d['lin']), g(d['off']), g(d['noise']), g(d['H'])
o, p = np.load(T / f'oofu_{m}.npz'), np.load(T / 'poolo.npz')
rng = np.random.default_rng(3)
k = p['kind']
cand = np.sort(rng.choice(np.flatnonzero((k == 1) | (k == 2)), neg, replace=False))
img = p['images'][cand]
f = T / f'neg_{m}_{neg}.npz'
if f.exists():
    Xn = g(np.load(f)['x'])
else:
    Xn = []
    for q in range(1, 8):
        pr = make([f'r{q}'], q)
        with torch.no_grad():
            Xn.append(torch.cat([pr(img[i:i + 512])[m] @ lin + off for i in range(0, neg, 512)]))
    Xn = torch.stack(Xn)
    np.savez(f, x=Xn.cpu().numpy().astype('f4'))
print(f'{m} predictions ready | {time.time() - t0:.0f}s', flush=True)
parts = np.array_split(np.random.default_rng(9).permutation(2748), 8)
Xp = [g(o['pred'][np.searchsorted(o['ids'], q)].astype('f4')) @ lin + off for q in parts[1:]]
Yp = [g(d['Y'][q]) for q in parts[1:]]


def inv(H, rep):
    return torch.cholesky_inverse(torch.linalg.cholesky(H @ H.T + torch.diag(noise**2 / rep)))


def loss(w, q, rep=5):
    H, s, lt = w
    S = inv(H, rep)
    a, b = Xp[q] * s, Xn[q] * s
    f_ = lambda x: (x @ S * x).sum(1) / 2
    y = Yp[q] @ S
    l = torch.cat([((y * a).sum(1) - f_(a))[:, None], y @ b.T - f_(b)], 1) * torch.exp(-lt)
    return F.cross_entropy(l, torch.zeros(len(l), dtype=torch.long, device=dev))


def fit(tr, va, n):
    w = [H0.clone().requires_grad_(True), torch.ones(M, device=dev, requires_grad=True), torch.tensor(.7, device=dev, requires_grad=True)]
    opt = torch.optim.Adam([dict(params=[w[0]], lr=lr), dict(params=[w[1]], lr=lr), dict(params=[w[2]], lr=.03)])
    log = []
    for i in range(n + 1):
        if va and i % 20 == 0:
            with torch.no_grad():
                log.append(np.mean([float(loss(w, q)) for q in va]))
        if i == n:
            break
        opt.zero_grad()
        sum(loss(w, q) for q in tr).div(len(tr)).backward()
        opt.step()
    return [x.detach() for x in w], log


def base(q):
    with torch.no_grad():
        return min((np.mean([float(loss([H0, torch.ones(M, device=dev), torch.tensor(np.log(t), device=dev).float()], i)) for i in q]), t) for t in (1, 1.25, 1.5, 2, 2.5, 3, 4))


b = base(range(7))
print(f'{m} measured errors, best temperature {b[1]}: cross entropy {b[0]:.3f} nats | {time.time() - t0:.0f}s', flush=True)
L = np.mean([fit([q for q in range(7) if q not in va], va, steps)[1] for va in ([0, 1], [2, 3], [4, 5, 6])], 0)
n = 20 * int(np.argmin(L))
print(f'{m} learned, parts left out, every 20 steps: {np.round(L, 3).tolist()} -> {n} steps, gain {b[0] - L.min():+.3f} nats | {time.time() - t0:.0f}s', flush=True)
w, _ = fit(list(range(7)), [], n)
np.savez(T / f'learned_{m}.npz', H=w[0].cpu().numpy(), scale=w[1].cpu().numpy(), temp=float(torch.exp(w[2])), steps=n)
# the check characters, with the averaged model
P = g(d['P'])
use = np.array([1, 1, 1, .5, 0, 0, 0, 0, 0, 0])[k]
use[d['held']] = 0
i = np.flatnonzero(use > 0)
lp = g(np.log(use[i]))
bi = torch.as_tensor((p['images'] >= 128), device=dev).view(len(k), -1)
Yh, Xh, X = g(d['Y'][d['held']]), P[d['held']], P[i]
tr_ = bi[d['held']].float()


def check(w):
    H, s, lt = w
    S = inv(H, 5)
    f_ = lambda x: (x @ S * x).sum(1) / 2
    y = Yh @ S
    l = torch.cat([((y * (Xh * s)).sum(1) - f_(Xh * s))[:, None], y @ (X * s).T - f_(X * s) + lp], 1) * torch.exp(-lt)
    c = float(F.cross_entropy(l, torch.zeros(len(l), dtype=torch.long, device=dev)))
    q = torch.softmax(l[:, 1:], 1)
    s_ = bi[i[l[:, 1:].argmax(1).cpu().numpy()]].float()
    iou = lambda a: ((a * tr_).sum(1) / (a + tr_ - a * tr_).sum(1)).mean()
    top = torch.multinomial(q, 64, replacement=True)
    ex = torch.stack([iou(bi[torch.as_tensor(i, device=dev)[top[:, j]]].float()) for j in range(64)]).mean()
    return f'cross entropy {c:.3f}, overlap of the best image {float(iou(s_)):.4f}, of samples {float(ex):.4f}'


with torch.no_grad():
    for name, w_ in ((f'measured errors at {b[1]}', [H0, torch.ones(M, device=dev), torch.tensor(np.log(b[1]), device=dev).float()]), ('learned', w)):
        print(f'{m} check characters, {name}: {check(w_)} | {time.time() - t0:.0f}s', flush=True)
