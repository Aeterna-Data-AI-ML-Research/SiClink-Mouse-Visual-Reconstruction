"""EXP262: the extra evidence for the 300 real shapes of a mouse against all practice images of poolx.npz, on this computer only (test recordings are never uploaded). Nothing is learned from the test recordings.
 a x regression (regev.py, fair; trained on the measured averages of all training characters) + b x matching networks (clipfull.py, fair)
writes /tmp/siclink260/evreal_{out}_{mouse}.npy [300, images], used by mbr.py test=1 evfile=out
self=1: a check instead: 100 training characters with their 5 repeats take the place of the real shapes (each network only for its left-out fifth); prints how far ahead the true image is
usage: realev.py mouse [reg=.1] [net=.7] [out=n] [nets=n2] [self=0] [pool=poolx] [enc=_GX]"""
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
import regev
from dec import T, data
m, t0 = sys.argv[1], time.time()
arg = dict(a.split('=') for a in sys.argv[2:])
ra, nb, out, SELF = float(arg.get('reg', .1)), float(arg.get('net', .7)), arg.get('out', 'n'), int(arg.get('self', 0))
dev = 'cuda' if torch.cuda.is_available() else 'mps'
p = np.load(T / f"{arg.get('pool', 'poolx')}.npz")
img, kind = p['images'], p['kind']
c = torch.load(f'/tmp/siclink262/clipfull_{arg.get("nets", "n2")}_{m}.pt', map_location='cpu', weights_only=False)
d = data(m, 6, arg.get('enc', '_GX'), 300, .5, None, 'oofg')
f6 = np.load(T / f'f_{m}_6.npz')
N = 2748
W = c['W'].numpy()
prep = lambda y: ((torch.as_tensor(y.astype('f4') @ W) @ c['V'] - c['c0']) / c['sy']).float()
Ytr = prep(f6['tr'].mean(1))
own = np.random.default_rng(5).choice(N, 100, replace=False)
Yq = Ytr[own] if SELF else prep(f6['te'].mean(1))
act = torch.nn.functional.gelu
side = lambda s, k, x: x @ s[f'{k}.lin.weight'].T + s[f'{k}.lin.bias'] + act(x @ s[f'{k}.net.1.weight'].T + s[f'{k}.net.1.bias']) @ s[f'{k}.net.4.weight'].T + s[f'{k}.net.4.bias']
nets = []
for i, s in enumerate(c['nets']):
    s = {k: v.to(dev) for k, v in s.items()}
    fold = c['folds'][i // 5]
    b = np.flatnonzero(fold == i % 5)
    yt, yq = (F.normalize(side(s, 'y', y.to(dev)), dim=1) * s['t'].exp() for y in (Ytr[b], Yq))
    nets.append((s, yt, yq, np.log(len(b)), torch.as_tensor(fold[own] == i % 5, device=dev)))
mu, U = c['mu'].to(dev), c['U'].to(dev)
# pass 1: basis of the regression, as in regev.py: training characters and every 7th practice image
w = np.flatnonzero(kind <= 7)
some = np.r_[np.arange(N), w[w >= N][::7]]
n, s1, s2 = 0, 0, 0
for i in range(0, len(some), 2048):
    x = regev.features(img[some[i:i + 2048]], dev) - mu
    n, s1, s2 = n + len(x), s1 + x.sum(0).cpu().double(), s2 + (x.T @ x).cpu().double()
cov = s2 / n - torch.outer(s1 / n, s1 / n)
B = torch.linalg.eigh(cov)[1].flip(1)[:, :300].float().to(dev)
print(f'{m}: basis {time.time() - t0:.0f}s', flush=True)
NI = len(img)
Gr, L = np.zeros((NI, 300), 'f4'), np.zeros((len(Yq), NI), 'f4')
with torch.no_grad():
    for i in range(0, len(img), 2048):
        x = regev.features(img[i:i + 2048], dev) - mu
        Gr[i:i + 2048] = (x @ B).cpu().numpy()
        g = (x @ U) / c['sx'] * 2
        q, hits = 0, 0
        for s, yt, yq, ln, mine in nets:
            e = F.normalize(side(s, 'x', g), dim=1).T
            l = nb * (yq @ e) - (torch.logsumexp(nb * (yt @ e), 0) - ln)
            if SELF:
                q, hits = q + l * mine[:, None], hits + mine.float()[:, None]
            else:
                q, hits = q + l, hits + 1
        L[:, i:i + 2048] = (q / hits).cpu().numpy()
del img, p, nets
if dev == 'mps':
    torch.mps.empty_cache()
print(f'{m}: networks done {time.time() - t0:.0f}s', flush=True)
tr = np.setdiff1d(np.arange(N), own if SELF else np.zeros(0, int))
R = regev.evidence(d['Y'], tr, d['Y'][own] if SELF else d['Q'], torch.as_tensor(Gr), np.arange(NI), 'curved', a=ra).numpy() if ra else 0 * L
for nm, v in (('networks', L), ('regression', R), ('both', L + R)):
    lse = np.log(np.exp(v[:, w] - v[:, w].max(1, keepdims=True)).mean(1)) + v[:, w].max(1)
    s = f'{m} {nm}: mean {v[:, w].mean():.2f}, spread {v[:, w].std(1).mean():.2f}, log mean exp over the practice images {lse.mean():+.2f}'
    if SELF:
        t = v[np.arange(len(own)), own]
        s += f'; true image {t.mean():+.2f}, ahead of the mean practice image by {(t - lse).mean():+.2f} nats, share of practice images above the true one {(v[:, w] > t[:, None]).mean():.4f}'
    print(s)
if not SELF:
    assert np.isfinite(L + R).all()
    np.save(T / f'evreal_{out}_{m}.npy', L + R)
print(f'{time.time() - t0:.0f}s')
