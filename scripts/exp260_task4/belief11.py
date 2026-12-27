"""EXP262: which regression from responses to images gives the best extra evidence? All variants with the fair correction (every image loses log mean exp over the responses to the training characters, see regev.py), all characters.
Response side: P300 = the 300 directions of the response model, S300 = 300 directions of the repeatable response itself, all = every whitened direction
Image side: contour = contour energy at three scales and blurred ink (150 or 300 components), pixels = blurred pixels, model = the predictions of the response model (150 directions; the regression then learns the errors of that model)
Judged by log2 probability of the true character among the practice images (it is added to them) at the best temperature of each variant, against the response model alone at ITS best temperature; and by the similarity of the
believed images to the truth (true one not included).
usage: belief11.py mouse [parts=8] [only=name,name]"""
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
import regev
from dec import T, data
from ocfdiff import filt
m, dev, t0 = sys.argv[1], 'cuda', time.time()
arg = dict(a.split('=') for a in sys.argv[2:])
KP, only = int(arg.get('parts', 8)), arg.get('only', '')
p = np.load(T / 'pool.npz')
img, kind = p['images'], p['kind']
f = regev.features(img, dev)
maps = F.normalize(f[:, :2048], dim=1)
with torch.no_grad():
    px = torch.cat([F.avg_pool2d(filt(torch.as_tensor(img[i:i + 4096].astype('f4') / 255, device=dev)[:, None], 1.5), 2).flatten(1) for i in range(0, len(img), 4096)])
g = lambda x: torch.as_tensor(np.asarray(x, 'f8'), device=dev)
tr_all = np.load(T / f'f_{m}_6.npz')['tr'].astype('f4')
VAR = [('P300', 'contour', 150, 'curved'), ('P300', 'contour', 150, 'linear'), ('P300', 'contour', 300, 'curved'), ('S300', 'contour', 150, 'curved'), ('all', 'contour', 150, 'curved'), ('P300', 'pixels', 150, 'curved'),
       ('P300', 'model', 150, 'curved'), ('P300', 'model', 150, 'linear'), ('S300', 'model', 150, 'curved')]
if only:
    VAR = [v for v in VAR if '-'.join(map(str, v)) in only.split(',')]
TEMPS = np.geomspace(.6, 4, 9)
AS = (.1, .2, .4, .7)
rows = {}


def judge(name, l, lt, S):
    r = lt - torch.logsumexp(torch.cat([l, lt[:, None]], 1), 1)
    rows.setdefault(name, []).append(torch.stack([r / np.log(2), (torch.softmax(l, 1) * S).sum(1).double()]).cpu().numpy())


for k in range(KP):
    d = data(m, 6, f'_E{k}', 300, .5, None, 'oofE')
    held = d['held']
    use = np.array([1, 1, 1, .5, 0, 0, 0, 0, 0, 0])[kind]
    use[held] = 0
    use[np.load(T / f'bad{k}.npy')] = 0
    w = np.flatnonzero(use > 0)
    n, ww, tr = len(held), np.r_[w, held], np.setdiff1d(np.arange(2748), held)
    lp = g(np.log(use[w]))
    A = torch.linalg.cholesky(torch.linalg.inv(g(d['H'] @ d['H'].T + np.diag(d['noise']**2 / 5))))
    x, y, h = g(d['P'][w]) @ A, g(d['Y'][held]) @ A, g(d['P'][held]) @ A
    enc, enct = y @ x.T - .5 * (x**2).sum(1), (y * h).sum(1) - .5 * (h**2).sum(1)
    S = maps[torch.as_tensor(held, device=dev)] @ maps[torch.as_tensor(w, device=dev)].T
    i = torch.arange(n, device=dev)
    for t in TEMPS:
        judge(f'response model alone|{t:.2f}', enc / t + lp, enct / t, S)
    # response sides
    e = np.load(T / f'e_{m}_6_E{k}.npz')
    z = tr_all @ e['W']
    a, q = g(z.mean(1)), g(z[tr] - z[tr].mean((0, 1)))
    K = q.shape[1]
    C = (q.sum(1).T @ q.sum(1) - torch.einsum('nki,nkj->ij', q, q)) / (len(tr) * K * (K - 1))
    Vs = torch.linalg.eigh((C + C.T) / 2)[1].flip(1)[:, :300]
    R = dict(P300=d['Y'], S300=(a @ Vs).cpu().numpy(), all=a.cpu().numpy())
    # image side 'model': honest predictions for the training characters, predictions of the models without part k for the rest, in coordinates with equal errors
    o = np.load(T / f'oofE_{m}.npz')
    mod = g(d['P']) @ A
    I = dict(contour=f, pixels=px, model=mod.float())
    for v in VAR:
        l = regev.evidence(R[v[0]], tr, R[v[0]][held], I[v[1]], ww, v[3], C=v[2], a=1., fair=False, raw=True)
        nm = '-'.join(map(str, v))
        for a_ in AS:
            q = regev.fair_(l, a_)
            for t in TEMPS[1:8]:
                judge(f'+ {nm} x {a_}|{t:.2f}', enc / t + lp + q[:, :len(w)], enct / t + q[i, len(w) + i], S)
        del l, q
    print(f'{m} part {k} {time.time() - t0:.0f}s', flush=True)
R = {k: np.concatenate(v, 1) for k, v in rows.items()}
np.savez_compressed(f'/workspace/siclink/out/belief11_{m}.npz', **{k.replace(' ', '_').replace('|', '@'): v.astype('f4') for k, v in R.items()})
best = {}
for k, v in R.items():
    q, t = k.split('|')
    if q not in best or v[0].mean() > best[q][1][0].mean():
        best[q] = (t, v)
b0 = best['response model alone'][1]
for q, (t, v) in sorted(best.items(), key=lambda z: -z[1][1][0].mean()):
    e = v - b0
    print(f'{m} {q:42s} temperature {t}: rank {v[0].mean():.3f} ({e[0].mean():+.3f} +- {e[0].std() / len(e[0])**.5:.3f}) | sim {v[1].mean():.4f} ({e[1].mean():+.4f} +- {e[1].std() / len(e[1])**.5:.4f})')
print(f'{b0.shape[1]} characters {time.time() - t0:.0f}s')
