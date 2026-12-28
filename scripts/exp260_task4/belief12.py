"""EXP262: a quick measure for ideas about the belief that behaves like the official score of the finished drawing (rank and similarity of belief8-11 prefer beliefs that are too sharp).
Proxy: the best drawing for a belief is close to the believed mean of the contour energy maps (4 directions, scales 1, 2, 4). iou = sum min / sum max of that mean and the true character's map; cos = their cosine; both after the best of 25 shifts of the truth.
 Checked against known drawing results: best temperatures about 2.5 (mouse 1) and 1.5 (mouse 2) at 5 repeats; the evidence of regev.py with weight .2 / .4 at the same temperature gave 0 / -1.8 official points.
Ideas: temperature; extra evidence (regev, and clip6 when ev_*.npz exist) with weight and temperature; an error term for the fact that the true image is NOT in the practice set: covariance of the response differences between close practice images (c x Dnn)
usage: belief12.py mouse [parts=8] [ev=tag,tag]"""
import os
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
import regev
from dec import T, data
from ocfdiff import fields, filt
m, dev, t0 = sys.argv[1], 'cuda', time.time()
arg = dict(a.split('=') for a in sys.argv[2:])
KP, EV = int(arg.get('parts', 8)), [x for x in arg.get('ev', '').split(',') if x]
p = np.load(T / 'pool.npz')
img, kind = p['images'], p['kind']
f = regev.features(img, dev)
maps = F.normalize(f[:, :2048], dim=1)
g = lambda x: torch.as_tensor(np.asarray(x, 'f8'), device=dev)


@torch.no_grad()
def energy(x, sh=(0, 0)):
    """contour energy maps, pooled 2 x 2 -> [n, 3 * 4 * 32 * 32], every scale with equal weight"""
    x = torch.as_tensor(x.astype('f4') / 255, device=dev)
    if sh != (0, 0):
        x = torch.roll(x, sh, (1, 2))
    v = []
    for s in (1, 2, 4):
        e = fields(F.pad(x, (8,) * 4), s).square()[..., 8:72, 8:72].reshape(-1, 1, 64, 64)
        e = F.avg_pool2d(filt(e, 2), 2).clamp_min(0).reshape(len(x), -1)
        v.append(e / SC[s])
    return torch.cat(v, 1)


SC = {1: 1., 2: 1., 4: 1.}
with torch.no_grad():
    e0 = energy(img[:512])
    n3 = e0.shape[1] // 3
    SC = {s: float(e0[:, i * n3:(i + 1) * n3].sum(1).mean()) for i, s in enumerate((1, 2, 4))}
    EM = torch.cat([energy(img[i:i + 1024]).half() for i in range(0, len(img), 1024)])
print(f'maps {tuple(EM.shape)} {time.time() - t0:.0f}s', flush=True)
SH = [(a, b) for a in (-2, -1, 0, 1, 2) for b in (-2, -1, 0, 1, 2)]
rows = {}


def judge(name, l, TR, wt):
    """l [n, practice] log belief (any constant), TR [25, n, d] shifted true maps"""
    q = torch.softmax(l, 1).float()
    z = torch.zeros(len(q), EM.shape[1], device=dev)
    for i in range(0, len(wt), 8192):
        z += q[:, i:i + 8192] @ EM[wt[i:i + 8192]].float()
    # the scale of the drawing is free: a few tried for the iou
    best = torch.zeros(len(q), device=dev)
    for c in (.8, 1., 1.25):
        v = z * c
        best = torch.maximum(best, torch.stack([torch.minimum(v, t).sum(1) / torch.maximum(v, t).sum(1) for t in TR]).amax(0))
    # sharper drawings lose energy differently: root of the energies
    r = z.sqrt()
    co = torch.stack([(F.normalize(r, dim=1) * F.normalize(t.sqrt(), dim=1)).sum(1) for t in TR]).amax(0)
    rows.setdefault(name, []).append(torch.stack([100 * best, 100 * co]).cpu().numpy())


t1 = 2.5 if m == 'mice1' else 1.5
for k in range(KP):
    d = data(m, 6, f'_E{k}', 300, .5, None, 'oofE')
    held = d['held']
    use = np.array([1, 1, 1, .5, 0, 0, 0, 0, 0, 0])[kind]
    use[held] = 0
    use[np.load(T / f'bad{k}.npy')] = 0
    w = np.flatnonzero(use > 0)
    wt, lp, tr = torch.as_tensor(w, device=dev), g(np.log(use[w])), np.setdiff1d(np.arange(2748), held)
    TR = torch.stack([energy(img[held], s) for s in SH])
    Sg = g(d['H'] @ d['H'].T + np.diag(d['noise']**2 / 5))
    Pw, Yh = g(d['P'][w]), g(d['Y'][held])

    def enc(C):
        A = torch.linalg.cholesky(torch.linalg.inv(C))
        x = Pw @ A
        return (Yh @ A) @ x.T - .5 * (x**2).sum(1)
    e = enc(Sg)
    for r in (.4, .55, .75, 1., 1.35, 1.8, 2.4):
        judge(f'temperature x {r}', e / t1 / r + lp, TR, wt)
    # differences between close practice images: every 3rd image and its nearest neighbour among the others
    a = wt[::3]
    nn = []
    for i in range(0, len(a), 2048):
        s = maps[a[i:i + 2048]] @ maps[wt].T
        s[torch.arange(len(s), device=dev), torch.arange(i, i + len(s), device=dev) * 3] = -1
        nn.append(s.argmax(1))
    dd = Pw[::3] - Pw[torch.cat(nn)]
    Dn = dd.T @ dd / len(dd)
    if k == 0:
        print(f'{m}: spread between neighbours {float(Dn.diagonal().mean()):.3f}, errors {float(Sg.diagonal().mean()):.3f}, predictions {float(Pw.var(0).mean()):.3f}')
    for c in (.5, 1., 2.):
        e2 = enc(Sg + c * Dn)
        for r in (.55, .75, 1., 1.35):
            judge(f'neighbours x {c} temperature x {r}', e2 / t1 / r + lp, TR, wt)
    raw = regev.evidence(d['Y'], tr, d['Y'][held], f, w, 'curved', a=1., raw=True)
    for a_ in (.1, .2, .4):
        q = regev.fair_(raw, a_)
        for r in (1., 1.35, 1.8, 2.4):
            judge(f'regression x {a_} temperature x {r}', e / t1 / r + lp + q, TR, wt)
    for tag in EV:
        fn = T / f'ev_{tag}_{m}_{k}.npz'
        if os.path.exists(fn):
            z = np.load(fn)
            assert (z['w'] == w).all() and (z['held'] == held).all()
            for i, a_ in enumerate(z['AS']):
                q = g(z['q'][:, :len(w)] * a_) - g(z['fair'][i, :len(w)])
                for r in (1., 1.35, 1.8, 2.4):
                    judge(f'{tag} x {a_:.2f} temperature x {r}', e / t1 / r + lp + q, TR, wt)
    print(f'{m} part {k} {time.time() - t0:.0f}s', flush=True)
R = {k: np.concatenate(v, 1) for k, v in rows.items()}
b0 = R['temperature x 1.0']
np.savez_compressed(f'/workspace/siclink/out/belief12_{m}.npz', **{k.replace(' ', '_'): v.astype('f4') for k, v in R.items()})
for q, v in R.items():
    n = v.shape[1]
    e = v - b0[:, :n]
    print(f'{m} {q:42s} iou {v[0].mean():.2f} ({e[0].mean():+.2f} +- {e[0].std() / n**.5:.2f}) | cos {v[1].mean():.2f} ({e[1].mean():+.2f} +- {e[1].std() / n**.5:.2f})')
print(f'{b0.shape[1]} characters {time.time() - t0:.0f}s')
