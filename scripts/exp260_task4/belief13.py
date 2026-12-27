"""EXP262: mixtures of evidence, judged by the stand-in of belief12.py (cos, iou) and by rank, every mixture at its own best temperature.
Sources: response model (E), regression (regev.py, P300-contour-150-curved), matching networks (clip6.py, ev_{tag}; several tags joined by + are averaged)
usage: belief13.py mouse ev=c0,c0+c1 [parts=8] [reg=0,.1,.2] [ws=0,.3,.5,.7] [M=300] [shr=.5]"""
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
REC, REP = int(arg.get('rec', 6)), int(arg.get('rep', 5))      # rec=7 rep=16: recordings 1-4 as one, everything learned from 4 repeats, applied to 16 (rep16.py)
KP, EV = int(arg.get('parts', 8)), [x for x in arg.get('ev', '').split(',') if x]
REG, WS = [float(x) for x in arg.get('reg', '0,.1,.2').split(',')], [float(x) for x in arg.get('ws', '0,.3,.5,.7').split(',')]
MS, SHR = [int(x) for x in arg.get('M', '300').split(',')], [float(x) for x in arg.get('shr', '.5').split(',')]
p = np.load(T / 'pool.npz')
img, kind = p['images'], p['kind']
f = regev.features(img, dev)
g = lambda x: torch.as_tensor(np.asarray(x, 'f8'), device=dev)
SC = {1: 1., 2: 1., 4: 1.}


@torch.no_grad()
def energy(x, sh=(0, 0)):
    x = torch.as_tensor(x.astype('f4') / 255, device=dev)
    if sh != (0, 0):
        x = torch.roll(x, sh, (1, 2))
    v = []
    for s in (1, 2, 4):
        e = fields(F.pad(x, (8,) * 4), s).square()[..., 8:72, 8:72].reshape(-1, 1, 64, 64)
        v.append(F.avg_pool2d(filt(e, 2), 2).clamp_min(0).reshape(len(x), -1) / SC[s])
    return torch.cat(v, 1)


with torch.no_grad():
    e0 = energy(img[:512])
    n3 = e0.shape[1] // 3
    SC = {s: float(e0[:, i * n3:(i + 1) * n3].sum(1).mean()) for i, s in enumerate((1, 2, 4))}
    EM = torch.cat([energy(img[i:i + 1024]).half() for i in range(0, len(img), 1024)])
SH = [(a, b) for a in (-2, -1, 0, 1, 2) for b in (-2, -1, 0, 1, 2)]
rows, t1 = {}, 2.5 if m == 'mice1' else 1.5
RS = tuple(float(x) for x in arg.get('rs', '.45,.6,.8,1,1.3,1.7').split(','))


def judge(name, l, lt, TR, wt):
    a = torch.cat([l, lt[:, None]], 1)
    rk = (lt - torch.logsumexp(a, 1)) / np.log(2)
    q = torch.softmax(l, 1).float()
    z = torch.zeros(len(q), EM.shape[1], device=dev)
    for i in range(0, len(wt), 8192):
        z += q[:, i:i + 8192] @ EM[wt[i:i + 8192]].float()
    iou = torch.stack([torch.minimum(z, t).sum(1) / torch.maximum(z, t).sum(1) for t in TR]).amax(0)
    r = F.normalize(z.sqrt(), dim=1)
    co = torch.stack([(r * F.normalize(t.sqrt(), dim=1)).sum(1) for t in TR]).amax(0)
    rows.setdefault(name, []).append(torch.stack([rk.float(), 100 * co, 100 * iou]).cpu().numpy())


for k in range(KP):
    first = True
    for M in MS:
        for shr in SHR:
            d = data(m, REC, f'_E{k}' if REC == 6 else '_Z', M, shr, None, 'oofE' if REC == 6 else 'oofz')
            held = d['held']
            YH = d['one'][held][:, :REP].mean(1)
            if first:
                use = np.array([1, 1, 1, .5, 0, 0, 0, 0, 0, 0])[kind]
                use[held] = 0
                use[np.load(T / f'bad{k}.npy')] = 0
                w = np.flatnonzero(use > 0)
                wt, lp, tr = torch.as_tensor(w, device=dev), g(np.log(use[w])), np.setdiff1d(np.arange(2748), held)
                ww, n = np.r_[w, held], len(held)
                i = torch.arange(n, device=dev)
                TR = torch.stack([energy(img[held], s) for s in SH])
                raw = regev.evidence(d['Y'] if REC == 6 else d['one'][:, :int(arg.get('regrep', 4))].mean(1), tr, YH, f, ww, 'curved', a=1., raw=True) if max(REG) > 0 else None
                K = {a: regev.fair_(raw, a) if a else 0 for a in REG}
                C = {}
                for tag in EV:
                    zs = [np.load(T / f'ev_{u}_{m}_{k}.npz') for u in tag.split('+')]
                    for z in zs:
                        assert (z['w'] == w).all() and (z['held'] == held).all()
                    q0 = sum(g(z['q']) for z in zs) / len(zs)
                    fa = sum(g(z['fair']) for z in zs) / len(zs)
                    C[tag] = (q0, fa, zs[0]['AS'])
                first = False
            A = torch.linalg.cholesky(torch.linalg.inv(g(d['H'] @ d['H'].T + np.diag(d['noise']**2 / REP))))
            x, y, h = g(d['P'][w]) @ A, g(YH) @ A, g(d['P'][held]) @ A
            e = torch.cat([y @ x.T - .5 * (x**2).sum(1), ((y * h).sum(1) - .5 * (h**2).sum(1))[:, None]], 1)        # last column: the true image
            for tag in EV or ['']:
                for b in WS if tag else [0.]:
                    for a in REG:
                        q = torch.zeros(n, len(ww), device=dev, dtype=torch.float64)
                        if a:
                            q = q + K[a]
                        if b:
                            q0, fa, AS = C[tag]
                            j = int(np.argmin(np.abs(AS - b)))
                            q = q + float(AS[j]) * q0 - fa[j]
                        for r in RS:
                            judge(f'M {M} shr {shr} reg {a} {tag if b else "-"} x {b}|{r}', e[:, :-1] / t1 / r + lp + q[:, :len(w)], e[:, -1] / t1 / r + q[i, len(w) + i], TR, wt) if not (b == 0 and tag != (EV or [''])[0]) else None
    print(f'{m} part {k} {time.time() - t0:.0f}s', flush=True)
R = {k: np.concatenate(v, 1) for k, v in rows.items()}
if 'all' in arg:                                                       # every weight at every temperature
    for k, v in R.items():
        print(f'ALL {m} {k:46s} rank {v[0].mean():.2f} cos {v[1].mean():.3f} iou {v[2].mean():.2f}')
best = {}
for k, v in R.items():
    q, t = k.split('|')
    for c in range(3):
        if (q, c) not in best or v[c].mean() > best[q, c][1].mean():
            best[q, c] = (t, v[c])
names = list(dict.fromkeys(k.split('|')[0] for k in R))
b0 = names[0]
for q in sorted(names, key=lambda q: -best[q, 1][1].mean()):
    s = f'{m} {q:46s}'
    for c, nm in enumerate(('rank', 'cos', 'iou')):
        t, v = best[q, c]
        e = v - best[b0, c][1]
        s += f' | {nm} {v.mean():.2f} ({e.mean():+.3f} +- {e.std() / len(e)**.5:.3f}, temperature x {t})'
    print(s)
print(f'{len(best[b0, 0][1])} characters {time.time() - t0:.0f}s; compared with: {b0}')
