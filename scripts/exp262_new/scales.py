"""EXP262: were the new Task 4 glyphs drawn at another SCALE, PLACE or stroke WEIGHT than the training pictures? Then the true character could be in the practice set and still not fit.
Light real characters (font and rare Unicode, ink .10 to .20, 16,000) in 17 versions: scale .80 to 1.10, shifted by 2 and 4 pixels, strokes thinner / thicker.
scales.py make                       -> /tmp/siclink260/poolsc.npz on the rented machine (2,748 training pictures first)
scales.py look mouse dir             A DIAGNOSIS on the Mac: evidence of every version, summed over the characters, for the 300 shapes together; control: check characters (drawn at scale 1) and the training characters' own versions."""
import sys
import numpy as np
from pathlib import Path
VERS = [('as the hosts', 1, 0, 0, 0)] + [(f'scale {s}', s, 0, 0, 0) for s in (.80, .85, .90, .95, 1.05, 1.10)] + [(f'moved {n}', 1, y, x, 0) for n, y, x in (('up 2', -2, 0), ('down 2', 2, 0), ('left 2', 0, -2), ('right 2', 0, 2), ('up 4', -4, 0), ('down 4', 4, 0), ('left 4', 0, -4), ('right 4', 0, 4))] + [('thinner', 1, 0, 0, -1), ('thicker', 1, 0, 0, 1)]
N = 2748
if sys.argv[1] == 'make':
    import torch
    from torch.nn import functional as F
    X = Path('/tmp/siclink260')
    z = np.load(X / 'poolxr.npz')
    k = z['kind']
    im = z['images']
    ink = np.array([(im[i:i + 20000] >= 128).mean((1, 2)) for i in []]) if False else np.concatenate([(im[i:i + 50000] >= 128).mean((1, 2)) for i in range(0, len(im), 50000)])
    rng = np.random.default_rng(6)
    a = np.flatnonzero((k <= 1) & (ink > .10) & (ink < .20))
    b = np.flatnonzero((k == 45) & (ink > .10) & (ink < .20))
    a, b = rng.permutation(a)[:8000], rng.permutation(b)[:8000]
    P = torch.as_tensor(im[np.r_[a, b]]).cuda().float()[:, None] / 255
    out = []
    for n, s, dy, dx, w in VERS:
        th = torch.tensor([[1 / s, 0, -dx / 32 / s], [0, 1 / s, -dy / 32 / s]]).float().cuda()
        Q = P
        if w:                                                                # stroke edge moved by about a third of a pixel on both sides
            f = F.interpolate(P, scale_factor=4, mode='bicubic', align_corners=False).clamp(0, 1)
            g = torch.arange(-6, 7).float().cuda(); g = torch.exp(-g**2 / 2 / 2.5**2); g = g / g.sum()
            f = F.conv2d(F.conv2d(f, g.view(1, 1, 1, -1), padding=(0, 6)), g.view(1, 1, -1, 1), padding=(6, 0))
            Q = F.avg_pool2d(((f - (.38 if w > 0 else .62)) * 6 + .5).clamp(0, 1), 4)
        elif s != 1 or dy or dx:
            r = 3
            G = F.affine_grid(th[None].expand(len(P), 2, 3), (len(P), 1, 64 * r, 64 * r), align_corners=False)
            Q = torch.cat([F.avg_pool2d(F.grid_sample(P[i:i + 2000], G[i:i + 2000], mode='bicubic', align_corners=False), r) for i in range(0, len(P), 2000)])
        out.append((Q[:, 0].clamp(0, 1) * 255).round().byte().cpu().numpy())
        print(n, 'ink', round(float((out[-1] >= 128).mean()), 3), flush=True)
    np.savez(X / 'poolsc.npz', images=np.concatenate([im[:N]] + out), src=np.r_[a, b])
    sys.exit()
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
m, D = sys.argv[2], Path(sys.argv[3])
d = data(m, 6, '_famb', 300, .5, None, 'oofu')
noise, H, Q, Y, held, P = d['noise'], d['H'], d['Q'], d['Y'], d['held'], d['P']
C = np.load(D / f'scP_{m}.npy').astype('f4')
n = len(C) // len(VERS)
assert n * len(VERS) == len(C)
rng = np.random.default_rng(1)
f = np.load(T / f'f_{m}_6.npz')
Z = (f['te'].astype('f4').reshape(-1, f['te'].shape[2]) @ d['lin']).reshape(300, 20, -1) + d['off']


def ev(q, K, temp):
    A = np.linalg.inv(H @ H.T + np.diag(noise**2 / K)).astype('f4')
    XA = C @ A
    h = .5 * (XA * C).sum(1)
    out = []
    for i in range(0, len(q), 100):
        e = ((q[i:i + 100].astype('f4') @ XA.T - h) / temp).reshape(-1, len(VERS), n)
        a = e.max(2, keepdims=True)
        out.append(a[..., 0] + np.log(np.exp(e - a).mean(2)))
    return np.concatenate(out)


for temp in (1., 3.):
    r20, r5, c5 = ev(Q, 20, temp), ev(np.stack([Z[i, rng.choice(20, 5, replace=False)].mean(0) for i in range(300)]), 5, temp), ev(Y[held], 5, temp)
    Mx = lambda e: (e - e[:, :1])
    print(f'{m}, temperature {temp}: evidence of a version minus that of "as the hosts", nats per shape (+- error); share of shapes that like the version best')
    for j, v in enumerate(VERS):
        s = lambda e: f'{Mx(e)[:, j].mean():+6.2f} +- {Mx(e)[:, j].std() / len(e)**.5:.2f} {np.mean(e.argmax(1) == j):4.0%}'
        print(f'   {v[0]:14s} real, 20 repeats {s(r20)} | real, 5 repeats {s(r5)} | check characters, 5 repeats {s(c5)}')
