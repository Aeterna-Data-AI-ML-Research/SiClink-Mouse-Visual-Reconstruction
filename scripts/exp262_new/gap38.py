"""EXP262, milestone 3, a DIAGNOSIS only (nothing is fed back into a model or a drawing): why do the 300 real shapes score about 32 when the check characters (5 repeats) give 38 / 30.5?
Fair comparison: the real shapes with 5 random repeats of their 20 against the 343 check characters with their 5 training repeats, same models (_AB, errors oofu), same practice images.
Per shape: error at the best practice image, size of the response, certainty and entropy of the belief, overlap of the believed images with each other (what the drawing can hope for), kind of the best image;
and agreement of two halves of the repeats: does the belief from one half also like what the other half likes?      usage: gap38.py mouse temperature"""
import sys
import numpy as np
sys.path.insert(0, '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp260_task4')
from dec import T, data
m, t, M = sys.argv[1], float(sys.argv[2]), 300
rng = np.random.default_rng(0)
d = data(m, 6, '_AB', M, .5, None, 'oofu')
p = np.load(T / 'pool.npz')
f, e = np.load(T / f'f_{m}_6.npz'), np.load(T / f'e_{m}_6_AB.npz')
use = np.array([1, 1, 1, .5, 0, 0, 0, 0, 0, 0])[p['kind']]
use[d['held']] = 0
w = np.flatnonzero(use > 0)
kind, img = p['kind'][w], (p['images'][w] >= 128).reshape(len(w), -1).astype('f4')
ink = img.sum(1)
lp = np.log(use[w]).astype('f4')
# single trials of the real shapes in the same coordinates: Q is linear in the average, so the map is recovered from the training trials
W = e['W']
P0 = e['pred'].astype('f4') @ W
c = P0[:2748].mean(0)
ev, V = np.linalg.eigh(np.cov((P0[::3] - c).T))
V = V[:, ::-1][:, :M]
one = lambda x: (x @ W - c) @ V
assert np.abs(one(f['te'].mean(1)) - d['Q']).max() < 1e-2
te, tr = one(f['te'].astype('f4')), d['one'][d['held']]


def whiten(rep):
    L = np.linalg.cholesky(np.linalg.inv((d['H'] @ d['H'].T + np.diag(d['noise']**2 / rep)).astype('f8'))).astype('f4')
    X = d['P'][w] @ L
    return L, X, .5 * (X**2).sum(1)


L5, X5, n5 = whiten(5)
L2, X2, n2 = whiten(2)


def look(name, trials):
    y = trials[:, :5].mean(1) @ L5
    l = y @ X5.T - n5
    r = ((y**2).sum(1) - 2 * l.max(1)) / M
    q = (l + lp) / t
    q = np.exp(q - q.max(1, keepdims=True))
    q /= q.sum(1, keepdims=True)
    top = q.argmax(1)
    ent = -(q * np.log2(q.clip(1e-12))).sum(1)
    # overlap of two images drawn from the belief
    s = np.stack([[rng.choice(len(w), 24, p=v / v.sum())] for v in q.astype('f8')])[:, 0]
    ov = []
    for a in s:
        z = img[a]
        i = z @ z.T
        o = i / (z.sum(1)[:, None] + z.sum(1)[None] - i)
        ov.append(o[np.triu_indices(24, 1)].mean())
    # halves: evidence of repeats 3-4 for the images that repeats 1-2 believe in, against the average practice image, in nats
    a, b = trials[:, :2].mean(1) @ L2, trials[:, 2:4].mean(1) @ L2
    la, lb = a @ X2.T - n2, b @ X2.T - n2
    qa = np.exp((la + lp) / t - ((la + lp) / t).max(1, keepdims=True))
    qa /= qa.sum(1, keepdims=True)
    gain = (qa * lb).sum(1) - lb[:, ::50].mean(1)
    k = np.bincount(kind[top], minlength=4)[:4] / len(top)
    print(f'{m} {name:28s} error at best image {r.mean():.3f} +- {r.std() / len(r)**.5:.3f} | size of response {(y**2).sum(1).mean() / M:.2f} | top belief {q.max(1).mean():.3f} | entropy {ent.mean():.2f} bits | overlap within the belief '
          f'{np.mean(ov):.3f} +- {np.std(ov) / len(ov)**.5:.3f} | halves agree by {gain.mean():.2f} +- {gain.std() / len(gain)**.5:.2f} nats | ink of the best image {ink[top].mean() / 4096:.3f} | known, font, recombined, strokes {k.round(2)}', flush=True)
    return r


look('check characters', tr)
for s in range(3):
    o = np.stack([rng.permutation(20)[:5] for _ in range(len(te))])
    look(f'real shapes, draw {s + 1}', te[np.arange(len(te))[:, None], o])
for g in (2, 3):
    v = rng.choice(np.flatnonzero(kind == g), 300, replace=False)
    x = d['P'][w[v]][:, None] + (rng.normal(size=(300, 1, M)) @ d['H'].T) + rng.normal(size=(300, 5, M)) * d['noise']
    look(f"simulated {'known font recombined strokes'.split()[g]} (own image in)", x.astype('f4'))
