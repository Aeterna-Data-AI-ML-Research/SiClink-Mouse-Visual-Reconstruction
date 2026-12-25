"""EXP259: a third opinion on which characters Task 1 shows. Gaussian-process regression from image features to the average response of a character, learned on the 2,748 training characters (about 19 trials
each) and the known Task 1 characters of the other folds (80 trials each), then compared with the average response of every Task 1 character (names from t1_order.npz).
Image features: embeddings of our NeuroCLIP seed 0 (never saw a Task 1 answer) and blurred pixels with edge directions. No outside answers.
writes third_{mouse}.npz: L [340, 1714], row c = the group that carries name c in t1_order.npz; rows 0-299 are scored by a fit without that character.       usage: t1third.py mouse"""
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp256_order_v2'))
from nce import OUT as O6
from bnet2 import places
P227 = R.parent / 'Untitled/runs/exp227_cleanroom_t1'
G, m, t0 = 2748, sys.argv[1], time.time()
say = lambda *a: print(*a, f'| {time.time()-t0:.0f}s', flush=True)
TW = ((0, 25), (25, 50), (50, 100), (100, 150), (150, 200), (200, 250))
top = np.load(R / 'runs/exp257_t1_clean/t1_order.npz')['top'][0 if m == 'mice1' else 4:][:4]
d = json.loads((P227 / 'pool.json').read_text())
C = len(d['sure'] + d['rare'])

# ---- average responses
S1, n1, S2, n2, W2, B2, dof = 0., np.zeros(G), 0., np.zeros(340), 0., 0., 0
for j in range(1, 6):
    e = np.load(O6 / f'ev_{m}_{j}.npz')
    lab, kind, U = e['label'], e['kind'], int(e['units'])
    if j < 5:
        i = np.where(kind == 0)[0]
        jobs = [(i, lab[i], 1)]
        i = np.where(kind == 1)[0]
        assert len(i) == 6800
        jobs.append((i, top[j - 1][lab[i]], 2))                    # name of the group
    else:
        i = np.where(kind == 3)[0]
        i = i[np.argsort(lab[i], kind='stable')]
        at = places(m, 5, '', s5={'mice1': '', 'mice2': '_q'}[m])
        p, g = np.where(at >= 0)
        jobs = [(i[at[p, g]], g, 1)]
    for i, g, what in jobs:
        t, u = e['t'][i], e['u'][i]
        r, c = np.where(t >= 0)
        ms = t[r, c] / 30.
        x = np.zeros((len(i), len(TW), U), 'f4')
        for w, (a, b) in enumerate(TW):
            s = (ms >= a) & (ms < b)
            x[:, w] = np.sqrt(np.bincount(r[s] * U + u[r[s], c[s]], minlength=len(i) * U).reshape(-1, U))
        x = x.reshape(len(i), -1)
        x = ((x - x.mean(0)) / x.std(0).clip(.05)).astype('f8')
        n = np.bincount(g, minlength=G if what == 1 else 340)
        s = np.zeros((len(n), x.shape[1]))
        np.add.at(s, g, x)
        W2 = W2 + x.T @ x - (s.T / n.clip(1)) @ s
        dof += len(i) - (n > 0).sum()
        if what == 1:
            S1, n1 = S1 + s, n1 + n
        else:
            S2, n2 = S2 + s, n2 + n
N = W2 / dof
ev, V = np.linalg.eigh(.95 * N + .05 * np.diag(np.diag(N)))
K = V / np.sqrt(ev)
Y1, Y2 = S1 / n1[:, None] @ K, S2 / n2[:, None] @ K                 # noise of one trial is white with variance 1 here
Y1, Y2 = Y1 - Y1.mean(0), Y2 - Y2[:300].mean(0)
say(f'{m}: averages of {n1.mean():.1f} and {n2.mean():.1f} trials, {Y1.shape[1]} numbers')

# ---- image features of the training characters and the candidates
DATA = R.parent / 'Untitled/data/official_dataset'
sys.path.insert(0, str(R / 'scripts/exp252_neuroclip_t3'))
from ocf_table import pix
x = np.concatenate([(np.asarray(pix).reshape(G, 64, 64) > .5).astype('f4'), (np.load(P227 / 'first.npy').reshape(C, 64, 64) >= 128).astype('f4')])
f = [gaussian_filter(x, (0, s, s))[:, 2::4, 2::4].reshape(len(x), -1) for s in (1.5, 3, 5)]
a = gaussian_filter(x, (0, 1, 1))
gy, gx = np.gradient(a, axis=(1, 2))
f += [gaussian_filter((gx * np.cos(th) + gy * np.sin(th))**2, (0, 4, 4))[:, 4::8, 4::8].reshape(len(x), -1) * 3 for th in np.arange(4) * np.pi / 4]
f = np.concatenate([(y - y[:G].mean(0)) / y[:G].std() / y.shape[1]**.5 for y in f], 1).astype('f8')
z = np.load(O6 / f't2_ad_{m}.npz')
b = z['V'].shape[1] // int(z['nz'])
zv = np.load(R / f'runs/exp255_t1_gallery/nc_{m}.npz')['zv'].mean(0)
v = np.concatenate([z['V'][:, 2 * b:3 * b], zv]).astype('f8')         # block 2: seed 0
v[:G] /= np.linalg.norm(v[:G], axis=1, keepdims=True)
v[G:] /= np.linalg.norm(v[G:], axis=1, keepdims=True)
say('embedding offset between training characters and candidates (0: same scale and centre)', round(float(np.linalg.norm(v[:G].mean(0) - v[G:].mean(0)) / v[:G].std(0).sum()**.5), 3))
v = (v - v[:G].mean(0)) / v[:G].std() / b**.5


def rbf(q, w):
    s = (q**2).sum(1)
    k = (s[:, None] + s - 2 * q @ q.T).clip(0)
    return np.exp(-k / (w * np.median(k[:G, :G])))


Kf, Kv = rbf(f, 1.), rbf(v, 1.)
al = np.arange(G)


def center(k):
    """remove the constant part, judged on the training characters"""
    r = k[:, :G].mean(1)
    return k - r[:, None] - r[None] + k[:G, :G].mean()


Kf, Kv = center(Kf), center(Kv)
sig = max(((Y1**2).sum(1) - Y1.shape[1] / n1).mean(), 1e-3)            # signal of a character over all numbers
fold = np.random.default_rng(3).permutation(G) % 6
best = None
for wv in (0., .3, .5, .7, 1.):
    k = wv * Kv / np.trace(Kv[:G, :G]) * G + (1 - wv) * Kf / np.trace(Kf[:G, :G]) * G
    for own in (.1, .3):                                              # part of a character's response that its image features do not explain
        for s in (.5, 1., 2.):
            T = k[:G, :G] * s * sig / Y1.shape[1]
            err = 0.
            for q in range(6):
                te, tr = fold == q, fold != q
                p = T[np.ix_(te, tr)] @ np.linalg.solve(T[np.ix_(tr, tr)] + np.diag(1 / n1[tr] + own * sig / Y1.shape[1]), Y1[tr])
                err += ((Y1[te] - p)**2).sum()
            if best is None or err < best[0]:
                best = err, wv, own, s
_, wv, own, s = best
say(f'kernel: embeddings {wv}, pixels {1-wv:.1f}, own part {own}, strength {s}; explains {1 - best[0] / (Y1**2).sum():.4f} of the spread of the averages (noise included)')
k = (wv * Kv / np.trace(Kv[:G, :G]) + (1 - wv) * Kf / np.trace(Kf[:G, :G])) * G * s * sig / Y1.shape[1]

# ---- Task 1: folds of the known 300; the 40 others are judged by a fit with all 300
F = np.r_[np.random.default_rng(5).permutation(300) % 10, np.full(40, 10)]
A = k[:G, :G] + np.diag(1 / n1 + own * sig / Y1.shape[1])
Pc = np.zeros((11, C, Y1.shape[1]))
for q in range(11):
    tr = np.flatnonzero((F != q) & (F < 10))
    ix = np.r_[al, G + tr]                                            # the known characters are candidates 0-299
    T = k[np.ix_(ix, ix)] + np.diag(np.r_[1 / n1, 1 / n2[tr]] + own * sig / Y1.shape[1])
    Pc[q] = k[np.ix_(G + np.arange(C), ix)] @ np.linalg.solve(T, np.r_[Y1, Y2[tr]])
say('predictions')
E = np.stack([Y2[c] - Pc[F[c], c] for c in range(300)])
ref = (Y2[:300]**2).sum()
print(f'   explained of the known Task 1 characters {1 - (E**2).sum() / ref:.3f} (noise share {Y2.shape[1] / n2[:300].mean() / ref * 300:.3f})')
L = np.zeros((340, C))
U_, s_, Vt = np.linalg.svd(Pc[10] - Pc[10].mean(0), full_matrices=False)
res = {}
for rank in (120, 200, 300):
    B = Vt[:rank].T
    for shr in (.1, .2, .35):
        for q in range(11):
            te, tr = np.flatnonzero(F == q), np.flatnonzero((F != q) & (F < 10))
            e = E[tr] @ B
            c = e.T @ e / len(tr)
            c = (1 - shr) * c + shr * np.eye(rank) * np.trace(c) / rank
            w = np.linalg.cholesky(np.linalg.inv(c))
            a_, b_ = Y2[te] @ B @ w, Pc[q] @ B @ w
            L[te] = -.5 * ((a_**2).sum(1)[:, None] + (b_**2).sum(1) - 2 * a_ @ b_.T)
        D = L[:300] - L[:300].max(1, keepdims=True)
        lp = max((np.mean(t * D[np.arange(300), np.arange(300)] - np.log(np.exp(t * D).sum(1))), t) for t in np.geomspace(.05, 2, 20))
        res[rank, shr] = lp[0], L.copy()
        print(f'   rank {rank}, shrink {shr}: known characters right among {C}: {(D.argmax(1) == np.arange(300)).mean():.3f}, log-prob {lp[0]:.3f} at scale {lp[1]:.2f}', flush=True)
r = max(res, key=lambda q: res[q][0])
np.savez(R / f'runs/exp257_t1_clean/third_{m}.npz', L=(res[r][1] - res[r][1].max(1, keepdims=True)).astype('f4'))
say('saved', r)
