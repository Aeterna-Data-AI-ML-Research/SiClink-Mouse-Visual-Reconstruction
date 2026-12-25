"""EXP259: the third view of Task 1 (t1third.py) for Task 3. A linear-Gaussian score of one trial in one gap: trial = usual response of the character + linear effect of the neighbours and of the slow state + noise.
The usual response is a Gaussian-process estimate from the character's own trials and from pictures that look alike (embeddings of image models that never saw repeat 3, blurred pixels, edges).
Hyperparameters are chosen on repeat 3 of the known characters (templates from repeats 0-2). Hidden and Task 3 trials are never used.
usage: t3gp.py mouse gaps chain tag [hide=.2] [s5=]      writes argap_{tag}_{mouse}.npz in the format of arnet.py (first block = the score, the others 0)"""
import sys
import time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp256_order_v2'))
sys.path.insert(0, str(R / 'scripts/exp252_neuroclip_t3'))
from nce import OUT
from bnet2 import places
from ocf_table import pix
m, gaps, chain, tag = sys.argv[1:5]
opt = dict(hide='.2', s5='', near='6', far='30', cross='0')
opt.update(q.split('=') for q in sys.argv[5:])
HIDE, G, t0 = float(opt['hide']), 2748, time.time()
say = lambda *a: print(*a, f'| {time.time()-t0:.0f}s', flush=True)
TW = ((0, 25), (25, 50), (50, 100), (100, 150), (150, 200), (200, 250))
J = np.load(OUT / f'joint_{chain}.npz')
nxt = np.where(J['p'] > .5, J['j'], -1).astype(int)                       # [pass, character] -> next character
prv = np.full_like(nxt, -1)
for p in range(5):
    c = np.flatnonzero(nxt[p] >= 0)
    prv[p, nxt[p, c]] = c


def feat(e):
    t, u, U = e['t'], e['u'], int(e['units'])
    r, c = np.where(t >= 0)
    ms, un = t[r, c] / 30., u[r, c]
    x = np.zeros((len(t), len(TW), U), 'f4')
    for w, (a, b) in enumerate(TW):
        s = (ms >= a) & (ms < b)
        x[:, w] = np.sqrt(np.bincount(r[s] * U + un[s], minlength=len(t) * U).reshape(-1, U))
    x = x.reshape(len(t), -1)
    return (x - x.mean(0)) / x.std(0).clip(.05)


def steps(k):
    """[pass, character] -> character k places later (k < 0: earlier), -1 if unknown"""
    a = np.tile(np.arange(G), (5, 1))
    mp = nxt if k > 0 else prv
    for _ in range(abs(k)):
        a = np.where(a >= 0, np.take_along_axis(mp, a.clip(0), 1), -1)
    return a


NEAR, FAR = int(opt['near']), int(opt['far'])
ST = {k: steps(k) for k in range(-FAR, FAR + 1) if k}
S = []
for j in range(1, 5):
    e = np.load(OUT / f'ev_{m}_{j}.npz')
    X = feat({k: e[k] for k in e.files})
    at = places(m, j, chain, HIDE)                                       # row of the trial of character c in pass p, hidden ones are -1
    z = np.load(OUT / f'gaps_{gaps}_{m}_{j}.npz')
    kind, lab = e['kind'], e['label']
    h = np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[:len(z['gap']) - G])
    i0, i2 = np.flatnonzero(kind == 0), np.flatnonzero(kind == 2)
    i0 = i0[np.argsort(lab[i0], kind='stable')]
    full = np.r_[i0, i2]                                                 # rows as in places(): 4 * character + repeat, then Task 3
    q = np.r_[4 * G + np.arange(G), 4 * h + 3]                           # unknown trials: Task 3 first, hidden after (order of the gap lists)
    S.append(dict(X=X[full], at=at, gap=z['gap'].astype(int), q=q, h=h))
say(m, 'features')

# ---- known trials with their place
rows = []
for a, s in enumerate(S):
    p, c = np.where(s['at'] >= 0)
    rows.append(np.stack([np.full(len(p), a), p, c, s['at'][p, c]]))
rows = np.concatenate(rows, 1)
hid = [set((4 * s['h'] + 3).tolist()) for s in S]
assert not any(int(r) in hid[a] for a, r in zip(rows[0], rows[3])), 'a hidden trial is in the training set'
Y = np.concatenate([S[a]['X'][rows[3][rows[0] == a]] for a in range(4)]).astype('f4')
cha, rep = rows[2], rows[3] % 4
D = Y.shape[1]


def context(a, p, c, res):
    """neighbours of the places (p, c) in recording a: previous and next trial, mean residual of the near and the far neighbours. res: residual of every known trial by row, NaN if unknown"""
    s = S[a]
    out = []
    for k in (-1, 1):
        n = ST[k][p, c]
        r = np.where(n >= 0, s['at'][p, n.clip(0)], -1)
        out.append(np.where((r >= 0)[:, None], s['X'][r.clip(0)], 0))
        out.append(np.where((r >= 0)[:, None], res[r.clip(0)], 0))
    for lo, hi in ((1, NEAR), (NEAR + 1, FAR)):
        t, w = np.zeros((len(p), D), 'f4'), np.zeros(len(p), 'f4')
        for k in range(lo, hi + 1):
            for g in (-k, k):
                n = ST[g][p, c]
                r = np.where(n >= 0, s['at'][p, n.clip(0)], -1)
                ok = r >= 0
                t[ok] += res[r[ok]]
                w += ok
        out.append(t / np.sqrt(w + 1.)[:, None] / 2)
    return np.concatenate(out, 1)


# ---- picture kernel, as in t1third.py
x = (np.asarray(pix).reshape(G, 64, 64) > .5).astype('f4')
f = [gaussian_filter(x, (0, s, s))[:, 2::4, 2::4].reshape(G, -1) for s in (1.5, 3, 5)]
b_ = gaussian_filter(x, (0, 1, 1))
gy, gx = np.gradient(b_, axis=(1, 2))
f += [gaussian_filter((gx * np.cos(th) + gy * np.sin(th))**2, (0, 4, 4))[:, 4::8, 4::8].reshape(G, -1) * 3 for th in np.arange(4) * np.pi / 4]
f = np.concatenate([(y - y.mean(0)) / y.std() / y.shape[1]**.5 for y in f], 1).astype('f8')
z = np.load(OUT / f't2_ad_{m}.npz')
b = z['V'].shape[1] // int(z['nz'])
V = [z['V'][:, q * b:(q + 1) * b].astype('f8') for q in (1, 2)]            # the two image models that never saw repeat 3


def rbf(q):
    s = (q**2).sum(1)
    k = np.exp(-(s[:, None] + s - 2 * q @ q.T).clip(0) / np.median(s[:, None] + s - 2 * q @ q.T))
    r = k.mean(1)
    k = k - r[:, None] - r[None] + k.mean()
    return k / np.trace(k) * G


Kf, Kv = rbf(f), sum(rbf((v - v.mean(0)) / v.std()) for v in V) / 2
if int(opt['cross']):                                                     # responses predicted by CrossMouse (crosspred.py, trained on repeats 0-2 only); weights from tmplab.py
    cp = np.load(R / 'runs/exp259_overnight/crosspred.npz')
    cp = [cp[f'{m}_{q}'].astype('f8') for q in '01']
    Kv = (Kv + sum(rbf((v - v.mean(0)) / v.std()) for v in cp) / 2) / 2


def template(res, use, wv, own, s, noise, sig):
    """posterior mean of every character's usual response in whitened axes; res: trials [n, D], use: mask"""
    n = np.bincount(cha[use], minlength=G)
    A = np.zeros((G, res.shape[1]))
    np.add.at(A, cha[use], res[use])
    A /= n.clip(1)[:, None]
    T = ((wv * Kv + (1 - wv) * Kf) * (1 - own) + own * np.eye(G)) * s * sig
    return T @ np.linalg.solve(T + np.diag(noise / n.clip(.01)), A)


# ---- alternate: templates, effect of the neighbours, noise
C0 = np.zeros((len(cha), 1), 'f4')
mu = template(Y.astype('f8'), np.ones(len(cha), bool), .7, .2, 1., 1., ((np.stack([Y[cha == c].mean(0) for c in range(G)])**2).sum(1) - D / 19).mean() / D)
for it in range(3):
    res_all = [np.full((4 * G, D), 0, 'f4') for _ in S]
    own = np.zeros((G, D))
    r = Y - mu[cha]
    for a in range(4):
        k = rows[0] == a
        res_all[a][rows[3][k]] = r[k]
    C = np.concatenate([context(a, rows[1][rows[0] == a], rows[2][rows[0] == a], res_all[a]) for a in range(4)]).astype('f4')
    ok = rep < 3 if it < 2 else np.ones(len(rep), bool)
    H = C[ok].T @ C[ok]
    best = None
    tst = rep == 3
    for lam in (300., 1000., 3000., 10000.):
        if it == 2 and lam != keep:
            continue
        B = np.linalg.solve(H + lam * np.eye(len(H)), C[ok].T @ r[ok]).astype('f4')
        e = ((r[tst] - C[tst] @ B)**2).mean()
        if best is None or e < best[0]:
            best = e, lam, B
    e, keep, B = best
    Z = Y - C @ B
    N = np.cov((Z - mu[cha])[ok].T)
    ev, U = np.linalg.eigh(.95 * N + .05 * np.diag(np.diag(N)))
    W = U / np.sqrt(ev)
    Zw = (Z @ W).astype('f8')
    say(f'round {it}: ridge {lam if it == 2 else keep}, repeat 3 left after templates {float((r[tst]**2).mean()):.4f}, after the neighbours too {e:.4f}')
    A = np.stack([Zw[cha == c].mean(0) for c in range(G)])
    sig = max(((A**2).sum(1) - D / np.bincount(cha, minlength=G)).mean() / D, 1e-4)
    if it == 1:                                                          # choose the template settings: trained on repeats 0-2, judged on repeat 3
        tr = rep < 3
        base, grid = (Zw[tst]**2).sum(1).mean(), []
        for wv in (.4, .7, 1.):
            for own in (.05, .15, .4):
                for s in (.5, 1., 2.):
                    t_ = template(Zw, tr, wv, own, s, 1., sig)
                    grid.append((float(base - ((Zw[tst] - t_[cha[tst]])**2).sum(1).mean()), wv, own, s))
        a_ = np.zeros((G, D))
        np.add.at(a_, cha[tr], Zw[tr])
        n_ = np.bincount(cha[tr], minlength=G)[:, None]
        plain = max(float(base - ((Zw[tst] - g * (a_ / n_.clip(1))[cha[tst]])**2).sum(1).mean()) for g in (.1, .2, .3, .5, .7))
        grid.sort(reverse=True)
        cfg = grid[0][1:]
        say(f'   energy explained on repeat 3: plain shrunk average {plain:.3f}, best template {grid[0][0]:.3f} at embeddings {cfg[0]}, own part {cfg[1]}, strength {cfg[2]}; worst setting {grid[-1][0]:.3f}')
    muw = template(Zw, np.ones(len(cha), bool), *(cfg if it else (.7, .2, 1.)), 1., sig)
    mu = (muw @ np.linalg.inv(W)).astype('f4')

# ---- unknown trials in every gap of their list
out = {}
for a, s in enumerate(S):
    n, L = s['gap'].shape
    open_, inv = np.unique(s['gap'], return_inverse=True)
    inv = inv.reshape(n, L)
    P_ = np.zeros((len(open_), D))
    for k in np.array_split(np.arange(len(open_)), 4):
        P_[k] = context(a, open_[k] // G, open_[k] % G, res_all[a]) @ B @ W
    P_ += muw[open_ % G]
    y = s['X'][s['q']] @ W
    d = (y**2).sum(1)[:, None] + (P_**2).sum(1) - 2 * y @ P_.T
    ll = np.take_along_axis(-.5 * d, inv, 1)
    o = np.zeros((n, L, 3), 'f4')
    o[:, :, 0] = ll - ll.max(1, keepdims=True)
    out[f'll{a+1}'] = o
np.savez(OUT / f'argap_{tag}_{m}.npz', **out)
say('saved', tag)
