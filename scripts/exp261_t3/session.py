"""EXP261: every recording of a mouse has a repeatable part of its own (on the whitened scale 48% of it for mouse 1, 25% for mouse 2). Can it be predicted from the image?
Ridge from picture features (clean blocks of t2_ad, crosspred: no repeat 3 inside) to the average of repeats 0-2 per recording; characters left out in 8 parts; judged on repeat 3 of the same recording.
pooled: one map for all four recordings; own: recording j alone; both: pooled plus a ridge on what recording j has besides.      usage: session.py mouse"""
import sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp252_neuroclip_t3'))
import v10_encoder as E
m, N = sys.argv[1], 2748
L = R / 'runs/exp256_order_v2'
Z = [np.load(f'/tmp/siclink260/f_{m}_{j}.npz')['tr'] for j in (1, 2, 3, 4)]
W = E.compute_whitener(np.concatenate([(f - f.mean(1, keepdims=True)).reshape(-1, f.shape[2])[::3] * (4 / 3)**.5 for f in Z]), alpha=.45)
Z = [(f @ W).astype('f4') for f in Z]
Z = [f - f[:, :3].mean((0, 1)) for f in Z]
z = np.load(L / f't2_ad_{m}.npz')
st = lambda A: (A - A.mean(0)) / A.std() / A.shape[1]**.5
e = z['V'].shape[1] // int(z['nz'])
cp = np.load(R / 'runs/exp259_overnight/crosspred.npz')
F = np.c_[st(z['V'][:, e:3 * e].astype('f4')), st(z['k'].astype('f4')), st(cp[f'{m}_0'].astype('f4')), st(cp[f'{m}_1'].astype('f4'))]
G = (F @ F.T).astype('f8')
fold = np.random.default_rng(3).permutation(N) % 8
Y = [f[:, :3].mean(1) for f in Z]
P = sum(Y) / 4
LAM = np.trace(G) / N * np.geomspace(.03, 300, 9)


def cv(T_):
    """left-out predictions for every ridge"""
    o = np.zeros((len(LAM),) + T_.shape, 'f4')
    for k in range(8):
        a, b = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        l, Q = np.linalg.eigh(G[np.ix_(a, a)])
        c = T_[a].mean(0)
        x, y = G[np.ix_(b, a)] @ Q, Q.T @ (T_[a] - c)
        for i, q in enumerate(LAM):
            o[i, b] = c + (x / (l + q)) @ y
    return o


pool = cv(P)
ev = lambda p, y: float((2 * p * y - p * p).sum(1).mean())            # energy explained of a new trial (its noise drops out on average)
bp = max(range(len(LAM)), key=lambda i: sum(ev(pool[i], P_) for P_ in Y))
tot = []
for j in range(4):
    y = Z[j][:, 3]
    inside = float(((Y[j] - Y[j].mean(0)) * (y - y.mean(0))).sum(1).mean())
    own, rest = cv(Y[j]), cv(Y[j] - pool[bp])
    a = [ev(q, y) for q in own]
    b = [ev(pool[bp] + q, y) for q in rest]
    tot.append([inside, ev(pool[bp], y), max(a), max(b)])
    print(f'{m} recording {j + 1}: repeatable {inside:.1f}, explained by the pooled map {tot[-1][1]:.2f}, own map {max(a):.2f} (ridge {int(np.argmax(a))}), pooled + own part {max(b):.2f} (ridge {int(np.argmax(b))})', flush=True)
t = np.mean(tot, 0)
print(f'{m} mean: repeatable {t[0]:.2f}; pooled {t[1]:.2f} ({t[1] / t[0]:.2f}), own {t[2]:.2f} ({t[2] / t[0]:.2f}), both {t[3]:.2f} ({t[3] / t[0]:.2f})')
