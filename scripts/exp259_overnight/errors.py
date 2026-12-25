"""EXP259: where do the wrong answers of Task 3 come from? Share named right in the rehearsal by what is known about the gap and the trial.      usage: errors.py mouse decode"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp256_order_v2'))
from nce import OUT
from bnet2 import places
G = 2748
m, name = sys.argv[1:3]
J = np.load(OUT / 'joint_g3h.npz')
nxt = np.where(J['p'] > .5, J['j'], -1).astype(int)
prv = np.full_like(nxt, -1)
for p in range(5):
    c = np.flatnonzero(nxt[p] >= 0)
    prv[p, nxt[p, c]] = c
JR = np.load(OUT / 'joint_g3r.npz')          # the solver with all labels: where the hidden trials really sit
rows = []
for j in range(1, 5):
    h = np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[:int(.2 * G)])
    C = np.load(OUT / f'ctx_{name}_{m}_{j}.npy', mmap_mode='r')[G:].astype('f4')
    e = np.load(OUT / f'ev_{m}_{j}.npz')
    i = np.flatnonzero(e['kind'] == 0)
    i = i[np.argsort(e['label'][i], kind='stable')].reshape(G, 4)[h, 3]
    n = (e['t'][i] >= 0).sum(1)
    allk = np.flatnonzero(e['kind'] == 0)
    med = np.median((e['t'][allk] >= 0).sum(1))
    at = places(m, j, 'g3h', .2)
    P4 = JR['post'][[str(q) for q in JR['names']].index(f'{m}_{j}')][h, 3]
    p = P4.argmax(1)
    kp = np.array([prv[a, c] >= 0 and at[a, prv[a, c]] >= 0 for a, c in zip(p, h)])
    kn = np.array([nxt[a, c] >= 0 and at[a, nxt[a, c]] >= 0 for a, c in zip(p, h)])
    known = np.array([(at[:, c] >= 0).sum() for c in h])
    r = np.arange(len(h))
    rk = (C > C[r, h][:, None]).sum(1)
    rows.append(np.stack([np.full(len(h), j), C.argmax(1) == h, C.max(1), kp, kn, n / med, known, rk, C[r, h], P4.max(1)], 1))
A = np.concatenate(rows)
ok = A[:, 1] > .5
print(f'{m} {name}: right {ok.mean():.3f}; rank of the truth: first {np.mean(A[:, 7] == 0):.3f}, second {np.mean(A[:, 7] == 1):.3f}, 3-5 {np.mean((A[:, 7] > 1) & (A[:, 7] < 5)):.3f}, 6-20 {np.mean((A[:, 7] >= 5) & (A[:, 7] < 20)):.3f}, later {np.mean(A[:, 7] >= 20):.3f}')
sure = A[:, 9] > .8
print(f'place of the hidden trial known with p > .8 for {sure.mean():.3f}')
for a in (1, 0):
    for b in (1, 0):
        q = (A[:, 3] == a) & (A[:, 4] == b) & sure
        print(f'   trial before {"known  " if a else "unknown"} | trial after {"known  " if b else "unknown"}: {q.mean():.3f} of the trials, right {ok[q].mean():.3f}')
q = np.quantile(A[:, 5], [0, .2, .4, .6, .8, 1])
print('by number of spikes in the trial (relative to the median):', ' '.join(f'{q[k]:.2f}-{q[k+1]:.2f}: {ok[(A[:, 5] >= q[k]) & (A[:, 5] <= q[k+1])].mean():.3f}' for k in range(5)))
print('by known repeats of the character in this recording:', ' '.join(f'{k}: {ok[A[:, 6] == k].mean():.3f} ({(A[:, 6] == k).mean():.2f})' for k in np.unique(A[:, 6])))
s = A[:, 2]
print('certainty against truth:', ' '.join(f'{a:.1f}-{a+.2:.1f}: says {s[(s >= a) & (s < a + .2)].mean():.2f} is {ok[(s >= a) & (s < a + .2)].mean():.2f} ({((s >= a) & (s < a + .2)).mean():.2f})' for a in (0, .2, .4, .6, .8)))
