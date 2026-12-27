"""EXP262, research only: how much of the noise of a trial comes from the trials before and after it? Labelled trials of recordings 1 to 4 (Tasks 1 to 3), where the order is known. Nothing of Task 4 is read or used.
The rest of a trial (its response minus the usual response to its character) is predicted from the responses of its neighbours and the average of the 8 trials around; fitted on five sixths of the characters, judged on the others,
in the 60 directions that tell characters apart best. Answers what the order of the Task 4 recording would be worth if the hosts allow it.      usage: carryover.py mouse"""
import sys
import time
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
t0, O, T, m, G, P = time.time(), Path('/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2'), Path('/tmp/siclink260'), sys.argv[1], 2748, 5
J = np.load(O / 'joint_g3r.npz')
nx = np.where(J['p'] > .5, J['j'], -1)                                  # [pass, character] -> next character in the same pass, -1 unknown; pv: the one before
pv = np.full_like(nx, -1)
for q in range(P):
    g = np.flatnonzero(nx[q] >= 0)
    pv[q, nx[q, g]] = g
Z = np.load(O / f'passes_t3_{m}.npz')
fold = np.random.default_rng(3).permutation(G) % 6
X = {j: np.load(T / f'f_{m}_{j}.npz', mmap_mode='r')['tr'].astype('f4') for j in range(1, 5)}
if len(sys.argv) > 2:
    print({k: J[k].shape for k in J.files}, {k: Z[k].shape for k in Z.files}, nx.shape, (nx < 0).mean())
    sys.exit()
usual = np.mean([X[j].mean(1) for j in X], 0)
R, S = 0, np.cov(usual.T)
for j in X:
    q = X[j] - X[j].mean(1, keepdims=True)
    R = R + np.einsum('gka,gkb->ab', q, q) / (G * 3) / 4
S = S - R / 16
ev, V = eigh(S, R + 1e-3 * np.trace(R) / len(R) * np.eye(len(R)))
V, snr = V[:, ::-1][:, :60], ev[::-1][:60].clip(0)                     # noise of one trial = 1 in every direction
ow, oV = np.linalg.eigh(R + S)
K = oV[:, ::-1][:, :150] / np.sqrt(ow[::-1][:150])                     # neighbours: 150 main components
every, before, after, n = [], np.zeros(60), {}, 0
for j in X:
    f = Z[f'post{j}']                                                  # belief [character, repeat, pass]
    k, sure = f.argmax(1), f.max(1)
    at = np.where(sure > .8, 4 * np.arange(G)[:, None] + k, -1).T      # [pass, character] -> trial
    x = X[j].reshape(4 * G, -1)
    rest = (X[j] - (X[j].sum(1, keepdims=True) - X[j]) / 3).reshape(4 * G, -1) @ V        # own usual response: the three other repeats of this recording
    pc = (x - x.mean(0)) @ K
    p, g = np.nonzero(at >= 0)
    row = at[p, g]

    def step(c, st, d):
        for _ in range(d):
            c = np.where(c >= 0, st[p, np.maximum(c, 0)], -1)
        return c
    near = {d: step(g, pv if d < 0 else nx, abs(d)) for d in (-4, -3, -2, -1, 1, 2, 3, 4)}
    tr = {d: np.where(c >= 0, at[p, np.maximum(c, 0)], -1) for d, c in near.items()}
    get = lambda d: np.where(tr[d][:, None] >= 0, pc[tr[d]], 0)
    slow = sum(get(d) for d in near) / np.maximum(sum((tr[d] >= 0).astype('f4') for d in near), 1)[:, None]
    A = {'trial before': np.c_[get(-1)], 'trials before and after': np.c_[get(-1), get(1)], 'both and the 8 around': np.c_[get(-1), get(1), slow]}
    y = rest[row]
    ok = (tr[-1] >= 0) & (tr[1] >= 0)
    every.append((y - y.mean(0), g, ok, {a: v - v.mean(0) for a, v in A.items()}))
    print(f'{m} recording {j}: {ok.sum()} trials with both neighbours known | {time.time() - t0:.0f}s', flush=True)
y, g, ok = (np.concatenate([e[c] for e in every]) for c in range(3))
before, n = (y[ok]**2).sum(0), ok.sum()
for name in every[0][3]:
    a = np.concatenate([e[3][name] for e in every])
    for ridge in (.03, .3, 3, 30):                                       # pooled over the recordings; the neurons are the same ones
        e = np.zeros_like(y)
        for q in range(6):
            i, o = (fold[g] != q) & ok, fold[g] == q
            C = a[i].T @ a[i]
            e[o] = a[o] @ np.linalg.solve(C + ridge * np.trace(C) / len(C) * np.eye(len(C)), a[i].T @ y[i])
        after[f'{name}, smoothing {ridge}'] = ((y - e)[ok]**2).sum(0)
own = before / n                                                       # noise of a trial and of the average of three others: 4/3 of the noise of one trial
w = snr / snr.sum()
for name, v in after.items():
    cut = (own - v / n) / (own * .75)                                  # share of the noise of one trial that is explained
    print(f'{m} {name}: explains {(w * cut).sum():.1%} of the noise of one trial (weighted by what a direction tells, best 10 directions {np.round(cut[:10] * 100).astype(int)}); 20 repeats count like {20 / (1 - (w * cut).sum()):.1f}')
