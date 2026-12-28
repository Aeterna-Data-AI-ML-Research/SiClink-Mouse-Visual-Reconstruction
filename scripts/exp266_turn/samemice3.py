"""EXP266: third test of 'both mice saw the same new shapes': does the best one-to-one matching between the mice repeat when it is made from other repeats?
Bayes factors as in samemice2.py. Matching A from repeats 1-10 of both mice, matching B from repeats 11-20: share of shapes with the same partner.
Controls inside one mouse (5 against 5 repeats, twice from separate repeats): with the true partner allowed (what 'same shapes' gives) and with the true partner forbidden
(what the nearest OTHER shape gives, the null for 'different shapes with look-alikes').      A DIAGNOSIS on this computer.      usage: samemice3.py"""
import sys
import numpy as np
from pathlib import Path
from scipy.optimize import linear_sum_assignment
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
rng = np.random.default_rng(5)
D = {m: data(m, 6, '_famb', 300, .5, None, 'oofu') for m in ('mice1', 'mice2')}; te = {}; LK = {}
for m in D:
    f, e = np.load(T / f'f_{m}_6.npz'), np.load(T / f'e_{m}_6_famb.npz'); W = e['W']; P0 = e['pred'].astype('f4') @ W; c = P0[:2748].mean(0)
    ev, V = np.linalg.eigh(np.cov((P0[::3] - c).T)); V = np.ascontiguousarray(V[:, ::-1][:, :300]); te[m] = (f['te'].astype('f4') @ W - c) @ V


def belief(m, reps):
    d = D[m]; K = len(reps)
    if (m, K) not in LK:
        L = np.linalg.cholesky(np.linalg.inv(d['H'] @ d['H'].T + np.diag(d['noise']**2 / K)).astype('f8')).astype('f4'); Wc = d['P'] @ L; LK[m, K] = (L, Wc, .5 * (Wc**2).sum(1))
    L, Wc, h = LK[m, K]; e = (te[m][:, reps].mean(1) @ L) @ Wc.T - h; e -= e.max(1, keepdims=True); p = np.exp(e.astype('f8')); return p / p.sum(1, keepdims=True)


fac = lambda a, b: np.log(a @ b.T * a.shape[1] + 1e-300)
def match(S, forbid=False):
    S = S.copy()
    if forbid: S[np.diag_indices(len(S))] = -1e3
    return linear_sum_assignment(-S)[1], S.argmax(1)


for s in range(3):
    p = rng.permutation(20); q = rng.permutation(20)
    A, a = match(fac(belief('mice1', p[:10]), belief('mice2', q[:10]))); B, b = match(fac(belief('mice1', p[10:]), belief('mice2', q[10:])))
    print(f'split {s}: BETWEEN the mice, 10 against 10 repeats, twice: same partner in both matchings {np.mean(A == B):.3f} (best of the row: {np.mean(a == b):.3f})', flush=True)
    A, a = match(fac(belief('mice1', p[:5]), belief('mice2', q[:5]))); B, b = match(fac(belief('mice1', p[5:10]), belief('mice2', q[5:10])))
    print(f'         between the mice, 5 against 5 repeats, twice: {np.mean(A == B):.3f} (best of the row: {np.mean(a == b):.3f})', flush=True)
    for m in D:
        r = rng.permutation(20); S1, S2 = fac(belief(m, r[:5]), belief(m, r[5:10])), fac(belief(m, r[10:15]), belief(m, r[15:]))
        (A, a), (B, b) = match(S1), match(S2); (C, c_), (E, e_) = match(S1, True), match(S2, True)
        print(f'         inside {m}, 5 against 5 repeats, twice: partner allowed {np.mean(A == B):.3f} (true partner found {np.mean(A == np.arange(300)):.2f}; best of the row {np.mean(a == b):.3f}) | partner FORBIDDEN {np.mean(C == E):.3f} (best of the row {np.mean(c_ == e_):.3f})', flush=True)
