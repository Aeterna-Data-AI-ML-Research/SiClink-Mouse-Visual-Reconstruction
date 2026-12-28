"""EXP264: Gaussian evidence of a hidden trial for the character itself, from averages over all known trials of the four recordings (15 to 16 per character), in fine parts of the window, cleaned by keeping the strongest directions over the characters.
Is there anything in the plain averages that the networks do not say already?     rest noise: full covariance of the known trials around their own cleaned average (leave one out by recording).
clueH columns: 0 parts 25-25-25-25-50-100 ms; 1 sixteen parts of 10 ms to 130 ms, then 40-80 ms, projected on 7 smooth time courses.      usage: chartpl.py mouse [gaps=q3 passes=t3]"""
import sys, time
import numpy as np
from nce import OUT
from passchain import G
from clues6 import DATA
from clues7 import sets
t0 = time.time(); m = sys.argv[1]; opt = dict(gaps='p2', passes='t2'); opt.update(q.split('=') for q in sys.argv[2:]); nu = {'mice1': 134, 'mice2': 78}[m]; hids = sets(m, opt['gaps']); out = {}
for col, ED in enumerate((np.array([0, 25, 50, 75, 100, 150, 250]), np.r_[np.arange(0, 131, 10), 170, 250])):
    ED = ED * 30; NP = len(ED) - 1

    def parts(f):
        d = np.load(DATA + f); tp, u, s = d['trial_ptr'], d['unit_index'].astype('i8'), d['spike_samples'].astype('i8'); nt = len(tp) - 1; X = np.zeros((nt, nu * NP), 'f4'); np.add.at(X, (np.repeat(np.arange(nt), np.diff(tp)), u * NP + np.searchsorted(ED[1:-1], s, 'right')), 1); return np.sqrt(X), (d['target'] if 'target' in d.files else None)
    X, KN, T = {}, {}, {}
    for i in range(1, 5): x, tg = parts(f'train/{m}/session{i}.npz'); X[i] = x[np.argsort(tg, kind='stable')].reshape(G, 4, -1); k = np.ones((G, 4), bool); k[hids[i], 3] = False; KN[i] = k; T[i], _ = parts(f'test/task3/{m}/session{i}.npz')
    if col:                                                                    # 7 smooth time courses: strongest temporal directions of the average responses
        A = np.concatenate([X[i].mean(1).reshape(G, nu, NP) - X[i].mean((0, 1)).reshape(nu, NP) for i in X]).reshape(-1, NP); U = np.linalg.eigh(A.T @ A)[1][:, ::-1][:, :7].astype('f4'); pr = lambda q: (q.reshape(q.shape[:-1] + (nu, NP)) @ U).reshape(q.shape[:-1] + (nu * 7,)); X, T = {i: pr(X[i]) for i in X}, {i: pr(T[i]) for i in T}
    F = X[1].shape[2]; mu = {i: X[i][KN[i]].mean(0) for i in X}; sd = {i: X[i][KN[i]].std(0) + 1e-3 for i in X}; Z = {i: (X[i] - mu[i]) / sd[i] * KN[i][:, :, None] for i in X}; S = {i: Z[i].sum(1) for i in Z}; N = {i: KN[i].sum(1).astype('f4') for i in KN}
    for j in range(1, 5):
        o = [i for i in S if i != j]; best = None; SO, NO = sum(S[i] for i in o), sum(N[i] for i in o)

        def clean(s, n, K, a): q = s / n[:, None]; Us, D, Vt = np.linalg.svd(q, full_matrices=False); nv = 1. / n.mean(); w = (1 - (D[K] / D[:K])**2).clip(0) if K < len(D) else 1; return (Us[:, :K] * (D[:K] * w)) @ Vt[:K] * a
        for K in (60, 150, 300):                                               # how many directions: judged on the known trials of recording j with averages of the others only
            P = clean(SO, NO, K, 1.); y = Z[j]; k = KN[j]; num = (S[j] * P).sum(); b = num / (N[j][:, None] * P**2).sum(); r = 1 - ((y - b * P[:, None])**2 * k[:, :, None]).sum() / (y**2).sum()
            if best is None or r > best[0]: best = (r, K, b)
        K = best[1]; full = clean(SO * best[2] + S[j], NO * best[2] + N[j], K, 1.); lo = clean(SO, NO, K, best[2]); R = (Z[j] - lo[:, None])[KN[j]]; V = R.T @ R / len(R); Vi = np.linalg.inv(.9 * V + .1 * np.diag(np.diag(V))).astype('f4'); xt = np.concatenate([T[j], X[j][hids[j], 3]]) if len(hids[j]) else T[j]; xt = (xt - mu[j]) / sd[j]
        gap = np.load(OUT / f"gaps_{opt['gaps']}_{m}_{j}.npz")['gap'].astype(int); Q = full @ Vi; L = xt @ Q.T - .5 * (Q * full).sum(1); out.setdefault(j, []).append(np.take_along_axis(L, gap % G, 1).astype('f4'))
        if len(hids[j]): h = L[G:]; q = h - h.max(1, keepdims=True); w = .5; e = np.exp(w * q); print(f'{m} recording {j} parts {NP}: average explains {100 * best[0]:.2f}% of a trial with {K} directions; hidden trials by this alone, right {100 * (h.argmax(1) == hids[j]).mean():.1f}%, bits at half weight {np.log2(G) + np.log2(e[np.arange(len(h)), hids[j]] / e.sum(1)).mean():.2f} | {time.time() - t0:.0f}s', flush=True)
for j in out: np.save(OUT / f"clueH_{opt['gaps']}_{opt['passes']}_{m}_{j}.npy", np.stack(out[j], 2))
