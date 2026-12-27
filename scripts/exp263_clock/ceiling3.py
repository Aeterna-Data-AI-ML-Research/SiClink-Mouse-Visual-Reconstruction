"""EXP263: how much does ONE trial hold about its character if each character's mean response were known exactly? Version without the flaw of ceiling2.py
(there the whitening was fitted on the same trials that measured the signal, which inflates the signal by about (features / trials) * features / 4).
Known training trials only, no model. Features: square roots of unit counts in NB parts of the window, the recording's level removed.
EVEN characters fix the decoder: whitening by their trial covariance (shrunk), then the K strongest signal directions (covariance between the means of trials 1, 2 and of trials 3, 4).
ODD characters measure, in these K directions: trial noise covariance N, signal covariance C (again between the two half means: unbiased), signal in noise units = trace(N^-1 C).
Limit: 2,748 Gaussian templates with the measured signal spectrum plus trial noise, nearest template -> share named right, for a decoder that knows the means exactly and reads
neither the neighbours nor the place. Also the share of this signal that is found on another day.
A DIAGNOSIS on this computer; nothing is fed back.      usage: ceiling3.py mouse [NB=5] [K=40,80,160,320]"""
import sys
import time
import numpy as np
t0, m = time.time(), sys.argv[1]
NB = int(sys.argv[2]) if len(sys.argv) > 2 else 5
KS = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else '40,80,160,320').split(',')]
G = 2748
rng = np.random.default_rng(0)
Xs = []
for j in range(1, 5):
    d = np.load(f'/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/train/{m}/session{j}.npz')
    tp, u, s, tg = d['trial_ptr'], d['unit_index'].astype('i8'), d['spike_samples'].astype('i8'), d['target']
    nt, nu = len(tp) - 1, int(u.max()) + 1
    X = np.zeros((nt, nu * NB), 'f4')
    np.add.at(X, (np.repeat(np.arange(nt), np.diff(tp)), u * NB + np.minimum(s * NB // 7500, NB - 1)), 1)
    X = np.sqrt(X)
    Xc = X[np.argsort(tg, kind='stable')].reshape(G, 4, -1)
    Xs.append((Xc - Xc.mean((0, 1))).astype('f8'))
F = Xs[0].shape[2]
ev, od = np.arange(0, G, 2), np.arange(1, G, 2)
print(f'{m}: {nu} units, {F} features (NB {NB}) | {time.time() - t0:.0f}s', flush=True)


def half_cov(Z):
    A, B = Z[:, :2].mean(1), Z[:, 2:].mean(1)
    A, B = A - A.mean(0), B - B.mean(0)
    C = A.T @ B / (len(Z) - 1)
    return (C + C.T) / 2


tab = {K: [] for K in KS}
for j in range(4):
    E = Xs[j][ev]
    r = (E - E.mean(1, keepdims=True)).reshape(-1, F)
    S = r.T @ r / (len(ev) * 3)
    S = .8 * S + .2 * np.diag(np.diag(S)) + 1e-6 * np.eye(F)
    w, V = np.linalg.eigh(S)
    W = (V / np.sqrt(w)) @ V.T
    we, Ve = np.linalg.eigh(half_cov(E @ W))
    Ve = Ve[:, ::-1]
    for K in KS:
        if K > F:
            continue
        P = W @ Ve[:, :K]
        Z = Xs[j][od] @ P
        rz = (Z - Z.mean(1, keepdims=True)).reshape(-1, K)
        N = rz.T @ rz / (len(od) * 3)
        C = half_cov(Z)
        L = np.linalg.cholesky(N)
        Mx = np.linalg.solve(L, np.linalg.solve(L, C).T).T
        sv = np.linalg.eigvalsh((Mx + Mx.T) / 2)[::-1]
        sig = sv.sum()
        # another day: covariance between today's mean of four trials and another day's, same directions, same noise units
        day = []
        for i in range(4):
            if i != j:
                a, b = Z.mean(1), (Xs[i][od] @ P).mean(1)
                a, b = a - a.mean(0), b - b.mean(0)
                Cd = a.T @ b / (len(od) - 1)
                day.append(np.trace(np.linalg.solve(N, (Cd + Cd.T) / 2)) / sig)
        sc = np.clip(sv, 0, None)
        acc = []
        for rep in range(2):
            T = rng.normal(size=(G, K)) * np.sqrt(sc)
            x = T + rng.normal(size=T.shape)
            d2 = (T**2).sum(1)[None, :] - 2 * x @ T.T
            acc.append(np.mean(d2.argmin(1) == np.arange(G)))
        tab[K].append((sig, sc.sum(), np.mean(day), np.mean(acc)))
for K in KS:
    if tab[K]:
        a = np.array(tab[K])
        print(f'   {K:3d} directions: signal in units of the trial noise {a[:, 0].mean():5.2f} (by recording {np.round(a[:, 0], 1)}; mean d\'^2 between two characters {2 * a[:, 0].mean():.0f}), '
              f'{a[:, 2].mean():.2f} of it on another day | one trial named right with exact means: {a[:, 3].mean():.3f} (by recording {np.round(a[:, 3], 2)})', flush=True)
print(f'   {time.time() - t0:.0f}s')
