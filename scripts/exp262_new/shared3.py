"""EXP262, follow-up of shared2.py: where does the likeness at the same place of the order come from? Drift removed as there; learn and test on separate stretches of the order. Training trials only.
(1) two recordings of one mouse against two recordings of different mice (cannot be recorded together, but saw the same previous character)
(2) how much of the drift-free residual of a trial is predicted by the usual response to the character BEFORE it (mean of its repeats in the same recording), to the one before that, and to the one AFTER it (control)
usage: shared3.py lo hi"""
import csv
import sys
import numpy as np
R = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2/'
S = '/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad/bundle4/'
lo, hi = int(sys.argv[1]), int(sys.argv[2])
z = np.load(S + 'order.npz')
pas, cer = z['pass_of_trial'].astype(int), z['pass_certainty'].astype(float)
place = np.full((5, 2748), -1)
at, last = 0, None
for r in csv.DictReader(open(S + 'presentation_order.csv')):
    k = (r['pass'], r['run'])
    if k != last:
        at, last = at + 100, k
    place[int(r['pass']) - 1, int(r['character_index'])] = at
    at += 1
who = np.full(at + 100, -1)
for p in range(5):
    who[place[p]] = np.arange(2748)


def load(m, j):
    a = np.load(R + f'ev_{m}_{j}.npz')
    k = np.flatnonzero(a['kind'] == 0)
    t, u, lab, n, o = a['t'][k], a['u'][k], a['label'][k], int(a['units']), (0 if m == 'mice1' else 4) + j - 1
    s = (t >= lo * 30) & (t < hi * 30)
    c = np.bincount(np.repeat(np.arange(len(t)), s.sum(1)) * n + u[s], minlength=len(t) * n).reshape(-1, n).astype('f4')**.75
    x = c[np.argsort(lab, kind='stable')].reshape(2748, 4, n)
    sd = x.std((0, 1)).clip(1e-3)
    mean = (x.mean(1) - x.mean((0, 1))) / sd
    x = (x - x.mean(1, keepdims=True)) / sd
    L = np.full((at + 100, n), np.nan, 'f4')
    c, i = np.nonzero(cer[o] > .9)
    L[place[pas[o, c, i], c]] = x[c, i]
    ok = ~np.isnan(L[:, 0])
    f = np.where(ok[:, None], L, 0)
    ker = np.ones(51)
    sm = np.stack([np.convolve(f[:, q], ker, 'same') for q in range(n)], 1) - f
    w = np.convolve(ok.astype('f4'), ker, 'same') - ok
    H = L - sm / np.maximum(w, 1)[:, None]
    H[w < 10] = np.nan
    return H, mean


def cca(A, B, tr, lam=.1, k=3):
    def wh(X):
        C = X[tr].T @ X[tr] / tr.sum()
        w, v = np.linalg.eigh(C + lam * np.trace(C) / len(C) * np.eye(len(C)))
        return X @ (v / w**.5) @ v.T
    A, B = wh(A), wh(B)
    U, _, V = np.linalg.svd(A[tr].T @ B[tr] / tr.sum())
    p, q = A[~tr] @ U[:, :k], B[~tr] @ V[:k].T
    return ' '.join(f'{np.corrcoef(p[:, i], q[:, i])[0, 1]:+.3f}' for i in range(k))


D = {(m, j): load(m, j) for m in ('mice1', 'mice2') for j in (2, 4)}
block = (np.arange(at + 100) // 200) % 2 == 0
for a, b in ((('mice1', 2), ('mice1', 4)), (('mice2', 2), ('mice2', 4)), (('mice1', 2), ('mice2', 2)), (('mice1', 4), ('mice2', 4)), (('mice1', 2), ('mice2', 4))):
    out = []
    for lag in (0, 1):
        A, B = D[a][0], np.roll(D[b][0], -lag, 0)
        k = ~np.isnan(A[:, 0]) & ~np.isnan(B[:, 0])
        out.append(f'lag {lag}: {cca(A[k], B[k], block[k])}')
    print(f'{lo}-{hi} ms {a} and {b} |', ' | '.join(out), flush=True)
for key, (H, mean) in D.items():
    out = []
    for name, lag in (('before', 1), ('two before', 2), ('after (control)', -1)):
        w = np.roll(who, lag)
        k = ~np.isnan(H[:, 0]) & (w >= 0)
        X, Y, tr = mean[w[k]], H[k], block[k]
        best = -9
        for lam in (300, 1000, 3000, 10000):
            B = np.linalg.solve(X[tr].T @ X[tr] + lam * np.eye(X.shape[1]), X[tr].T @ Y[tr])
            best = max(best, 1 - ((Y[~tr] - X[~tr] @ B)**2).sum() / (Y[~tr]**2).sum())
        out.append(f'{name} {100 * best:+.2f}%')
    print(f'{lo}-{hi} ms {key} variance of the residual explained by the usual response to the character', ', '.join(out), flush=True)
