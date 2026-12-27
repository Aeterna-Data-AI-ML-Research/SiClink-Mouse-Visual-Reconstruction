"""EXP262, follow-up of shared.py: is the likeness of trials at the same place of the order in two recordings of a mouse more than slow drift and the previous character? Training trials only.
Drift: every trial minus the average of the other known trials up to 25 places before and after it in the same pass. Late window 80-250 ms (the previous character's response has faded).
Rows: same place; the place 1, 2 or 5 later in the same pass (what neighbours share, e.g. what is left of drift); same character in another pass.      usage: shared2.py mouse [lo] [hi]"""
import csv
import sys
import numpy as np
R = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2/'
S = '/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad/bundle4/'
m, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
z = np.load(S + 'order.npz')
pas, cer = z['pass_of_trial'].astype(int), z['pass_certainty'].astype(float)
place = np.full((5, 2748), -1)                                                         # place on one line, with 100 free places between runs
at = 0
last = None
for r in csv.DictReader(open(S + 'presentation_order.csv')):
    k = (r['pass'], r['run'])
    if k != last:
        at, last = at + 100, k
    place[int(r['pass']) - 1, int(r['character_index'])] = at
    at += 1
rng = np.random.default_rng(0)
o = 0 if m == 'mice1' else 4


def load(j):
    a = np.load(R + f'ev_{m}_{j}.npz')
    k = np.flatnonzero(a['kind'] == 0)
    t, u, lab, n = a['t'][k], a['u'][k], a['label'][k], int(a['units'])
    s = (t >= lo * 30) & (t < hi * 30)
    c = np.bincount(np.repeat(np.arange(len(t)), s.sum(1)) * n + u[s], minlength=len(t) * n).reshape(-1, n).astype('f4')**.75
    x = c[np.argsort(lab, kind='stable')].reshape(2748, 4, n)
    x = (x - x.mean(1, keepdims=True)) / x.std((0, 1)).clip(1e-3)
    L = np.full((at + 100, n), np.nan, 'f4')                                             # one row per place
    c, i = np.nonzero(cer[o + j - 1] > .9)
    L[place[pas[o + j - 1, c, i], c]] = x[c, i]
    ok = ~np.isnan(L[:, 0])
    f = np.where(ok[:, None], L, 0)
    ker = np.ones(51)
    sm = np.stack([np.convolve(f[:, q], ker, 'same') for q in range(n)], 1) - f
    w = np.convolve(ok.astype('f4'), ker, 'same') - ok
    H = L - sm / np.maximum(w, 1)[:, None]
    H[w < 10] = np.nan
    return L, H


def cca(A, B, tr, lam=.1, k=3):
    def wh(X):
        C = X[tr].T @ X[tr] / tr.sum()
        w, v = np.linalg.eigh(C + lam * np.trace(C) / len(C) * np.eye(len(C)))
        return X @ (v / w**.5) @ v.T
    A, B = wh(A), wh(B)
    U, _, V = np.linalg.svd(A[tr].T @ B[tr] / tr.sum())
    p, q = A[~tr] @ U[:, :k], B[~tr] @ V[:k].T
    return ' '.join(f'{np.corrcoef(p[:, i], q[:, i])[0, 1]:+.3f}' for i in range(k))


D = [load(j) for j in range(1, 5)]
block = (np.arange(at + 100) // 200) % 2 == 0                                           # learn and test on separate stretches of the order
for hp in (0, 1):
    for a, b in ((0, 1), (0, 2), (1, 3), (2, 3)):
        out = []
        for lag in (0, 1, 2, 5):
            A, B = D[a][hp], np.roll(D[b][hp], -lag, 0)
            k = ~np.isnan(A[:, 0]) & ~np.isnan(B[:, 0])
            out.append(f'lag {lag}: {cca(A[k], B[k], block[k])}')
        print(m, f'{lo}-{hi} ms', 'drift removed' if hp else 'raw          ', f'recordings {a + 1} and {b + 1} |', ' | '.join(out), flush=True)
