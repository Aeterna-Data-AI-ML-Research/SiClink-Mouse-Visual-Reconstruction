"""EXP262: do the recordings of one mouse share trial-by-trial fluctuations (recorded at the same time, or a state that follows the fixed order)? Training trials only.
Trials of two recordings with the same character in the same pass are paired. x = counts^.75 per unit minus the mean of the repeats of the character. Ridge CCA learned on half of the characters, tested on the other half.
Control: the same with another pass. Positive control inside one recording: end of a trial (200-250 ms) against the start (0-35 ms) of the trial that follows it in the recovered order.      usage: shared.py mouse"""
import sys
import numpy as np
R = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2/'
S = '/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad/bundle4/'
m = sys.argv[1]
z = np.load(S + 'order.npz')
pas, cer, nxt, nc = z['pass_of_trial'].astype(int), z['pass_certainty'].astype(float), z['next_character'].astype(int), z['certainty'].astype(float)
rng = np.random.default_rng(0)
EV = {}


def load(j, lo, hi):
    if j not in EV:
        a = np.load(R + f'ev_{m}_{j}.npz')
        k = np.flatnonzero(a['kind'] == 0)
        EV[j] = a['t'][k], a['u'][k], a['label'][k], int(a['units'])
    t, u, lab, n = EV[j]
    s = (t >= lo * 30) & (t < hi * 30)
    tr = np.repeat(np.arange(len(t)), s.sum(1))
    c = np.bincount(tr * n + u[s], minlength=len(t) * n).reshape(-1, n).astype('f4')**.75
    x = c[np.argsort(lab, kind='stable')].reshape(2748, 4, n)                          # the four repeats in file order, as in pass_of_trial
    return (x - x.mean(1, keepdims=True)) / x.std((0, 1)).clip(1e-3)


def cca(A, B, tr, te, lam=.1, k=5):
    def wh(X):
        C = X[tr].T @ X[tr] / tr.sum()
        w, v = np.linalg.eigh(C + lam * np.trace(C) / len(C) * np.eye(len(C)))
        return X @ (v / w**.5) @ v.T
    A, B = wh(A), wh(B)
    U, _, V = np.linalg.svd(A[tr].T @ B[tr] / tr.sum())
    p, q = A[te] @ U[:, :k], B[te] @ V[:k].T
    return [float(np.corrcoef(p[:, i], q[:, i])[0, 1]) for i in range(k)]


o = 0 if m == 'mice1' else 4
X = [load(j, 0, 250) for j in range(1, 5)]
W = np.full((4, 2748, 5), -1)                                                          # which repeat of the character was shown in this pass
for r in range(4):
    for i in range(4):
        ok = cer[o + r, :, i] > .9
        W[r, np.flatnonzero(ok), pas[o + r, ok, i]] = i
half = rng.random(2748) < .5
for a in range(4):
    for b in range(a + 1, 4):
        out = []
        for shift in (0, 1, 2):
            w = np.roll(W[b], shift, 1)
            c, p = np.nonzero((W[a] >= 0) & (w >= 0))
            A, B = X[a][c, W[a][c, p]], X[b][c, w[c, p]]
            g = np.corrcoef(A.mean(1), B.mean(1))[0, 1]
            name = 'other pass' if shift else 'same pass'
            out.append(f'{name}: {len(c)} pairs, mean activity {g:+.3f}, CCA held out ' + ' '.join(f'{v:+.3f}' for v in cca(A, B, half[c], ~half[c])[:3]))
        print(m, f'recordings {a + 1} and {b + 1} |', ' | '.join(out), flush=True)
E_, B_ = load(1, 200, 250), load(1, 0, 35)
for name, sh in (('next trial (positive control)', 0), ('next trial of another pass', 1)):
    P, Q = [], []
    for p in range(5):
        c = np.flatnonzero((nxt[p] >= 0) & (nc[p] > .9) & (W[0][:, p] >= 0))
        h = nxt[p, c]
        q = W[0][h, (p + sh) % 5]
        k = q >= 0
        P.append(E_[c[k], W[0][c[k], p]])
        Q.append(B_[h[k], q[k]])
    A, B = np.concatenate(P), np.concatenate(Q)
    t = rng.random(len(A)) < .5
    print(m, 'recording 1, end of a trial and start of the', name, len(A), 'pairs, CCA held out', ' '.join(f'{v:+.3f}' for v in cca(A, B, t, ~t)[:3]), flush=True)
