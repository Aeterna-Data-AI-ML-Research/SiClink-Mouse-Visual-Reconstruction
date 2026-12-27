"""EXP264: the score of one stored network taken apart by unit (78 columns) and by 50 ms part (5 columns): clueU / clueT _p2_t2_mice2_{j}.npy, hidden rehearsal trials only. For fitq.py / fitunit below.
fitunit: weights per unit that lean towards 0 (added to the networks and clues already used), strength chosen inside the training recordings."""
import sys
import numpy as np
from pathlib import Path
from scipy.optimize import minimize
from scipy.special import logsumexp
from nce import OUT
from passchain import G
m = 'mice2'; W = Path('/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp262/cloud18'); SPEC = '8c:0,1,2+8d:1,2+8h:1,2+F:1+G:1,2'
TAGS = 'cf0P,crfP,cf2P,crf2P,gf0,grf,k8f,k9f'; sys.argv = ['assign6.py', m, TAGS, 'reh=p2', 'free=t2', 'cut=hmm', 'add=' + SPEC]
import assign6 as A
D = A.load('p2', TAGS.split(','), 't2'); U, T, FA = [], [], []
for j in range(1, 5):
    z = np.load(W / f'dump_k8fd_{m}_{j}.npz'); N, lam = z['N'].astype('f4'), z['lam'].astype('f4').clip(1e-4); assert (z['gap'] == D[j - 1]['gap'][G:]).all(); ll = N[:, None] * np.log(lam) - lam; ll -= ll.mean(1, keepdims=True); U.append(ll.sum(2)); T.append(ll.sum(3)); r = (N[:, None] - lam) ** 2 / lam
    h = z['gap'] % G == z['hid'][:, None]; ok = h.any(1); FA.append(r[ok][h[ok]].mean((0, 1)))
print('spread of the rests at the true place against Poisson, per unit, recordings 1 to 4: median', np.round([np.median(f) for f in FA], 2), 'largest', [[(int(q), round(float(f[q]), 1)) for q in np.argsort(-f)[:5]] for f in FA], flush=True)


def data(i, w=None): d = D[i]; x = d['X'][G:].copy(); x[:, :, 0] = d['logp'][G:]; h = d['gap'][G:] % G == d['hid'][:, None]; ok = h.any(1); return x[ok], h[ok], np.broadcast_to(d['clue'], (len(d['X']), 160))[G:][ok], ok


S0, S1 = [], {}
base = []
for j in range(4):
    tr = [i for i in range(4) if i != j]; w = A.fit(D, tr); res = []
    for name, C in (('unit', U), ('part', T), ('unit, rests scaled by the spread of the other recordings', [u / np.mean([FA[i] for i in range(4) if i != k], 0)[None, None] - u / np.mean([FA[i] for i in range(4) if i != k], 0).mean() for k, u in enumerate(U)])):
        Z = []
        for i in range(4): x, h, q, ok = data(i); Z.append((x @ w + q, h, C[i][ok]))
        n = Z[0][2].shape[2]; sd = np.concatenate([Z[i][2] for i in tr]).reshape(-1, n).std(0) + 1e-6
        for pen in (.003, .01, .03, .1):
            def loss(v):
                f, g = 0., np.zeros(n + 1); tot = 0
                for i in tr: b, h, c = Z[i]; s = b * v[0] + (c / sd) @ v[1:]; q = np.exp(s - logsumexp(s, 1, keepdims=True)); t = np.where(h, q, 0); tt = t.sum(1) + 1e-12; e = t / tt[:, None] - q; f -= np.log(tt).sum(); g[0] -= (e * b).sum(); g[1:] -= np.einsum('ij,ijf->f', e, c) / sd; tot += len(b)
                return f / tot + pen * (v[1:]**2).sum(), g / tot + np.r_[0, 2 * pen * v[1:]]
            v = minimize(loss, np.r_[1., np.zeros(n)], jac=True, method='L-BFGS-B', options=dict(maxiter=60)).x; b, h, c = Z[j]
            lp = lambda s: np.log2(np.where(h, np.exp(s - logsumexp(s, 1, keepdims=True)), 0).sum(1) + 1e-12).clip(-9); S1.setdefault((name, pen), []).append(lp(b * v[0] + (c / sd) @ v[1:]) - lp(b))
for k, v in S1.items(): v = np.concatenate(v); print(f'one weight per {k[0]}, pulled to 0 with {k[1]}: {v.mean():+.4f} +- {v.std() / len(v)**.5:.4f} bits', flush=True)
