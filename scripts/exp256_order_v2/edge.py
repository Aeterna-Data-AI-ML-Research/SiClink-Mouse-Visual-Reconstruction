"""EXP264: do the spikes on both sides of the edge between two neighbouring trials belong together, at 2.5 or 5 ms? The recording runs on without a gap, so bursts, refractory times and short waves cross the edge.
Pair features: product of the rests (5 ms bins; spike count - usual count of the unit in this bin, scaled by its deviation) of the last 100 ms of the first trial and the first 100 ms of the second, summed by lag: same unit (S), all units (P).
A logistic readout learned on known neighbours against random pairs of the same recording (5 folds along the order); value of an edge in bits against 159 random places; clue columns for the hidden trials: edge before, edge after.
usage: edge.py mouse rec=1,2 [ms=5]   -> clueE_p2_t2_{mouse}_{recording}.npy (hidden rehearsal trials only)"""
import sys, time
import numpy as np
from scipy.optimize import minimize
from nce import OUT
from passchain import G
from clues6 import CH, DATA
from clues7 import sets
t0 = time.time(); m = sys.argv[1]; opt = dict(rec='1,2,3,4', ms='5', gaps='p2', passes='t2'); opt.update(q.split('=') for q in sys.argv[2:]); nu = {'mice1': 134, 'mice2': 78}[m]; W = int(float(opt['ms']) * 30); NB = 7500 // W; L = 20
hids = sets(m, opt['gaps']); PV, NX = np.full(5 * G, -1), np.full(5 * G, -1)
for p, ch in CH: PV[p * G + ch[1:]] = p * G + ch[:-1]; NX[p * G + ch[:-1]] = p * G + ch[1:]
EDG = np.r_[0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 39]; lag = np.arange(L)[:, None] + np.arange(L)[None]; GR = np.stack([(lag >= a) & (lag < b) for a, b in zip(EDG[:-1], EDG[1:])]).astype('f4'); GR /= np.sqrt(GR.sum((1, 2), keepdims=True))


def binned(f):
    d = np.load(DATA + f); tp, u, s = d['trial_ptr'], d['unit_index'].astype('i8'), d['spike_samples'].astype('i8'); nt = len(tp) - 1; X = np.zeros((nt, nu, NB), 'f4'); np.add.at(X, (np.repeat(np.arange(nt), np.diff(tp)), u, np.minimum(s // W, NB - 1)), 1); return X, (d['target'] if 'target' in d.files else None)


def feats(a, b, out):
    """a: indices of the first trials, b: of the second"""
    f = np.zeros((len(a), 2 * len(GR)), 'f4')
    for q in range(0, len(a), 4000):
        A, B = TAIL[a[q:q + 4000]], HEAD[b[q:q + 4000]]; S = np.matmul(A.transpose(0, 2, 1), B) / nu**.5; pa, pb = PT[a[q:q + 4000]], PH[b[q:q + 4000]]          # A[:, :, s]: s = bins before the edge, B[:, :, t]: bins after it
        f[q:q + 4000] = np.concatenate([np.einsum('nst,gst->ng', S, GR), np.einsum('ns,nt,gst->ng', pa, pb, GR)], 1)
    return f


for j in [int(x) for x in opt['rec'].split(',')]:
    X, tg = binned(f'train/{m}/session{j}.npz'); X = X[np.argsort(tg, kind='stable')]; post = np.load(OUT / f"passes_{opt['passes']}_{m}.npz")[f'post{j}'].reshape(-1, 5); kn = np.ones((G, 4), bool); kn[hids[j], 3] = False; kn = kn.reshape(-1) & (post.max(1) > .8)
    at = np.full(5 * G, -1); c = np.arange(4 * G) // 4; at[post.argmax(1)[kn] * G + c[kn]] = np.arange(4 * G)[kn]                      # known trial at every place
    mu, sd = X[kn].mean(0), X[kn].std(0) + .02; R = (X - mu) / sd; R = np.clip(R, -1, 6); TAIL, HEAD = R[:, :, ::-1][:, :, :L].copy(), R[:, :, :L].copy(); PT, PH = TAIL.sum(1) / nu**.5, HEAD.sum(1) / nu**.5; PT, PH = (PT - PT[kn].mean(0)) / PT[kn].std(0), (PH - PH[kn].mean(0)) / PH[kn].std(0)
    g = np.nonzero((at >= 0) & (NX >= 0))[0]; g = g[at[NX[g]] >= 0]; a, b = at[g], at[NX[g]]; rng = np.random.default_rng(j); fold = np.arange(len(a)) * 5 // len(a); K = 8
    # negatives: the second trial replaced by a random one
    nb = b[rng.integers(0, len(b), (len(b), K))]; F1, F0 = feats(a, b, None), feats(np.repeat(a, K), nb.reshape(-1), None); s = np.concatenate([F1, F0]).std(0); F1, F0 = F1 / s, (F0 / s).reshape(len(a), K, -1)

    def fit(tr):
        D = F0[tr] - F1[tr][:, None]

        def loss(w): e = np.exp(np.clip(D @ w, -30, 30)); z = 1 + e.sum(1); return np.log(z).mean() + 3e-4 * (w @ w), np.einsum('nk,nkf->f', e / z[:, None], D) / len(D) + 6e-4 * w
        return minimize(loss, np.zeros(D.shape[2]), jac=True, method='L-BFGS-B', options=dict(maxiter=60)).x
    gain, gS, gP = [], [], []
    for f in range(5):
        w = fit(fold != f); te = fold == f; s1, s0 = F1[te] @ w, F0[te] @ w; gain.append((s1 - np.log(np.exp(s0).mean(1)))/np.log(2))
    w = fit(np.ones(len(a), bool)); hid = hids[j]; gap = np.load(OUT / f"gaps_{opt['gaps']}_{m}_{j}.npz")['gap'].astype(int)[G:]; o = np.zeros(gap.shape + (2,), 'f4'); t = np.repeat(hid * 4 + 3, gap.shape[1]).reshape(gap.shape)
    for q, N_ in enumerate((PV, NX)):
        k = np.where(N_[gap] >= 0, at[N_[gap]], -1); i, l = np.nonzero(k >= 0); fe = feats(k[i, l], t[i, l], None) if q == 0 else feats(t[i, l], k[i, l], None); o[i, l, q] = fe / s @ w
    np.save(OUT / f"clueE_{opt['gaps']}_{opt['passes']}_{m}_{j}.npy", o); gain = np.concatenate(gain); print(f'{m} recording {j}: {len(a)} known edges, value of one edge {gain.mean():+.4f} +- {gain.std() / len(gain)**.5:.4f} bits (against random trials); weights same unit {np.round(w[:len(GR)], 2)}, all units {np.round(w[len(GR):], 2)} | {time.time() - t0:.0f}s', flush=True)
