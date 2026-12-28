"""EXP264: the state of the trials around a place, learned from ALL four recordings of the mouse together (same units), with fine parts for the two direct neighbours.
Common part: everything in units of the recording's own deviation. Folds are places (blocks of 100 along the order), the same in all recordings, so nothing of a judged place is ever learned.
Prints the share of a trial's rest explained (out of fold) and the information of the state alone about the place of the hidden trials (bits over all open places, as in where.py).
usage: pool.py mouse [nb=2 parts of the rest judged] [fine=5 parts of the direct neighbours] [kap=0,.3,1 weight of the other recordings] [taus=3,10,40,150] [near=2] [rec=1,4] """
import sys, time
import numpy as np
from scipy.special import logsumexp
from scipy.ndimage import convolve1d
from nce import OUT
from passchain import G
from clues6 import CH
from clues7 import rests, sets
t0 = time.time(); m = sys.argv[1]; opt = dict(nb='2', fine='5', kap='0,.3,1', taus='3,10,40,150', near='2', rec='1,4', save='', gscale='1,1,1,1', gaps='p2', passes='t2', fill='', lam='1e4,3e4,1e5,3e5'); opt.update(q.split('=') for q in sys.argv[2:])
NB, FI, TAUS, NEAR = int(opt['nb']), int(opt['fine']), [float(q) for q in opt['taus'].split(',')], int(opt['near']); hids = sets(m, opt['gaps']); fold = np.zeros(5 * G, int); q = 0
for p, ch in CH: fold[p * G + ch] = (q + np.arange(len(ch)) // 100) % 5; q += 1


def filled(m, i, E, M, mean, xt):
    if not opt['fill']: return E, M
    z = np.load(OUT / f"gaps_{opt['fill']}_{m}_{i}.npz"); g2, p2 = z['gap'].astype(int), z['p'].astype('f4'); assert len(g2) == len(xt); p2 = np.where(p2 > .1, p2, 0); F = E.shape[2]; num, den = np.zeros((5 * G, F), 'f4'), np.zeros(5 * G, 'f4'); a, k = np.nonzero(p2); g_ = g2[a, k]
    np.add.at(num, g_, (xt[a] - mean[g_ % G]) * p2[a, k][:, None]); np.add.at(den, g_, p2[a, k]); den = den.clip(0, 1); add = (M.reshape(-1) == 0) & (den > .1); E2, M2 = E.reshape(5 * G, -1).copy(), M.reshape(-1).copy(); E2[add] = num[add] / den[add][:, None]; M2[add] = den[add]; return E2.reshape(E.shape), M2.reshape(M.shape)


def crests(m, i, nb):
    f = f"/tmp/siclink262/rc/{m}_{i}_{opt['gaps']}_{opt['passes']}_{nb}.npz"
    try: z = np.load(f); return z['E'], z['M'], z['mean'], z['xt'], 0
    except OSError: r = rests(m, i, hids, opt['passes'], nb); import os; np.savez(f + f'.{os.getpid()}.npz', E=r[0], M=r[1], mean=r[2], xt=r[3]); os.replace(f + f'.{os.getpid()}.npz', f); return r


def shift(E, M, d):
    o = np.zeros_like(E)
    for p, ch in CH:
        if len(ch) > abs(d): a, b = (ch[-d:], ch[:d]) if d < 0 else (ch[:-d], ch[d:]); o[p, a] = E[p, b] * M[p, b][:, None]
    return o


def smooth(E, M, tau):
    o = np.zeros_like(E); K = int(min(5 * tau, 600)); w = np.exp(-np.abs(np.arange(-K, K + 1)) / tau).astype('f4'); w[K] = 0
    for p, ch in CH:
        if len(ch) > 2: o[p, ch] = convolve1d(E[p, ch] * M[p, ch][:, None], w, axis=0, mode='constant') / (convolve1d(M[p, ch], w, mode='constant') + 1.)[:, None]
    return o


D = {}
for i in range(1, 5):
    E, M, mean, xt, _ = crests(m, i, 2); s = E[M > 0].std(0) + 1e-3; Ef, _, mf, xf, _ = crests(m, i, FI); sf = Ef[M > 0].std(0) + 1e-3; Y, _, my, xy, _ = crests(m, i, NB); sy = Y[M > 0].std(0) + 1e-3; known = M.reshape(-1) > 0; (e, M2), (f, _) = filled(m, i, E / s, M, mean / s, xt / s), filled(m, i, Ef / sf, M, mf / sf, xf / sf)
    B = [shift(f, M2, -1), shift(f, M2, 1)] + [shift(e, M2, d) for k in range(1 if FI == 2 else 2, NEAR + 1) for d in (-k, k)] + [smooth(e, M2, t) for t in TAUS] + ([shift(e, M2, -1), shift(e, M2, 1)] if FI != 2 else []); mc = (mean - mean.mean(0)) / s; car = np.zeros_like(E)
    for p, ch in CH: car[p, ch[1:]] = mc[ch[:-1]]
    gs = [float(q) for q in opt['gscale'].split(',')]; nn = 2 * ((NEAR if FI == 2 else NEAR - 1)); gw = [gs[0]] * 2 + [gs[1]] * (nn - 2 * (FI == 2)) + [gs[2]] * len(TAUS) + [gs[1]] * (2 * (FI != 2)) + [gs[3]]; Bs = B + [car]; assert len(gw) == len(Bs), (len(gw), len(Bs))     # weight of a group: fine neighbours, further neighbours, smoothed, character before
    S = np.concatenate([q / (q[M > 0].std(0) + 1e-6) * w for q, w in zip(Bs, gw)], 2).reshape(5 * G, -1); k = M.reshape(-1) > 0; Y = (Y / sy).reshape(5 * G, -1); D[i] = dict(xt=xy / sy, S=S, Y=Y, k=k, my=my / sy, xy=xy / sy, A=[S[k & (fold == q)].T @ S[k & (fold == q)] for q in range(5)], C=[S[k & (fold == q)].T @ Y[k & (fold == q)] for q in range(5)])
print(f'{m}: {S.shape[1]} features, {Y.shape[1]} rests, {time.time() - t0:.0f}s', flush=True); J = np.load(OUT / 'joint_g3r.npz'); nm = [str(x) for x in J['names']]; I = np.eye(S.shape[1], dtype='f4')
for j in [int(x) for x in opt['rec'].split(',')]:
    d = D[j]; k = d['k']; z = np.load(OUT / f"gaps_{opt['gaps']}_{m}_{j}.npz")['open'].astype(int); op = np.sort(z); h = hids[j]; x = d['xy'][G:]; tru = J['post'][nm.index(f'{m}_{j}')][h, 3].argmax(1) * G + h; hit = op[None] == tru[:, None]; ok = hit.any(1); m0 = d['my'].mean(0); C = d['my'][op % G] - m0
    for ka in [float(q) for q in opt['kap'].split(',')]:
        best = None
        for l in [float(q) for q in opt['lam'].split(',')]:
            R = np.zeros_like(d['Y']); W = []
            for q in range(5): A = sum((1. if i == j else ka) * sum(D[i]['A'][r] for r in range(5) if r != q) for i in D); B = sum((1. if i == j else ka) * sum(D[i]['C'][r] for r in range(5) if r != q) for i in D); W.append(np.linalg.solve(A + l * I, B)); u = fold == q; R[u] = d['S'][u] @ W[-1]
            s = 1 - ((d['Y'][k] - R[k])**2).sum() / (d['Y'][k]**2).sum()
            if best is None or s > best[0]: best = (s, l, R)
            else: break
        s, l, P = best
        if opt['save']:                                                        # places without a known trial: weights of the fold of the place, too
            gap = np.load(OUT / f"gaps_{opt['gaps']}_{m}_{j}.npz")['gap'].astype(int); r = d['Y'][k] - P[k]; V = r.T @ r / len(r); Vi = np.linalg.inv(.95 * V + .05 * np.diag(np.diag(V))).astype('f4'); Q = P @ Vi; b = -.5 * (Q * P).sum(1) - (np.tile(d['my'], (5, 1)) * Q).sum(1); o = np.zeros(gap.shape + (1,), 'f4')
            for a in range(0, len(gap), 512): o[a:a + 512, :, 0] = np.einsum('nf,ngf->ng', d['xt'][a:a + 512], Q[gap[a:a + 512]]) + b[gap[a:a + 512]]
            np.save(OUT / f"clue{opt['save']}_{opt['gaps']}_{opt['passes']}_{m}_{j}.npy", o)
            if not len(hids[j]): print(f'{m} recording {j}: rest explained {100 * s:.2f}% (ridge {l:g}), saved', flush=True); continue
        r = d['Y'][k] - P[k]; V = r.T @ r / len(r); Vi = np.linalg.inv(.95 * V + .05 * np.diag(np.diag(V))); P = P[op]; L = (x - m0) @ Vi @ P.T - .5 * ((P @ Vi) * P).sum(1) - ((C @ Vi) * P).sum(1)
        b = max((float((logsumexp(np.where(hit[ok], w * L[ok], -np.inf), 1) - logsumexp(w * L[ok], 1)).mean() / np.log(2) + np.log2(len(op))), w) for w in (.4, .5, .65, .8, 1.)); print(f'{m} recording {j}, others count {ka:g}: rest explained {100 * s:.2f}% (ridge {l:g}); state alone {b[0]:.2f} bits (weight {b[1]}), right {100 * (L[ok].argmax(1) == hit[ok].argmax(1)).mean():.1f}% | {time.time() - t0:.0f}s', flush=True)
