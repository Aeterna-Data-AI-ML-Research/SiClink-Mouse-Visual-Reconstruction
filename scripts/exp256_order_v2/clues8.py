"""EXP264: clues7.py, third version. The rest of a trial at a place is predicted by one ridge from: the rests of the two trials before and after, one by one; the smoothed rests around it (tau 3, 10, 40, 150);
the usual responses to the two characters before it (carry-over). fill=NAME: places without a known trial get the rests of the trials the decode NAME puts there, weighted with its belief (never the trial's own share at the place: its belief is taken out).
columns: 0 log P(pass | rest); 1 likelihood ratio of the predicted rest (full covariance); 2 the same from the smoothed rests alone; 3 the whole Gaussian evidence of the trial at the place (character + predicted rest).
Learned from known trials only. usage: clues8.py mouse rec=1,2 [nbin=2] [gain=1] [gaps=p2] [passes=t2] [fill=] [tag=]      -> clue8{tag}_{gaps}_{passes}_{mouse}_{recording}.npy"""
import sys, time
import numpy as np
from scipy.ndimage import convolve1d
from nce import OUT
from passchain import G
from clues6 import CH
from clues7 import rests, sets
TAUS = tuple(float(q) for q in next((a[5:] for a in sys.argv if a.startswith('taus=')), '3,10,40,150').split(',')); t0 = time.time(); GAIN = 'gain=1' in sys.argv; SAME = 'same=1' in sys.argv
SEG = int(next((a[4:] for a in sys.argv if a.startswith('seg=')), '0'))          # seg=700: the time clue tells pieces of about 700 places apart, not only the five passes
KL = np.repeat(np.arange(5), G); nk_ = 5
if SEG:
    for p, ch in CH:
        q = len(ch) // SEG
        if q >= 1: KL[p * G + ch] = nk_ + np.minimum(np.arange(len(ch)) * q // len(ch), q - 1); nk_ += q
    KL = np.unique(KL, return_inverse=True)[1]
PV = np.full((5, G, 2), -1)
for p, ch in CH: PV[p, ch[1:], 0] = ch[:-1]; PV[p, ch[2:], 1] = ch[:-2]


def features(E, M, mean):
    F = E.shape[2]; near = np.zeros((5, G, 4 * F), 'f4'); far = np.zeros((5, G, len(TAUS) * F), 'f4')
    for p, ch in CH:
        n = len(ch)
        for q, d in enumerate((-1, 1, -2, 2)):
            if n > abs(d): a, b = (ch[-d:], ch[:d]) if d < 0 else (ch[:-d], ch[d:]); near[p, a, q * F:(q + 1) * F] = E[p, b] * M[p, b][:, None]
        if n > 2:
            for t, tau in enumerate(TAUS): K = int(min(5 * tau, 1500)); w = np.exp(-np.abs(np.arange(-K, K + 1)) / tau).astype('f4'); w[K] = 0; far[p, ch, t * F:(t + 1) * F] = convolve1d(E[p, ch] * M[p, ch][:, None], w, axis=0, mode='constant') / (convolve1d(M[p, ch], w, mode='constant') + 1.)[:, None]
    mc = mean - mean.mean(0); car = np.concatenate([np.where(PV[:, :, d, None] >= 0, mc[PV[:, :, d].clip(0)], 0) for d in (0, 1)], 2)
    return near.reshape(5 * G, -1), far.reshape(5 * G, -1), car.reshape(5 * G, -1).astype('f4')


def gains(E, M, mean, known):
    """character x state: the usual response to the character of the place times the two strongest directions of the smoothed state (a gain that changes slowly)"""
    F = E.shape[2]; S = np.zeros((5, G, F), 'f4')
    for p, ch in CH:
        if len(ch) > 2: w = np.exp(-np.abs(np.arange(-40, 41)) / 6.).astype('f4'); w[40] = 0; S[p, ch] = convolve1d(E[p, ch] * M[p, ch][:, None], w, axis=0, mode='constant') / (convolve1d(M[p, ch], w, mode='constant') + 1.)[:, None]
    S = S.reshape(5 * G, -1); U = np.linalg.eigh(np.cov(S[known].T))[1][:, ::-1][:, :2]; s = S @ U; s = s / s[known].std(0); mc = np.tile(mean - mean.mean(0), (5, 1)); return np.concatenate([mc * s[:, :1], mc * s[:, 1:]], 1).astype('f4')


def ridge(S, E, known, lam):
    """prediction for every place, inverse covariance of what stays (out of fold), share explained out of fold"""
    S = S / (S[known].std(0) + 1e-6); Y = E.reshape(5 * G, -1); fold = np.zeros(5 * G, int); q = 0
    for p, ch in CH: fold[p * G + ch] = (q + np.arange(len(ch)) // 100) % 5; q += 1
    A = [S[known & (fold == f)].T @ S[known & (fold == f)] for f in range(5)]; C = [S[known & (fold == f)].T @ Y[known & (fold == f)] for f in range(5)]; best = None; I = np.eye(S.shape[1], dtype='f4')
    for l in lam:
        R = np.zeros_like(Y)
        for f in range(5): W = np.linalg.solve(sum(A) - A[f] + l * I, sum(C) - C[f]); h = known & (fold == f); R[h] = Y[h] - S[h] @ W
        s = 1 - (R[known]**2).sum() / (Y[known]**2).sum()
        if best is None or s > best[0]: best = (s, l, R[known])
        elif s < best[0]: break
    s, l, R = best; W = np.linalg.solve(sum(A) + l * I, sum(C)); V = R.T @ R / len(R); V = .95 * V + .05 * np.diag(np.diag(V)); return (S @ W).astype('f4'), np.linalg.inv(V).astype('f4'), s, l


def clues(m, j, gap, hids, passes, NBIN=2, fill=''):
    E, M, mean, xt, r0 = rests(m, j, hids, passes, NBIN); n = len(gap); assert n == len(xt);
    XF = xt      # what fills the places; the control (shuffle=1) judges every place with the spikes of ANOTHER trial
    if 'shuffle=1' in sys.argv: xt = xt[np.random.default_rng(5).permutation(n)]
    known = M.reshape(-1) > 0; F = E.shape[2]; y = KL[known]; nc = KL.max() + 1; cg, pg = gap % G, KL[gap]
    X = E.reshape(5 * G, -1)[known]; mu, sd = X.mean(0), X.std(0) + 1e-6; A = np.c_[(X - mu) / sd, np.ones(len(X), 'f4')].astype('f4'); Y = np.eye(nc, dtype='f4')[y]; W = np.zeros((A.shape[1], nc), 'f4')
    for _ in range(300): S = A @ W; S -= S.max(1, keepdims=True); Pr = np.exp(S); Pr /= Pr.sum(1, keepdims=True); W -= .5 * (A.T @ (Pr - Y) / len(A) + 2e-3 * W)
    out = np.zeros((n, gap.shape[1], 4), 'f4'); S = ((xt - mu) / sd @ W[:-1] + W[-1])[:, None] - (mean / sd @ W[:-1])[cg]; S -= S.max(2, keepdims=True); lp = S - np.log(np.exp(S).sum(2, keepdims=True)); out[:, :, 0] = np.take_along_axis(lp, pg[:, :, None], 2)[:, :, 0] - np.log(np.bincount(y, minlength=nc) / len(y))[pg]
    E2, M2 = E, M
    if fill:
        z = np.load(OUT / f'gaps_{fill}_{m}_{j}.npz'); g2, p2 = z['gap'].astype(int), z['p'].astype('f4'); assert len(g2) == n; p2 = np.where(p2 > .1, p2, 0); num, den = np.zeros((5 * G, F), 'f4'), np.zeros(5 * G, 'f4')
        i, k = np.nonzero(p2); g_ = g2[i, k]; np.add.at(num, g_, (XF[i] - mean[g_ % G]) * p2[i, k][:, None]); np.add.at(den, g_, p2[i, k]); den = den.clip(0, 1); add = (~known) & (den > .1); E2, M2 = E.reshape(5 * G, -1).copy(), M.reshape(-1).copy(); E2[add] = num[add] / den[add][:, None]; M2[add] = den[add]; E2, M2 = E2.reshape(5, G, F), M2.reshape(5, G)
    near, far, car = features(E2, M2, mean)
    if SAME:                                                                   # the rests at the same place (character, pass) and at the places before and after it in the three other recordings, averaged
        o, w = np.zeros((5, G, F), 'f4'), np.zeros((5, G), 'f4')
        for i in range(1, 5):
            if i != j: Eo, Mo = rests(m, i, hids, passes, NBIN)[:2]; o += Eo * Mo[:, :, None]; w += Mo
        o = o / (w + 1.)[:, :, None]; q = np.zeros((5, G, 3 * F), 'f4'); q[:, :, :F] = o
        for p, ch in CH: q[p, ch[1:], F:2 * F] = o[p, ch[:-1]]; q[p, ch[:-1], 2 * F:] = o[p, ch[1:]]
        car = np.concatenate([car, q.reshape(5 * G, -1)], 1)
    car = np.concatenate([car, gains(E2, M2, mean, known)], 1) if GAIN else car; info = [round(float(r0), 4), f'{(M2.sum() - M.sum()) / 5 / G:.2f} filled']; tm = np.tile(mean, (5, 1))
    for c, S_ in ((1, np.concatenate([near, far, car], 1)), (2, far)):
        P, Vi, s, l = ridge(S_, E, known, (3000., 10000., 30000., 100000.)); info += [round(float(s), 4), l]; Q = P @ Vi; b = -.5 * (Q * P).sum(1) - (tm * Q).sum(1)
        for a in range(0, n, 512): out[a:a + 512, :, c] = np.einsum('nf,ngf->ng', xt[a:a + 512], Q[gap[a:a + 512]]) + b[gap[a:a + 512]]
        if c == 1:
            m0 = mean.mean(0); H = P + tm - m0; Q = H @ Vi; b = -.5 * (Q * H).sum(1)
            for a in range(0, n, 512): out[a:a + 512, :, 3] = np.einsum('nf,ngf->ng', xt[a:a + 512] - m0, Q[gap[a:a + 512]]) + b[gap[a:a + 512]]
    return out, info


if __name__ == '__main__':
    m = sys.argv[1]; opt = dict(nbin='2', gaps='p2', passes='t2', rec='1,2,3,4', fill='', tag=''); opt.update(q.split('=') for q in sys.argv[2:]); hids = sets(m, opt['gaps'])
    for j in [int(x) for x in opt['rec'].split(',')]:
        gap = np.load(OUT / f"gaps_{opt['gaps']}_{m}_{j}.npz")['gap'].astype(int); c, info = clues(m, j, gap, hids, opt['passes'], int(opt['nbin']), opt['fill']); np.save(OUT / f"clue8{opt['tag']}_{opt['gaps']}_{opt['passes']}_{m}_{j}.npy", c)
        print(f'{m} recording {j} {opt["tag"]}: character mean, filled, all features, ridge, smoothed only, ridge {info} | {time.time() - t0:.0f}s', flush=True)
