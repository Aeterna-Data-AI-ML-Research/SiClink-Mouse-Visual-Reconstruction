"""EXP264: clues about WHEN a trial was recorded, for use INSIDE the one-to-one matching (assign6.py). Older tests added them on top of the finished decode (timeterm.py, state.py) and saw nothing;
the cut clue had shown the same and then gave +1.3% of the trials inside the matching.
rest of a trial at a place = its unit counts (square roots, two halves of the window) - mean of the known trials of the place's character.
columns: 0 log P(pass of the place | rest) of a linear classifier; then for each tau: likelihood ratio of the rest under the state of the known trials around the place (weight exp(-d / tau), the place itself left out).
Everything is learned from known trials of the same recording; hidden rehearsal trials are never used as known ones."""
import numpy as np
from scipy.ndimage import convolve1d
from nce import OUT
from passchain import G
DATA, TAUS = '/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/', (1, 3, 10, 40, 150)


def counts(f, nu, NBIN):
    d = np.load(DATA + f); tp, u, s = d['trial_ptr'], d['unit_index'].astype('i8'), d['spike_samples'].astype('i8'); nt = len(tp) - 1
    X = np.zeros((nt, nu * NBIN), 'f4'); np.add.at(X, (np.repeat(np.arange(nt), np.diff(tp)), u * NBIN + np.minimum(s * NBIN // 7500, NBIN - 1)), 1)
    return np.sqrt(X), (d['target'] if 'target' in d.files else None)


def known(m, j, hid, passes, NBIN=2):
    """counts of the known trials, their rests laid out by place, and the counts of the trials to be placed"""
    nu = {'mice1': 134, 'mice2': 78}[m]
    X, tg = counts(f'train/{m}/session{j}.npz', nu, NBIN); Xc = X[np.argsort(tg, kind='stable')].reshape(G, 4, -1); T, _ = counts(f'test/task3/{m}/session{j}.npz', nu, NBIN); assert len(T) == G
    kn = np.ones((G, 4), bool); kn[hid, 3] = False
    nk, tot = kn.sum(1), (Xc * kn[:, :, None]).sum(1); mean = tot / nk[:, None]; loo = Xc - (tot[:, None] - Xc) / (nk[:, None, None] - 1)
    post = np.load(OUT / f'passes_{passes}_{m}.npz')[f'post{j}']; ps, sure = post.argmax(2), post.max(2) > .8; use = kn & sure; E, M = np.zeros((5, G, X.shape[1]), 'f4'), np.zeros((5, G), 'f4')
    c, k = np.nonzero(use); E[ps[c, k], c] = loo[c, k]; M[ps[c, k], c] = 1
    return Xc, mean, loo, use, ps, E, M, np.concatenate([T, Xc[hid, 3]])


def chains():
    J = np.load(OUT / 'joint_g3r.npz'); nxt = np.where(J['p'] > .5, J['j'], -1).astype(int); o = []
    for p in range(5):
        prev = np.zeros(G, bool); prev[nxt[p][nxt[p] >= 0]] = True; seen = np.zeros(G, bool)
        for s in np.flatnonzero(~prev):
            c, ch = s, []
            while c >= 0 and not seen[c]: seen[c] = True; ch.append(c); c = nxt[p, c]
            o.append((p, np.array(ch)))
    return o


def clues(m, j, gap, hid, passes, NBIN=2):
    Xc, mean, loo, use, ps, E, M, xt = known(m, j, hid, passes, NBIN); n = len(gap); assert n == len(xt)
    F, y = loo[use], ps[use]; mu, sd = F.mean(0), F.std(0) + 1e-6; A = np.c_[(F - mu) / sd, np.ones(len(F), 'f4')].astype('f4'); Y = np.eye(5, dtype='f4')[y]; W = np.zeros((A.shape[1], 5), 'f4')
    for _ in range(300): S = A @ W; S -= S.max(1, keepdims=True); Pr = np.exp(S); Pr /= Pr.sum(1, keepdims=True); W -= .5 * (A.T @ (Pr - Y) / len(A) + 2e-3 * W)
    cg, pg = gap % G, gap // G; out = np.zeros((n, gap.shape[1], 1 + len(TAUS)), 'f4')
    S = ((xt - mu) / sd @ W[:-1] + W[-1])[:, None] - (mean / sd @ W[:-1])[cg]; S -= S.max(2, keepdims=True); lp = S - np.log(np.exp(S).sum(2, keepdims=True)); out[:, :, 0] = np.take_along_axis(lp, pg[:, :, None], 2)[:, :, 0]
    even = np.arange(G) % 2 == 0; info = []
    for t, tau in enumerate(TAUS):
        K = int(min(5 * tau, 600)); w = np.exp(-np.abs(np.arange(-K, K + 1)) / tau).astype('f4'); w[K] = 0; St = np.zeros_like(E)
        for p, ch in CH:
            if len(ch) > 2: a, b = convolve1d(E[p, ch], w, axis=0, mode='constant'), convolve1d(M[p, ch], w, mode='constant'); St[p, ch] = a / np.maximum(b, 1e-6)[:, None] * (b > 1e-6)[:, None]
        k = M > 0; coef = np.clip((St[k] * E[k]).sum(0) / ((St[k]**2).sum(0) + 1e-9), 0, None); St *= coef; v = (E[k] - St[k]).var(0) + 1e-6; info.append(1 - ((E[k] - St[k])**2).sum() / (E[k]**2).sum())
        St = St.reshape(5 * G, -1)
        for a in range(0, n, 256):                                             # sum over features of (rest * state - state^2 / 2) / v, rest = trial - mean of the character
            s_ = St[gap[a:a + 256]]; sv = s_ / v; out[a:a + 256, :, 1 + t] = np.einsum('nf,ngf->ng', xt[a:a + 256], sv) - ((mean[cg[a:a + 256]] + s_ / 2) * sv).sum(2)
    return out, info


CH = chains()
