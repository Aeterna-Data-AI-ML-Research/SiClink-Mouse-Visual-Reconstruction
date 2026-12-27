"""EXP264: clues6.py made better. (1) The usual response to a character comes from ALL recordings of the mouse (same units; weights per unit fitted), not only from 3 or 4 trials of the same recording.
(2) The state at a place is predicted by a ridge from the smoothed rests of all units around it (five time scales side by side), and the rest is judged with the full covariance of the units, not unit by unit.
columns: 0 log P(pass | rest); 1 likelihood ratio of the state prediction; 2 the same without the two direct neighbours.   Learned from known trials only. usage as a script: quality at the true place, clues7.py mouse [nbin=2]"""
import sys
import numpy as np
from scipy.ndimage import convolve1d
from nce import OUT
from passchain import G
from clues6 import counts, CH
TAUS = (1, 3, 10, 40, 150)


def hidden(m, i): return np.sort(np.random.default_rng(10 * int(m[-1]) + i).permutation(G)[:HN[m][i]]) if i in HN[m] else None


HN = {m: {} for m in ('mice1', 'mice2')}


def rests(m, j, hids, passes, NBIN):
    """hids: {recording: hidden characters} (empty arrays for the real data)"""
    nu = {'mice1': 134, 'mice2': 78}[m]; X, KN = {}, {}
    for i in range(1, 5):
        x, tg = counts(f'train/{m}/session{i}.npz', nu, NBIN); X[i] = x[np.argsort(tg, kind='stable')].reshape(G, 4, -1); k = np.ones((G, 4), bool); k[hids[i], 3] = False; KN[i] = k
    T, _ = counts(f'test/task3/{m}/session{j}.npz', nu, NBIN); F = X[j].shape[2]
    other = np.stack([(X[i] * KN[i][:, :, None]).sum(1) / KN[i].sum(1)[:, None] for i in range(1, 5) if i != j], 2)                     # [G, F, 3]
    k, tot = KN[j], (X[j] * KN[j][:, :, None]).sum(1); nk = k.sum(1); own = tot / nk[:, None]; loo = (tot[:, None] - X[j]) / (nk[:, None, None] - 1)
    c, r = np.nonzero(k); y = X[j][c, r]; B = np.zeros((F, 5), 'f4')
    for f in range(F):                                                         # per unit and half: trial from the other trials of the recording and the three other recordings
        A = np.c_[loo[c, r, f], other[c, f], np.ones(len(c))].astype('f8'); H = A.T @ A; H[np.diag_indices(4)] += 1e-3 * len(c); B[f] = np.linalg.solve(H, A.T @ y[:, f])
    pred = lambda own_, c_: own_ * B[:, 0] + (other[c_] * B[:, 1:4]).sum(2) + B[:, 4]
    E1 = y - pred(loo[c, r], c); mean = pred(own, np.arange(G)); post = np.load(OUT / f'passes_{passes}_{m}.npz')[f'post{j}']; p, sure = post[c, r].argmax(1), post[c, r].max(1) > .8
    E, M = np.zeros((5, G, F), 'f4'), np.zeros((5, G), 'f4'); E[p[sure], c[sure]] = E1[sure]; M[p[sure], c[sure]] = 1
    return E, M, mean, np.concatenate([T, X[j][hids[j], 3]]), 1 - (E1**2).sum() / ((y - y.mean(0))**2).sum()


def smooth(E, M, skip):
    S = []
    for tau in TAUS:
        K = max(int(min(5 * tau, 600)), skip + 1); d = np.abs(np.arange(-K, K + 1)); w = np.where(d > skip, np.exp(-(d - skip) / tau), 0).astype('f4'); St = np.zeros_like(E)
        for p, ch in CH:
            if len(ch) > 2 * skip + 2: a, b = convolve1d(E[p, ch], w, axis=0, mode='constant'), convolve1d(M[p, ch], w, mode='constant'); St[p, ch] = a / (b + 1.)[:, None]     # + 1: a shrunk mean, sure only with several neighbours
        S.append(St)
    return np.concatenate(S, 2).reshape(5 * G, -1)


def state(E, M, skip, lam=(30., 100., 300., 1000., 3000.)):
    """-> predicted rest at every place, inverse covariance of what stays, share explained out of fold"""
    S = smooth(E, M, skip); sd = S.std(0) + 1e-6; S = S / sd; k = M.reshape(-1) > 0; Y = E.reshape(5 * G, -1); fold = np.zeros(5 * G, int); q = 0
    for p, ch in CH: fold[p * G + ch] = (q + np.arange(len(ch)) // 100) % 5; q += 1
    A = [S[k & (fold == f)].T @ S[k & (fold == f)] for f in range(5)]; C = [S[k & (fold == f)].T @ Y[k & (fold == f)] for f in range(5)]; best = None
    for l in lam:
        R = np.zeros_like(Y)
        for f in range(5): W = np.linalg.solve(sum(A) - A[f] + l * np.eye(len(A[0])), sum(C) - C[f]); h = k & (fold == f); R[h] = Y[h] - S[h] @ W
        s = 1 - (R[k]**2).sum() / (Y[k]**2).sum()
        if best is None or s > best[0]: best = (s, l, R[k])
    s, l, R = best; W = np.linalg.solve(sum(A) + l * np.eye(len(A[0])), sum(C)); V = R.T @ R / len(R); V = .95 * V + .05 * np.diag(np.diag(V))
    return (S @ W).astype('f4'), np.linalg.inv(V).astype('f4'), s, l


def clues(m, j, gap, hids, passes, NBIN=2):
    E, M, mean, xt, r0 = rests(m, j, hids, passes, NBIN); n = len(gap); assert n == len(xt); k = M.reshape(-1) > 0; F = E.reshape(5 * G, -1)[k]; y = np.repeat(np.arange(5), G)[k]
    mu, sd = F.mean(0), F.std(0) + 1e-6; A = np.c_[(F - mu) / sd, np.ones(len(F), 'f4')].astype('f4'); Y = np.eye(5, dtype='f4')[y]; W = np.zeros((A.shape[1], 5), 'f4')
    for _ in range(300): S = A @ W; S -= S.max(1, keepdims=True); Pr = np.exp(S); Pr /= Pr.sum(1, keepdims=True); W -= .5 * (A.T @ (Pr - Y) / len(A) + 2e-3 * W)
    cg, pg = gap % G, gap // G; out = np.zeros((n, gap.shape[1], 3), 'f4'); S = ((xt - mu) / sd @ W[:-1] + W[-1])[:, None] - (mean / sd @ W[:-1])[cg]; S -= S.max(2, keepdims=True)
    lp = S - np.log(np.exp(S).sum(2, keepdims=True)); out[:, :, 0] = np.take_along_axis(lp, pg[:, :, None], 2)[:, :, 0]; info = [round(float(r0), 4)]
    for c, skip in ((1, 0), (2, 1)):
        P, Vi, s, l = state(E, M, skip); info += [round(float(s), 4), l]; Q = P @ Vi; b = -.5 * (Q * P).sum(1) - (np.tile(mean, (5, 1)) * Q).sum(1)     # rest * V^-1 * state - state V^-1 state / 2
        for a in range(0, n, 512): out[a:a + 512, :, c] = np.einsum('nf,ngf->ng', xt[a:a + 512], Q[gap[a:a + 512]]) + b[gap[a:a + 512]]
    return out, info


def sets(m, gaps, real=False):
    o = {}
    for i in range(1, 5): n = len(np.load(OUT / f'gaps_{gaps}_{m}_{i}.npz')['gap']) - G; o[i] = np.sort(np.random.default_rng(10 * int(m[-1]) + i).permutation(G)[:n]) if n else np.zeros(0, int)
    return o


if __name__ == '__main__':
    m = sys.argv[1]; opt = dict(nbin='2', gaps='p2', passes='t2', rec='1,2,3,4'); opt.update(q.split('=') for q in sys.argv[2:]); J = np.load(OUT / 'joint_g3r.npz'); nm = [str(x) for x in J['names']]; hids = sets(m, opt['gaps'])
    lme = lambda a: np.log(np.exp(a - a.max(1, keepdims=True)).mean(1)) + a.max(1)
    for j in [int(x) for x in opt['rec'].split(',')]:
        gap = np.load(OUT / f"gaps_{opt['gaps']}_{m}_{j}.npz")['gap'].astype(int); c, info = clues(m, j, gap, hids, opt['passes'], int(opt['nbin'])); h = hids[j]; tp = J['post'][nm.index(f'{m}_{j}')][h, 3].argmax(1); g = gap[G:]; hit = g == (tp * G + h)[:, None]; ok = hit.any(1)
        r = ' '.join(f'{np.mean((a[hit[ok]] - lme(a)) if (a := c[G:][ok][:, :, q].astype("f8")) is not None else 0) / np.log(2):+.3f}' for q in range(3)); f6 = OUT / f"clue6_{opt['gaps']}_{opt['passes']}_{m}_{j}.npy"; old = np.load(f6)[G:][ok].astype('f8') if f6.exists() else None
        print(f'{m} recording {j}: character mean explains {info[0]}, state {info[1]} (ridge {info[2]:g}), without direct neighbours {info[3]} | bits at the true place against the list: time, state, state without neighbours {r}' + ('' if old is None else ' | older clues ' + ' '.join(f'{np.mean(old[:, :, q][hit[ok]] - lme(old[:, :, q])) / np.log(2):+.3f}' for q in range(6))), flush=True)
        np.save(OUT / f"clue7_{opt['gaps']}_{opt['passes']}_{m}_{j}{'' if opt['nbin'] == '2' else '_b' + opt['nbin']}.npy", c)
