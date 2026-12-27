"""EXP264: the passes of the KNOWN trials, judged once more with the state and time clues (they had only been used to place the hidden trials).
Every known trial is scored at the five places of its character: 1 likelihood ratio of its rest under the state predicted at the place (features of clues8.py; ridge and covariance out of fold, folds are pieces of 100 places); 2 log P(pass | rest), classifier out of fold.
New belief over all ways to put the known trials of a character into different passes: a log(old) + b state + c time. Yardstick (rehearsal): belief that the true place of a hidden trial is free (truth: passes of the full run, sure ones).
usage: passstate.py mouse old=t2 gaps=p2 fill=b21h [nbin=2] [truth=t3] [save=NAME use=a,b,c] [shuffle=1 control: every trial gets the clues of another trial's rest]"""
import sys, time, itertools
import numpy as np
from nce import OUT
from passchain import G
opt = dict(old='t2', gaps='p2', fill='', nbin='2', truth='t3', save='', use='', shuffle='0'); m = sys.argv[1]; opt.update(q.split('=') for q in sys.argv[2:]); sys.argv = [sys.argv[0]]
from clues6 import CH, counts
from clues7 import sets, HN
import clues7, clues8
from clues8 import features
t0 = time.time(); NB = int(opt['nbin']); PM = np.array(list(itertools.permutations(range(5), 4))); SETS = [(p,) for p in range(5)] + list(itertools.combinations(range(5), 2))
O = np.load(OUT / f"passes_{opt['old']}_{m}.npz"); hs = sets(m, opt['gaps']); FO = np.zeros(5 * G, int); q = 0
for p, ch in CH: FO[p * G + ch] = (q + np.arange(len(ch)) // 100) % 5; q += 1


def score(j):
    """[character, repeat, pass, 2]"""
    nu = {'mice1': 134, 'mice2': 78}[m]; X, KN = {}, {}
    for i in range(1, 5): x, tg = counts(f'train/{m}/session{i}.npz', nu, NB); X[i] = x[np.argsort(tg, kind='stable')].reshape(G, 4, -1); k = np.ones((G, 4), bool); k[hs[i], 3] = False; KN[i] = k
    T, _ = counts(f'test/task3/{m}/session{j}.npz', nu, NB); F = X[j].shape[2]; other = np.stack([(X[i] * KN[i][:, :, None]).sum(1) / KN[i].sum(1)[:, None] for i in range(1, 5) if i != j], 2)
    k = KN[j]; tot = (X[j] * k[:, :, None]).sum(1); nk = k.sum(1); loo = (tot[:, None] - X[j]) / (nk[:, None, None] - 1); c, r = np.nonzero(k); y = X[j][c, r]; B = np.zeros((F, 5), 'f4')
    for f in range(F): A = np.c_[loo[c, r, f], other[c, f], np.ones(len(c))].astype('f8'); H = A.T @ A; H[np.diag_indices(4)] += 1e-3 * len(c); B[f] = np.linalg.solve(H, A.T @ y[:, f])
    pred = lambda own_, c_: own_ * B[:, 0] + (other[c_] * B[:, 1:4]).sum(2) + B[:, 4]
    E1 = y - pred(loo[c, r], c); mean = pred(tot / nk[:, None], np.arange(G)); post = O[f'post{j}'][c, r]; p, sure = post.argmax(1), post.max(1) > .8
    E, M = np.zeros((5 * G, F), 'f4'), np.zeros(5 * G, 'f4'); E[p[sure] * G + c[sure]] = E1[sure]; M[p[sure] * G + c[sure]] = 1; known = M > 0; Y = E.copy()
    if opt['fill']:
        xt = np.concatenate([T, X[j][hs[j], 3]]); z = np.load(OUT / f"gaps_{opt['fill']}_{m}_{j}.npz"); g2, p2 = z['gap'].astype(int), z['p'].astype('f4'); assert len(g2) == len(xt); i, w = np.nonzero(p2 > .1); g_ = g2[i, w]; num, den = np.zeros_like(E), np.zeros(5 * G, 'f4')
        np.add.at(num, g_, (xt[i] - mean[g_ % G]) * p2[i, w][:, None]); np.add.at(den, g_, p2[i, w]); den = den.clip(0, 1); add = ~known & (den > .1); E[add] = num[add] / den[add][:, None]; M[add] = den[add]
    S = np.concatenate(features(E.reshape(5, G, F), M.reshape(5, G), mean), 1); S = S / (S[known].std(0) + 1e-6); I = np.eye(S.shape[1], dtype='f4'); lam = 30000. if NB == 2 else 100000.
    AA = [S[known & (FO == f)].T @ S[known & (FO == f)] for f in range(5)]; CC = [S[known & (FO == f)].T @ Y[known & (FO == f)] for f in range(5)]; P = np.zeros((5 * G, F), 'f4')
    for f in range(5): h = FO == f; P[h] = S[h] @ np.linalg.solve(sum(AA) - AA[f] + lam * I, sum(CC) - CC[f])
    R = Y[known] - P[known]; V = R.T @ R / len(R); V = .95 * V + .05 * np.diag(np.diag(V)); Q = P @ np.linalg.inv(V); half = .5 * (Q * P).sum(1)
    if opt['shuffle'] == '1': E1 = E1[np.random.default_rng(3).permutation(len(E1))]
    out = np.full((G, 4, 5, 2), np.nan); pl = np.arange(5) * G + c[:, None]; out[c, r, :, 0] = np.einsum('nf,npf->np', E1, Q[pl]) - half[pl]
    mu, sd = Y[known].mean(0), Y[known].std(0) + 1e-6; yk = np.repeat(np.arange(5), G)[known]; Z = np.c_[(Y[known] - mu) / sd, np.ones(known.sum(), 'f4')].astype('f4'); L = np.zeros((len(c), 5)); fk = FO[known]; mine = np.where(sure, FO[p * G + c], np.arange(len(c)) % 5)
    for f in range(5):                                                         # which pass, from the rest alone; trials of the same piece are never used for each other
        W = np.zeros((Z.shape[1], 5), 'f4'); u = fk != f; A, YY = Z[u], np.eye(5, dtype='f4')[yk[u]]
        for _ in range(200): s = A @ W; s -= s.max(1, keepdims=True); e = np.exp(s); e /= e.sum(1, keepdims=True); W -= .5 * (A.T @ (e - YY) / len(A) + 2e-3 * W)
        h = mine == f; s = np.c_[(E1[h] - mu) / sd, np.ones(h.sum())] @ W; s -= s.max(1, keepdims=True); L[h] = s - np.log(np.exp(s).sum(1, keepdims=True))
    out[c, r, :, 1] = L; print(f'{m} recording {j}: rest explained {1 - (R**2).sum() / (Y[known]**2).sum():.4f}; believed place best by state {(out[c, r, :, 0].argmax(1) == p)[sure].mean():.3f}, by time {(L.argmax(1) == p)[sure].mean():.3f} of the sure trials | {time.time() - t0:.0f}s', flush=True)
    return out


def solve(j, S, a, b, c):
    X = a * np.log(O[f'post{j}'].astype('f8').clip(1e-4)); hid = ~np.isfinite(S[..., 0, 0]); X = X + b * np.nan_to_num(S[..., 0]) + c * np.nan_to_num(S[..., 1]); X[hid] = 0; s = sum(X[:, k][:, PM[:, k]] for k in range(4)); hd = hid.any(1); s = np.exp(s - s.max(1, keepdims=True)); s /= s.sum(1, keepdims=True)
    new = np.stack([np.stack([s[:, PM[:, k] == p].sum(1) for p in range(5)], 1) for k in range(4)], 1); new[hid] = 0; free = np.zeros((G, 15)); e = 10 - PM.sum(1)
    for q, S_ in enumerate(SETS):
        if len(S_) == 1: free[~hd, q] = s[~hd][:, ~(PM == S_[0]).any(1)].sum(1)
        else: free[hd, q] = s[hd][:, ((PM[:, 3] == S_[0]) & (e == S_[1])) | ((PM[:, 3] == S_[1]) & (e == S_[0]))].sum(1)
    assert np.allclose(free.sum(1), 1); return new.astype('f4'), free.astype('f4')


def judge(j, new):
    h = hs[j]; t = TR[f'post{j}'][h, 3]; f = 1 - new[h, :3].sum(1); ok = t.max(1) > .9; return np.log2(f[np.arange(len(h)), t.argmax(1)][ok].clip(1e-3))


SC = {j: score(j) for j in range(1, 5)}
if opt['save']:
    a, b, c = map(float, opt['use'].split(',')); o = {}
    for j in SC: o[f'post{j}'], o[f'free{j}'] = solve(j, SC[j], a, b, c)
    np.savez(OUT / f"passes_{opt['save']}_{m}.npz", **o); print('saved', opt['save'])
if len(hs[1]):
    TR = np.load(OUT / f"passes_{opt['truth']}_{m}.npz"); base = [judge(j, O[f'post{j}']) for j in SC]; GR = [(a, b, c) for a in (.7, .85, 1.) for b in (0, .1, .2, .35, .5, .7) for c in (0, .15, .3, .5)]
    A = {g: [judge(j, solve(j, SC[j], *g)[0]) for j in SC] for g in GR}; print('before', [round(float(v.mean()), 4) for v in base], 'mean', round(float(np.concatenate(base).mean()), 4), 'trials with a sure truth', sum(map(len, base)))
    for g in sorted(GR, key=lambda g: -np.concatenate(A[g]).mean())[:5] + [(1., 0, 0), (.85, 0, 0), (1., .2, 0), (1., 0, .3)]: print(g, [round(float(v.mean()), 4) for v in A[g]], 'mean', round(float(np.concatenate(A[g]).mean()), 4))
    pick = [max(GR, key=lambda g: np.mean([A[g][i].mean() for i in range(4) if i != j])) for j in range(4)]; d = np.concatenate([A[pick[j]][j] - base[j] for j in range(4)]); print(f'{m} chosen on the other three: {d.mean():+.4f} +- {d.std() / len(d)**.5:.4f} log2; {pick} | {time.time() - t0:.0f}s')
