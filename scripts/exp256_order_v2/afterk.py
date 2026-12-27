"""EXP264: what a character leaves behind in the NEXT trial, as an average over all trials that follow it (five passes, four recordings: up to 19 other trials), as a clue for the place of a hidden trial.
Parts of the window: 0-25-50-75-100-150-250 ms. rest = square root of counts - usual count for the character shown (known trials of the recording, leave one out, shrunk with the other recordings by clues7-like weights).
after[k] = mean rest of the trials whose predecessor is k, the judged place left out in ALL recordings (same place = same picture before AND now, that is another effect; it is judged on its own as 'same').
Reports the share of the rest explained per part, and saves a likelihood ratio: clueF_p2_t2_{mouse}_{recording}.npy columns 0 after-effect, 1 after-effect in the first 100 ms only, 2 two characters back.     usage: afterk.py mouse"""
import sys, time
import numpy as np
from nce import OUT
from passchain import G
from clues6 import CH, DATA
from clues7 import sets
t0 = time.time(); m = sys.argv[1]; opt = dict(gaps='p2', passes='t2'); opt.update(q.split('=') for q in sys.argv[2:]); nu = {'mice1': 134, 'mice2': 78}[m]; ED = np.array([0, 25, 50, 75, 100, 150, 250]) * 30; NP = len(ED) - 1; hids = sets(m, opt['gaps'])
PV, P2 = np.full(5 * G, -1), np.full(5 * G, -1)
for p, ch in CH: PV[p * G + ch[1:]] = ch[:-1]; P2[p * G + ch[2:]] = ch[:-2]


def parts(f):
    d = np.load(DATA + f); tp, u, s = d['trial_ptr'], d['unit_index'].astype('i8'), d['spike_samples'].astype('i8'); nt = len(tp) - 1; X = np.zeros((nt, nu * NP), 'f4'); np.add.at(X, (np.repeat(np.arange(nt), np.diff(tp)), u * NP + np.searchsorted(ED[1:-1], s, 'right')), 1); return np.sqrt(X), (d['target'] if 'target' in d.files else None)


X, KN, Tt = {}, {}, {}
for i in range(1, 5): x, tg = parts(f'train/{m}/session{i}.npz'); X[i] = x[np.argsort(tg, kind='stable')].reshape(G, 4, -1); k = np.ones((G, 4), bool); k[hids[i], 3] = False; KN[i] = k; Tt[i], _ = parts(f'test/task3/{m}/session{i}.npz')
E, M, MEAN = {}, {}, {}
for j in range(1, 5):
    k = KN[j]; tot = (X[j] * k[:, :, None]).sum(1); nk = k.sum(1); other = np.stack([(X[i] * KN[i][:, :, None]).sum(1) / KN[i].sum(1)[:, None] for i in range(1, 5) if i != j], 2); loo = (tot[:, None] - X[j]) / (nk[:, None, None] - 1); c, r = np.nonzero(k); y = X[j][c, r]; F = y.shape[1]; B = np.zeros((F, 5), 'f4')
    for f in range(F): A = np.c_[loo[c, r, f], other[c, f], np.ones(len(c))].astype('f8'); H = A.T @ A; H[np.diag_indices(4)] += 1e-3 * len(c); B[f] = np.linalg.solve(H, A.T @ y[:, f])
    pr = lambda own, c_: own * B[:, 0] + (other[c_] * B[:, 1:4]).sum(2) + B[:, 4]
    e = y - pr(loo[c, r], c); MEAN[j] = pr(tot / nk[:, None], np.arange(G)); post = np.load(OUT / f"passes_{opt['passes']}_{m}.npz")[f'post{j}']; p, ok = post[c, r].argmax(1), post[c, r].max(1) > .8; E[j], M[j] = np.zeros((5 * G, F), 'f4'), np.zeros(5 * G, 'f4'); E[j][p[ok] * G + c[ok]] = e[ok]; M[j][p[ok] * G + c[ok]] = 1
AFT = {}
for name, N_ in (('one back', PV), ('two back', P2)):
    S, W = np.zeros((G, F), 'f4'), np.zeros(G, 'f4'); g = np.nonzero(N_ >= 0)[0]; Es, Ms = sum(E.values()), sum(M.values()); np.add.at(S, N_[g], Es[g]); np.add.at(W, N_[g], Ms[g]); a, w = np.zeros((5 * G, F), 'f4'), np.zeros(5 * G, 'f4'); a[g] = S[N_[g]] - Es[g]; w[g] = W[N_[g]] - Ms[g]; AFT[name] = (a, w)          # the place itself left out in all recordings
SAME = {j: (sum(E[i] for i in range(1, 5) if i != j), sum(M[i] for i in range(1, 5) if i != j)) for j in range(1, 5)}
for j in range(1, 5):
    kn = M[j] > 0; line = []; gap = np.load(OUT / f"gaps_{opt['gaps']}_{m}_{j}.npz")['gap'].astype(int); n = len(gap); xt = np.concatenate([Tt[j], X[j][hids[j], 3]]) if len(hids[j]) else Tt[j]; assert len(xt) == n; out = np.zeros((n, gap.shape[1], 3), 'f4'); Pn = {}
    for name, (a, w) in list(AFT.items()) + [('same place', SAME[j])]:
        use = kn & (w > 2 if name != 'same place' else w > 0); best = np.zeros((nu, NP)); pred = np.zeros((5 * G, F), 'f4'); sh = np.zeros(NP); lam = 4.
        q = a / (w + lam)[:, None]; e2 = E[j].reshape(5 * G, nu, NP); q3 = q.reshape(5 * G, nu, NP); num, den = (e2[use] * q3[use]).sum(0), (q3[use]**2).sum(0); beta = num.sum(0) / den.sum(0); bu = (num + 200 * beta * den.mean(0) / den.mean(0).mean() * 0 + beta * den.mean(0)) / (den + den.mean(0))          # slope per part, per unit shrunk to it
        pred = (q3 * bu).reshape(5 * G, F); half = np.arange(5 * G) % 2 == 0; r0 = e2[use]; r1 = r0 - q3[use] * beta; sh = 1 - (r1**2).sum((0, 1)) / (r0**2).sum((0, 1)); line.append(f'{name}: trials {w[use].mean():.1f}, slope {np.round(beta, 2)}, share explained per part {np.round(100 * sh, 2)}%'); Pn[name] = pred
    R = E[j][kn] - Pn['one back'][kn]; V = R.T @ R / len(R); Vi = np.linalg.inv(.9 * V + .1 * np.diag(np.diag(V))).astype('f4'); early = np.tile(np.arange(NP) < 4, nu)
    for c, P in enumerate((Pn['one back'], Pn['one back'] * early, Pn['two back'])):
        Q = P @ Vi; b = -.5 * (Q * P).sum(1) - (np.tile(MEAN[j], (5, 1)) * Q).sum(1)
        for a in range(0, n, 512): out[a:a + 512, :, c] = np.einsum('nf,ngf->ng', xt[a:a + 512], Q[gap[a:a + 512]]) + b[gap[a:a + 512]]
    np.save(OUT / f"clueF_{opt['gaps']}_{opt['passes']}_{m}_{j}.npy", out); print(f'{m} recording {j} | ' + ' | '.join(line) + f' | {time.time() - t0:.0f}s', flush=True)
