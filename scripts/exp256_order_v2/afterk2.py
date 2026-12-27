"""EXP264, second version (afterk2.py; the first is afterk.py): the after-effect is first PREDICTED from the usual responses of the character before (ridge over all recordings together, characters before in five folds), from its
product with the usual response to the character shown (adaptation of a unit), and only what is left is averaged over the trials that follow the same character.
clueG columns: 0 whole prediction, 1 regression only, 2 template of the rest only, 3 whole prediction with the usual response of the NETWORK-free mean left out of the correction term.
EXP264: what a character leaves behind in the NEXT trial, as an average over all trials that follow it (five passes, four recordings: up to 19 other trials), as a clue for the place of a hidden trial.
Parts of the window: 0-25-50-75-100-150-250 ms. rest = square root of counts - usual count for the character shown (known trials of the recording, leave one out, shrunk with the other recordings by clues7-like weights).
after[k] = mean rest of the trials whose predecessor is k, the judged place left out in ALL recordings (same place = same picture before AND now, that is another effect; it is judged on its own as 'same').
Reports the share of the rest explained per part, and saves a likelihood ratio: clueF_p2_t2_{mouse}_{recording}.npy columns 0 after-effect, 1 after-effect in the first 100 ms only, 2 two characters back.     usage: afterk2.py mouse [real: gaps=q3 passes=t3 tag=]"""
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

Es, Ms = sum(E.values()), sum(M.values()); fold = np.random.default_rng(0).integers(0, 5, G)
MU = np.mean([MEAN[i] - MEAN[i].mean(0) for i in MEAN], 0); MU /= MU.std(0).mean(); U3 = MU.reshape(G, nu, NP)


def reg(N_, inter=True):
    """prediction of the mean rest at every place from the character before, cross-fitted over the characters before"""
    g = np.nonzero((N_ >= 0) & (Ms > 0))[0]; k = N_[g]; Y = Es[g] / Ms[g][:, None]; w = Ms[g]; al = np.nonzero(N_ >= 0)[0]
    def Z(q):
        a = MU[N_[q]]; b = [a]
        if inter: l, c = U3[N_[q]], U3[q % G]; b += [l[:, :, 4:].mean(2) * c[:, :, :4].mean(2), l[:, :, 4:].mean(2) * c[:, :, 4:].mean(2), l.mean(2)**2]
        return np.concatenate(b, 1)
    A = Z(g); mu, sd = A.mean(0), A.std(0); A = (A - mu) / sd; f = fold[k]; AA = [(A[f == q] * w[f == q][:, None]).T @ A[f == q] for q in range(5)]; AY = [(A[f == q] * w[f == q][:, None]).T @ Y[f == q] for q in range(5)]; best = None
    for l in (3e3, 1e4, 3e4, 1e5, 3e5):
        P = np.zeros_like(Y); W = []
        for q in range(5): W.append(np.linalg.solve(sum(AA) - AA[q] + l * np.eye(len(mu)), sum(AY) - AY[q]).astype('f4')); P[f == q] = A[f == q] @ W[q]
        r = (w[:, None] * (Y - P)**2).sum(0).reshape(nu, NP).sum(0); t = (w[:, None] * Y**2).sum(0).reshape(nu, NP).sum(0); s = 1 - r.sum() / t.sum()
        if best is None or s > best[0]: best = (s, l, W, 1 - r / t)
    o = np.zeros((5 * G, F), 'f4'); B = ((Z(al) - mu) / sd).astype('f4')
    for q in range(5): h = fold[N_[al]] == q; o[al[h]] = B[h] @ best[2][q]
    return o, best[1], best[3]


RG, l1, sh1 = reg(PV); print(f'{m}: rests averaged over the recordings, share explained by the character before (new characters) per part {np.round(100 * sh1, 2)}% (ridge {l1:g})', flush=True)
g = np.nonzero(PV >= 0)[0]; left = {i: (E[i] - RG * M[i][:, None]) for i in E}; Ls = sum(left.values()); S, W = np.zeros((G, F), 'f4'), np.zeros(G, 'f4'); np.add.at(S, PV[g], Ls[g]); np.add.at(W, PV[g], Ms[g]); TP, w = np.zeros((5 * G, F), 'f4'), np.zeros(5 * G, 'f4'); TP[g] = S[PV[g]] - Ls[g]; w[g] = W[PV[g]] - Ms[g]; TP /= (w + 4.)[:, None]
for j in range(1, 5):
    kn = (M[j] > 0) & (PV >= 0); gap = np.load(OUT / f"gaps_{opt['gaps']}_{m}_{j}.npz")['gap'].astype(int); n = len(gap); xt = np.concatenate([Tt[j], X[j][hids[j], 3]]) if len(hids[j]) else Tt[j]; assert len(xt) == n; out = np.zeros((n, gap.shape[1], 4), 'f4'); e2 = E[j].reshape(5 * G, nu, NP)
    a, b = RG.reshape(5 * G, nu, NP), TP.reshape(5 * G, nu, NP); BB = np.zeros((2, NP))
    for q in range(NP): A = np.stack([a[kn][:, :, q].ravel(), b[kn][:, :, q].ravel()], 1).astype('f8'); BB[:, q] = np.linalg.solve(A.T @ A + 1e-3 * np.eye(2), A.T @ e2[kn][:, :, q].ravel())
    Pa, Pb = (a * BB[0]).reshape(5 * G, F).astype('f4'), (b * BB[1]).reshape(5 * G, F).astype('f4'); P = Pa + Pb; sh = lambda q: np.round(100 * (1 - ((e2[kn] - q.reshape(5 * G, nu, NP)[kn])**2).sum((0, 1)) / (e2[kn]**2).sum((0, 1))), 2)
    R = E[j][kn] - P[kn]; V = R.T @ R / len(R); Vi = np.linalg.inv(.9 * V + .1 * np.diag(np.diag(V))).astype('f4')
    for c, Q_ in enumerate((P, Pa, Pb)):
        Q = Q_ @ Vi; b_ = -.5 * (Q * Q_).sum(1) - (np.tile(MEAN[j], (5, 1)) * Q).sum(1)
        for a_ in range(0, n, 512): out[a_:a_ + 512, :, c] = np.einsum('nf,ngf->ng', xt[a_:a_ + 512], Q[gap[a_:a_ + 512]]) + b_[gap[a_:a_ + 512]]
    np.save(OUT / f"clueG{opt.get('tag', '')}_{opt['gaps']}_{opt['passes']}_{m}_{j}.npy", out); print(f'{m} recording {j}: slopes regression {np.round(BB[0], 2)} template {np.round(BB[1], 2)}; share explained per part, regression {sh(Pa)}, template {sh(Pb)}, both {sh(P)}% | {time.time() - t0:.0f}s', flush=True)
