"""EXP268: how well does ONE trial tell when in the session it was recorded, by kind of feature? Known trials with sure passes in their true order (chains one after another).
Every 5th trial along the order is held out; the local mean of every feature is a kernel average over the other trials (width tau places); a held-out trial is judged against the local means
at all held-out positions (Gaussian, shrunk covariance of what is left, temperature fitted on half of them). bits = log2(candidates) + mean log2 P(true position).
Feature sets: A counts per unit; B counts per unit in 5 parts; C bursts per unit (gaps under 4 ms and under 10 ms between its spikes); D spikes of different units within 1 ms (count per unit);
E latency: mean spike time per unit (0 if no spike).           usage: finger.py mouse rec [tau=15]"""
import sys, time
import numpy as np
from scipy.ndimage import gaussian_filter1d
sys.path.insert(0, '../exp256_order_v2')
from nce import OUT
from passchain import G
from clues6 import CH
D = '/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/'; m, J = sys.argv[1], int(sys.argv[2]); opt = dict(tau='15'); opt.update(q.split('=') for q in sys.argv[3:]); nu = {'mice1': 134, 'mice2': 78}[m]; t0 = time.time()
d = np.load(D + f'train/{m}/session{J}.npz'); tp, u, s, tg = d['trial_ptr'], d['unit_index'].astype('i8'), d['spike_samples'].astype('i8'), d['target']; nt = len(tp) - 1; tr = np.repeat(np.arange(nt), np.diff(tp))
o = np.argsort(tg, kind='stable').reshape(G, 4); post = np.load(OUT / f'passes_t3_{m}.npz')[f'post{J}']; ps, sure = post.argmax(2), post.max(2) > .95
at = -np.ones((5, G), int); c, r = np.nonzero(sure); at[ps[c, r], c] = o[c, r]; seq = np.concatenate([at[p, ch] for p, ch in CH]); pos = np.nonzero(seq >= 0)[0]; idx = seq[pos]; n = len(idx)
A = np.zeros((nt, nu), 'f4'); np.add.at(A, (tr, u), 1); B = np.zeros((nt, nu, 5), 'f4'); np.add.at(B, (tr, u, np.minimum(s // 1500, 4)), 1)
key = (tr * nu + u) * 8000 + s; k = np.argsort(key, kind='stable'); tr2, u2, s2 = tr[k], u[k], s[k]; same = (tr2[1:] == tr2[:-1]) & (u2[1:] == u2[:-1]); isi = s2[1:] - s2[:-1]
C = np.zeros((nt, nu, 2), 'f4'); np.add.at(C, (tr2[1:][same & (isi < 120)], u2[1:][same & (isi < 120)], 0), 1); np.add.at(C, (tr2[1:][same & (isi < 300)], u2[1:][same & (isi < 300)], 1), 1)
k = np.argsort(tr * 8000 + s, kind='stable'); tr3, u3, s3 = tr[k], u[k], s[k]; near = (tr3[1:] == tr3[:-1]) & (s3[1:] - s3[:-1] <= 30) & (u3[1:] != u3[:-1]); Dm = np.zeros((nt, nu), 'f4'); np.add.at(Dm, (tr3[1:][near], u3[1:][near]), 1); np.add.at(Dm, (tr3[:-1][near], u3[:-1][near]), 1)
E = np.zeros((nt, nu), 'f4'); np.add.at(E, (tr, u), s / 7500.); E = E / np.maximum(A, 1)
SETS = {'A counts': np.sqrt(A), 'B counts in 5 parts': np.sqrt(B).reshape(nt, -1), 'C bursts': np.sqrt(C).reshape(nt, -1), 'D synchrony': np.sqrt(Dm), 'E mean spike time': E}
SETS.update({'A+C': np.c_[SETS['A counts'], SETS['C bursts']], 'A+D': np.c_[SETS['A counts'], SETS['D synchrony']], 'A+E': np.c_[SETS['A counts'], SETS['E mean spike time']], 'B+C+D+E': np.c_[SETS['B counts in 5 parts'], SETS['C bursts'], SETS['D synchrony'], SETS['E mean spike time']]})
tau = float(opt['tau']); hold = np.arange(n) % 5 == 2; print(f'{m} rec {J}: {n} known trials in order, {hold.sum()} held out, kernel {tau} places | {time.time() - t0:.0f}s', flush=True)
grid = np.zeros(len(seq)); 
for name, F in SETS.items():
    X = F[idx]; X = (X - X[~hold].mean(0)) / (X[~hold].std(0) + 1e-6); num = np.zeros((len(seq), X.shape[1]), 'f4'); den = np.zeros(len(seq), 'f4'); num[pos[~hold]] = X[~hold]; den[pos[~hold]] = 1
    mu = gaussian_filter1d(num, tau, axis=0, mode='constant') / (gaussian_filter1d(den, tau, mode='constant')[:, None] + 1e-6)
    # what is left of the training trials (their own share taken out of the local mean, approximately) -> covariance
    w0 = 1 / (np.sqrt(2 * np.pi) * tau); dn = gaussian_filter1d(den, tau, mode='constant')[pos[~hold]]; res = (X[~hold] - mu[pos[~hold]]) / (1 - w0 / dn)[:, None]; S = res.T @ res / len(res); S = .9 * S + .1 * np.diag(np.diag(S)) + 1e-3 * np.eye(len(S)); Si = np.linalg.inv(S)
    Mh = mu[pos[hold]]; Xh = X[hold]; Q = Mh @ Si; ll = Xh @ Q.T - .5 * (Q * Mh).sum(1)[None]; tru = np.arange(len(Xh)); h = tru % 2 == 0; bits = []; right = []; near_ = []
    for fit, test in ((h, ~h), (~h, h)):
        def lp(T, q): z = ll[q] * T; z = z - z.max(1, keepdims=True); return z - np.log(np.exp(z).sum(1, keepdims=True))
        T = max((lp(T, fit)[np.arange(fit.sum()), tru[fit]].mean(), T) for T in (.05, .1, .15, .2, .3, .4, .5, .65, .8, 1.))[1]; L = lp(T, test); bits.append(L[np.arange(test.sum()), tru[test]] / np.log(2)); a = L.argmax(1); right.append(a == tru[test]); near_.append(np.abs(pos[hold][a] - pos[hold][tru[test]]) <= 100)
    b = np.concatenate(bits); print(f'{name:22s} {X.shape[1]:4d} features: bits about the time {np.log2(len(Xh)) + b.mean():.3f} +- {b.std() / len(b)**.5:.3f} of {np.log2(len(Xh)):.1f}; best guess within 100 places {100 * np.concatenate(near_).mean():.1f}% | {time.time() - t0:.0f}s', flush=True)
