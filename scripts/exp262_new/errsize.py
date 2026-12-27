"""EXP262: is the error of the response model the same size for all pictures (assumed so far), or smaller for simple, light ones? Training characters only, each predicted by models that never saw it (oofu).
Error energy of a character = residual in units of the error covariance (model + trial noise), 1 = as assumed. Against ink, height x width, size of the predicted response; size fitted on half of the characters, judged on the other half in nats.
usage: errsize.py mouse"""
import sys
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
m = sys.argv[1]
d = data(m, 6, '_famb', 300, .5, None, 'oofu')
o = np.load(T / f'oofu_{m}.npz'); ids = np.setdiff1d(o['ids'], d['held'])
r, H, noise, K = d['res'], d['H'], d['noise'], d['K']
r = r - r.mean(0)
P = d['P'][ids]
img = np.load(T / 'pool.npz')['images'][:2748][ids] >= 128
ink = img.mean((1, 2))
C, N = H @ H.T, np.diag(noise**2 / K)
S = C + N; A = np.linalg.inv(S)
M = len(S)
t = ((r @ A) * r).sum(1) / M
al = np.trace(A @ C) / M                                                      # share of the model's error in the assumed total
pn = (P**2 * np.diag(A)).sum(1); pn /= pn.mean()
print(f'{m}: {len(ids)} characters, {M} directions, mean energy {t.mean():.3f}, spread {t.std():.3f} (pure chance {np.sqrt(2 / M):.3f}, or more with uneven directions); model error is {al:.0%} of the assumed total')
def tab(n, x):
    q = np.quantile(x + 1e-9 * np.arange(len(x)), np.linspace(0, 1, 9)); b = np.clip(np.searchsorted(q, x + 1e-9 * np.arange(len(x)), 'right') - 1, 0, 7)
    print(f'   by {n:28s} ' + ' '.join(f'{x[b == k].mean():.3f}:{t[b == k].mean():.2f}' for k in range(8)) + f' | rank correlation {np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(t)))[0, 1]:+.2f}')
tab('ink', ink); tab('size of the prediction', pn)
hw = np.array([np.ptp(np.nonzero(v.any(1))[0]) * np.ptp(np.nonzero(v.any(0))[0]) for v in img]) / 48**2
tab('height x width', hw)
Y = d['Y'][ids]; tab('size of the measured response', (Y**2 * np.diag(A)).sum(1) / (Y**2 * np.diag(A)).sum(1).mean())
# scale of the model error as a line in log terms of ink and prediction size; likelihood of the other half with S_i = s_i C + N in the joint eigenbasis
L = np.linalg.cholesky(N + 1e-9 * np.eye(M)); Li = np.linalg.inv(L); w, V = np.linalg.eigh(Li @ C @ Li.T); w = w.clip(0)
z = (r @ Li.T) @ V
from scipy.optimize import minimize
half = np.random.default_rng(0).permutation(len(ids)) % 2
one, lp, li = np.ones(len(ids)), np.log(pn), np.log(ink / ink.mean())
# name: (features of the model error's log size, features of the trial noise's log size)
F = {'one size for all': (np.c_[one], np.c_[0 * one]), 'model error by prediction': (np.c_[one, lp], np.c_[0 * one]), 'model error by ink': (np.c_[one, li], np.c_[0 * one]),
     'noise by prediction': (np.c_[one], np.c_[one, lp]), 'both by prediction': (np.c_[one, lp], np.c_[one, lp]), 'both by prediction + ink': (np.c_[one, lp, li], np.c_[one, lp, li])}
def nll(b, X, k):
    a = X[0].shape[1]
    s, n = np.exp((X[0][k] @ b[:a]).clip(-3, 3))[:, None], np.exp((X[1][k] @ b[a:]).clip(-2, 2))[:, None]
    v = s * w + n
    return .5 * (z[k]**2 / v + np.log(v)).sum(1)
base = None
for n, X in F.items():
    v = np.zeros(len(ids)); B = []; q = X[0].shape[1] + X[1].shape[1]
    for h in (0, 1):
        f = lambda b: nll(b, X, half != h).mean() + 1e-4 * (b**2).sum()
        b = minimize(f, np.zeros(q), method='BFGS').x
        v[half == h] = -nll(b, X, half == h); B.append(b.round(2).tolist())
    base = v if base is None else base
    e = v - base
    print(f'   {n:26s} {B[0]} {B[1]}: other half {e.mean():+.2f} +- {e.std() / len(e)**.5:.2f} nats per character')
