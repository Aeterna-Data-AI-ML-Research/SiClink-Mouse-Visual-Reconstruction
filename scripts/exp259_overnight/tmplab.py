"""EXP259: how close does each picture model get to a character's true response? Bench for templates.
Data: single trials without the effect of their neighbours, noise white (first part of t3gp.py). Templates from repeats 0-2 and a picture kernel, judged on repeat 3 of the known trials.
Energy explained = 2 <trial, template> - |template|^2, average over trials. Ceiling = <average of repeats 0-2, repeat 3>, which is the energy of the true response (noise is independent).
usage: tmplab.py mouse [extra=file.npz]       extra: more features, one array per model with keys {mouse}_*"""
import sys
from pathlib import Path
import numpy as np
m = sys.argv[1]
opt_ = dict(q.split('=') for q in sys.argv[2:])
sys.argv = ['t3gp.py', m, 'reh', 'g3h', 'none']
src = (Path(__file__).resolve().parent / 't3gp.py').read_text().split('# ---- unknown trials')[0]
exec(compile(src, 't3gp_head', 'exec'))
tr, te = rep < 3, rep == 3
n = np.bincount(cha[tr], minlength=G)
A = np.zeros((G, D))
np.add.at(A, cha[tr], Zw[tr])
A /= n.clip(1)[:, None]
Zt, ct = Zw[te], cha[te]
Zt = Zt - Zt.mean(0)
A = A - A.mean(0)
ceil = (A[ct] * Zt).sum(1)
sess = rows[0][te]
print(f'{m}: ceiling {ceil.mean():.3f} +- {ceil.std() / len(ceil)**.5:.3f}; by recording {[round(float(ceil[sess == a].mean()), 2) for a in range(4)]}')
cp = np.load(R / 'runs/exp259_overnight/crosspred.npz')


def lin(q):
    q = q - q.mean(0)
    k = q @ q.T
    return k / np.trace(k) * G


KS = {'pixels': Kf, 'NeuroCLIP sd1': rbf((V[0] - V[0].mean(0)) / V[0].std()), 'NeuroCLIP sd0': rbf((V[1] - V[1].mean(0)) / V[1].std())}
for s in ('0', '1'):
    c = cp[f'{m}_{s}'].astype('f8')
    KS[f'CrossMouse sd{s}'] = rbf((c - c.mean(0)) / c.std())
if 'extra' in opt_:
    z_ = np.load(opt_['extra'])
    for k in z_.files:
        if k.startswith(m):
            c = z_[k].astype('f8')
            KS[k] = rbf((c - c.mean(0)) / c.std())
noise = np.diag(1. / n.clip(.01))
sig_ = ceil.mean() / D


def energy(K, own, s):
    T = ((1 - own) * K + own * np.eye(G)) * s * sig_
    t = T @ np.linalg.solve(T + noise, A)
    return float((2 * (Zt * t[ct]).sum(1) - (t[ct]**2).sum(1)).mean()), t


def best(K):
    return max((energy(K, own, s)[0], own, s) for own in (.05, .15) for s in (.5, 1.))


g = max(float((2 * h * (Zt * A[ct]).sum(1) - (h * A[ct])**2 @ np.ones(D)).mean()) for h in (.1, .2, .3, .4))
print(f'   plain average, shrunk: {g:.3f} = {g / ceil.mean():.1%}')
for k, K in KS.items():
    e = best(K)
    print(f'   {k:15s} {e[0]:.3f} = {e[0] / ceil.mean():.1%}  (own part {e[1]}, strength {e[2]})', flush=True)
# add models one at a time, equal steps of weight
names = list(KS)
W_ = {k: 0. for k in names}
cur, step = 0., 1.
for it in range(9):
    c = [(best(sum((W_[q] + (q == k)) * KS[q] for q in names) / (sum(W_.values()) + 1))[0], k) for k in names]
    e, k = max(c)
    if e < cur + .004:
        break
    cur, W_[k] = e, W_[k] + 1
    print(f'   greedy {it+1}: + {k} -> {e:.3f} = {e / ceil.mean():.1%}', flush=True)
