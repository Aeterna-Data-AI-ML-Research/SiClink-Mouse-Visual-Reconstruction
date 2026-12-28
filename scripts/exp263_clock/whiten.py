"""EXP263: do the swings that the units share cost much, and does a decoder that knows the full trial covariance get it back? Model-free, known training trials only.
A trial (the fourth known one of each character) is named among all 2,748 characters by the nearest template (mean of the 15 other known trials: 3 of the same recording, 12 of the others).
Features: square roots of unit counts in NB parts of the window, per recording level removed. Distances:
  A  every feature scaled by its own trial spread (units taken as independent, as the networks' Poisson score does);
  B  the full covariance of the trials around their character means (fitted on trials 1 to 3 only, shrunk by SH), so shared swings count once;
  C  as B, covariance of units x units only, the same for every part of the window (fast shared swings), times a covariance of the parts.
Reported: named right, among the first ten, and d' from the mean rank. A DIAGNOSIS on this computer.      usage: whiten.py mouse [NB=5] [SH=.1]"""
import sys
import time
import numpy as np
from statistics import NormalDist
t0, m = time.time(), sys.argv[1]
NB = int(sys.argv[2]) if len(sys.argv) > 2 else 5
SH = float(sys.argv[3]) if len(sys.argv) > 3 else .1
G = 2748
Xs = []
for j in range(1, 5):
    d = np.load(f'/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/train/{m}/session{j}.npz')
    tp, u, s, tg = d['trial_ptr'], d['unit_index'].astype('i8'), d['spike_samples'].astype('i8'), d['target']
    nt, nu = len(tp) - 1, int(u.max()) + 1
    X = np.zeros((nt, nu * NB), 'f4')
    np.add.at(X, (np.repeat(np.arange(nt), np.diff(tp)), u * NB + np.minimum(s * NB // 7500, NB - 1)), 1)
    X = np.sqrt(X)
    Xc = X[np.argsort(tg, kind='stable')].reshape(G, 4, -1)
    Xs.append((Xc - Xc[:, :3].mean((0, 1))).astype('f8'))
Xs = np.stack(Xs)
F = Xs.shape[3]
z = NormalDist().inv_cdf
print(f'{m}: {nu} units, {F} features (NB {NB}), shrink {SH} | {time.time() - t0:.0f}s', flush=True)


def name(test, tmpl):
    d2 = (tmpl**2).sum(1)[None, :] - 2 * test @ tmpl.T
    rank = (d2 < d2[np.arange(G), np.arange(G)][:, None]).sum(1)
    return np.mean(rank == 0), np.mean(rank < 10), 2**.5 * z(1 - np.mean(rank) / (G - 1))


def isqrt(S):
    w, V = np.linalg.eigh(S)
    return (V / np.sqrt(np.clip(w, 1e-9, None))) @ V.T


out = {k: [] for k in 'ABC'}
top = []
for j in range(4):
    oth = [i for i in range(4) if i != j]
    test = Xs[j, :, 3]
    tmpl = (Xs[j, :, :3].sum(1) + Xs[oth].sum((0, 2))) / 15
    r = (Xs[j, :, :3] - Xs[j, :, :3].mean(1, keepdims=True)).reshape(-1, F) * 1.5**.5
    S = r.T @ r / len(r)
    dg = np.sqrt(np.diag(S))
    out['A'].append(name(test / dg, tmpl / dg))
    Sb = (1 - SH) * S + SH * np.diag(np.diag(S))
    W = isqrt(Sb)
    out['B'].append(name(test @ W, tmpl @ W))
    # C: units x units (pooled over the parts) and parts x parts (pooled over the units), features are ordered unit * NB + part
    rn = (r / dg).reshape(len(r), nu, NB)
    Su = np.einsum('tub,tvb->uv', rn, rn) / (len(r) * NB)
    Sp = np.einsum('tub,tuc->bc', rn, rn) / (len(r) * nu)
    Wc = np.kron(isqrt((1 - SH) * Su + SH * np.eye(nu)), isqrt(Sp / np.trace(Sp) * NB))
    out['C'].append(name((test / dg) @ Wc, (tmpl / dg) @ Wc))
    ev = np.linalg.eigvalsh(S / np.outer(dg, dg))[::-1]
    top.append(ev[:6])
print(f'{m}: largest eigenvalues of the trial covariance in units of each feature\'s own spread (1 = independent), mean of the recordings: {np.round(np.mean(top, 0), 2)}')
for k, nm in (('A', 'units taken as independent'), ('B', 'full covariance'), ('C', 'units x units and parts x parts')):
    a = np.mean(out[k], 0)
    print(f'   {nm:32s}: named right {a[0]:.4f}, among the first ten {a[1]:.4f}, d\' {a[2]:.3f} (by recording ' + ' '.join(f'{x[2]:.2f}' for x in out[k]) + ')')
print(f'   {time.time() - t0:.0f}s')
