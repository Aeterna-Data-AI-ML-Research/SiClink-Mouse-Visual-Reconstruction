"""EXP259 control for t1pick.py: treat known characters as unknown. In each of 10 rounds 30 of the 300 known characters are taken away from the known list and hidden among the rare candidates; the groups that carry
them and the 40 rare groups must be named from the 1,713 candidates, one to one. View weights and response fits come from the other 270 only (each view scores a character by a fit without it; the weights are refitted here).
Read only.      usage: t1hide.py"""
import re
import sys
from pathlib import Path
import numpy as np
src = (Path(__file__).resolve().parent / 't1pick.py').read_text()
i = src.index('gal = z[')
exec(compile(src[:i], 't1pick_head', 'exec'))
from scipy.optimize import linear_sum_assignment as lsa_
from scipy.optimize import minimize
gal = z['gal'].copy()
dup = [c for c in range(300, C) if any((im[c] == im[k]).all() for k in range(300))]
lab = [gal[n] for n in name]
LL = []
for r, v in enumerate(data):
    w = np.isin(lab[r], sure).astype(float)
    A, _ = temper(diag_ll(*v[0], lab[r], w), lab[r], w > .5)
    B, _ = temper(full_ll(*v[1], lab[r], w), lab[r], w > .5)
    LL.append(temper(A + B, lab[r], w > .5)[0])
parts = joined(lab, gal[300:]) + [sum(L[np.argsort(n)] for L, n in zip(LL[a:a + 4], name[a:a + 4])) for a in (0, 4)]
parts += [np.load(OUT / f'third_{m}.npz')['L'].astype('f8') for m in M]
X = np.stack([p - p.max(1, keepdims=True) for p in parts])


def loss(w, on):
    S = np.tensordot(w, X[:, on], 1)
    S = S - S.max(1, keepdims=True)
    Pr = np.exp(S)
    Pr /= Pr.sum(1, keepdims=True)
    own = X[:, on, on]
    return -np.mean(S[np.arange(len(on)), on] - np.log(np.exp(S).sum(1))) + 1e-4 * (w**2).sum(), -(own.mean(1) - np.einsum('ij,pij->p', Pr, X[:, on]) / len(on)) + 2e-4 * w


perm = np.random.default_rng(17).permutation(300).reshape(10, 30)
hit = tot = changed = 0
wrong = []
for f in range(10):
    hid = np.sort(perm[f])
    kn = np.setdiff1d(sure, hid)
    w = minimize(loss, np.full(len(X), .05), args=(kn,), jac=True, method='L-BFGS-B', bounds=[(0, None)] * len(X)).x
    T = np.tensordot(w, X, 1)
    g = np.r_[hid, 300:340]                                       # groups without a name
    cand = np.r_[hid, np.setdiff1d(np.arange(300, C), dup)]       # hidden known ones and all rare candidates, nothing marks which is which
    a, b = lsa_(-T[g][:, cand])
    got = cand[b]
    ok = got == gal[g]
    hit += int(ok[:30].sum())
    tot += 30
    changed += int((~ok[30:]).sum())
    wrong += [f'{ch[gal[x]]}->{ch[y]}' for x, y in zip(g, got) if gal[x] != y]
say(f'hidden known characters found again: {hit} of {tot}; names of the 40 rare groups that change in a round: {changed} of 400; all differences: {wrong}')
# scrambled control: evidence of one mouse only
for nm, on in (('mouse 1 only', [0, 1, 4, 6]), ('mouse 2 only', [2, 3, 5, 7])):
    X0 = X.copy()
    keep = np.zeros(len(X), bool)
    keep[on] = True
    X[~keep] = 0
    w = minimize(loss, np.full(len(X), .05), args=(sure,), jac=True, method='L-BFGS-B', bounds=[(0, None)] * len(X)).x
    T = np.tensordot(w, X, 1)
    cand = np.setdiff1d(np.arange(300, C), dup)
    got = cand[lsa_(-T[300:][:, cand])[1]]
    say(f'{nm}: known characters right {(T[:300].argmax(1) == sure).mean():.4f}; rare names equal to the final list {int((got == gal[300:]).sum())} of 40; other: ' + ' '.join(f'{ch[x]}->{ch[y]}' for x, y in zip(gal[300:], got) if x != y))
    X[:] = X0
