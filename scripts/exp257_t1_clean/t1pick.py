"""EXP259: which 40 rare characters are in Task 1? All eight recordings joined by the presentation order. Two ways to join the evidence are weighted on the 300 known characters (each scored by a fit
that has not seen it, against all 1,714 candidates), then used for the 40. Replaces the choice in t1_order.npz.     usage: t1pick.py"""
import sys
import numpy as np
sys.argv = [sys.argv[0], 'pool=1']
from gallery import *
E = R / 'runs/exp259_overnight'
REC = [(m, s) for m in M for s in range(4)]
z = dict(np.load(OUT / 't1_order.npz'))
name = z['top']
data = [recording(m, s) for m, s in REC]
sure = np.arange(300)


def joined(lab, pick):
    """gallery.pooled, but returns the honest scores of the known characters too, one matrix per mouse and view"""
    out = []
    allc = np.r_[sure, pick]
    n = 300
    for a in (0, 4):
        for v in (0, 1):
            Y, Q = [], []
            for r in range(a, a + 4):
                y, q = data[r][v]
                at = np.array([np.flatnonzero(lab[r] == c)[0] for c in allc])
                Y.append(y[at] - y[at[:n]].mean(0))
                Q.append(q - q[sure].mean(0))
            if v:
                Y, Q = np.mean(Y, 0), np.mean(Q, 0)
            else:
                if a not in AXES:
                    q = np.concatenate(Q, 1)
                    ev, V = np.linalg.eigh(q @ q.T)
                    V = (V[:, ::-1][:, :RANK] / np.sqrt(ev[::-1][:RANK])).T @ q
                    AXES[a] = V, q @ V.T
                Y, Q = np.concatenate(Y, 1) @ AXES[a][0].T, AXES[a][1]
            L = np.zeros((340, C))
            f = np.r_[np.arange(n) % 10, np.full(40, 10)]
            for h in range(11):
                tr, te = np.flatnonzero((f != h) & (f < 10)), np.flatnonzero(f == h)
                y, q = Y[tr], Q[sure[tr]]
                g = (y * q).mean(0) / (q**2).mean(0) if v == 0 else np.full(Y.shape[1], (y * q).sum() / (q**2).sum())
                e = y - g * q
                c = e.T @ e / len(tr)
                c = (1 - SHR) * c + SHR * np.diag(np.diag(c)) + 1e-6 * np.eye(len(c)) * np.trace(c) / len(c)
                k = np.linalg.cholesky(np.linalg.inv(c))
                L[te] = gauss(Y[te] @ k, (g * Q) @ k)
            out.append(L - L.max(1, keepdims=True))
    return out


def lp(S):
    S = S[:300]
    S = S - S.max(1, keepdims=True)
    return float(np.mean(S[sure, sure] - np.log(np.exp(S).sum(1))))


gal = z['gal'].copy()
rare = np.array([c for c in rare if not any((im[c] == im[k]).all() for k in range(300))])     # without exact doubles of known characters
from scipy.optimize import minimize
for it in range(6):
    lab = [gal[n] for n in name]
    LL = []
    for r, v in enumerate(data):
        w = np.isin(lab[r], sure).astype(float)
        A, _ = temper(diag_ll(*v[0], lab[r], w), lab[r], w > .5)
        B, _ = temper(full_ll(*v[1], lab[r], w), lab[r], w > .5)
        LL.append(temper(A + B, lab[r], w > .5)[0])
    parts = joined(lab, gal[300:]) + [sum(L[np.argsort(n)] for L, n in zip(LL[a:a + 4], name[a:a + 4])) for a in (0, 4)]
    parts += [np.load(OUT / f'third_{m}.npz')['L'].astype('f8') for m in M]                  # t1third.py; rows are groups by name, so they do not depend on the choice
    X = np.stack([p - p.max(1, keepdims=True) for p in parts])
    def loss(w, on):                                              # concave in w: one best solution
        S = np.tensordot(w, X[:, on], 1)
        S = S - S.max(1, keepdims=True)
        Pr = np.exp(S)
        Pr /= Pr.sum(1, keepdims=True)
        own = X[:, on, on]                                        # [part, character]
        return -np.mean(S[np.arange(len(on)), on] - np.log(np.exp(S).sum(1))) + 1e-4 * (w**2).sum(), -(own.mean(1) - np.einsum('ij,pij->p', Pr, X[:, on]) / len(on)) + 2e-4 * w
    fitw = lambda on: minimize(loss, np.full(len(X), .05), args=(on,), jac=True, method='L-BFGS-B', bounds=[(0, None)] * len(X)).x
    w = fitw(sure)
    half = np.random.default_rng(9).permutation(300) % 5
    cv = []
    for f in range(5):
        S = np.tensordot(fitw(np.flatnonzero(half != f)), X[:, np.flatnonzero(half == f)], 1)
        y = np.flatnonzero(half == f)
        S -= S.max(1, keepdims=True)
        cv += list(zip(S.argmax(1) == y, S[np.arange(len(y)), y] - np.log(np.exp(S).sum(1))))
    say('   weights fitted on other characters: right %.4f, log-prob %.3f' % tuple(np.mean(cv, 0)))
    cv3 = []
    for f in range(5):                                            # the third view alone, for comparison
        o, y = np.flatnonzero(half != f), np.flatnonzero(half == f)
        X3 = X.copy()
        X3[:-2] = 0
        X, X3 = X3, X
        S = np.tensordot(fitw(o), X[:, y], 1)
        X = X3
        S -= S.max(1, keepdims=True)
        cv3 += list(zip(S.argmax(1) == y, S[np.arange(len(y)), y] - np.log(np.exp(S).sum(1))))
    say('   third view alone, the same way: right %.4f, log-prob %.3f' % tuple(np.mean(cv3, 0)))
    T = np.tensordot(w, X, 1)
    new = rare[lsa(-T[300:][:, rare])[1]]
    acc = lambda S: float((S[:300].argmax(1) == sure).mean())
    say(f'round {it}: replaced {int((new != gal[300:]).sum())}; weights {w.round(3)}; known characters right among 1,714: parts (last two: third view) {[round(acc(p), 3) for p in X]}, joined and weighted {acc(T):.4f}, log-prob {lp(T):.3f}')
    stop = (new == gal[300:]).all()
    gal = np.r_[sure, new]
    if stop:
        break
D_ = T[300:][:, rare]
lead = lead_of(T[300:], rare, new)
k = np.argsort(lead)
for q in k[:10]:
    b = np.argsort(-D_[q])[:4]
    print(f'  {ch[new[q]]} lead {lead[q]:.1f}; best candidates', ' '.join(f'{ch[rare[c]]} {D_[q][c] - D_[q].max():.1f}' for c in b))
print('chance that all 40 are right, if the scores are honest:', round(float(np.prod(1 / (1 + np.exp(-lead)))), 3), '| expected wrong', round(float((1 / (1 + np.exp(lead))).sum()), 2))
f = np.load(OUT / 't1_fused.npz')
old, now = set(f['gal'][300:]), set(new)
print('against the submitted list: left', ''.join(ch[c] for c in old - now), '| new', ''.join(ch[c] for c in now - old))
z.update(gal=gal, chars=np.array([ch[c] for c in gal]), images=(im[gal] >= 128).astype('u1') * 255)
np.savez(OUT / 't1_order.npz', **z)
a, b = z['images'][name], f['images'][f['top']]
print('same image as in the submitted answers', (a == b).all((2, 3)).mean(1).round(4), 'mean', (a == b).all((2, 3)).mean().round(4))
