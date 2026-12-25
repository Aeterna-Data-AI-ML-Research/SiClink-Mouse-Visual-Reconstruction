"""EXP259 check: does the response of every Task 1 group agree with its name? Template of a character = its average response in the other three recordings of the same mouse (names from t1_order.npz) - no order information.
For each recording: how often the own name is the best of 340, and the groups where the responses clearly prefer another name (both groups of a swap are listed).      usage: t1cross.py"""
import sys
import numpy as np
sys.argv = [sys.argv[0]]
from gallery import *
Z = np.load(OUT / 't1_order.npz')
top, post, gal = Z['top'], Z['post'], Z['gal']
for a, m in ((0, 'mice1'), (4, 'mice2')):
    x = np.load(SRC / f'trials_{m}.npz')['x']                        # [recording, group, trial, features]
    X, E = [], 0.
    for s in range(4):
        y = x[s].mean(1)
        r = (x[s] - x[s].mean(1, keepdims=True)).reshape(-1, x.shape[-1])
        E = E + r.T @ r / (340 * 19) / 4
        o = np.argsort(top[a + s])
        X.append(y[o] - y.mean(0))                                   # row = character
    X = np.stack(X)
    ev, V = np.linalg.eigh(.7 * E + .3 * np.diag(np.diag(E)))
    W = V / np.sqrt(ev)
    X = X @ W
    for s in range(4):
        T = X[[q for q in range(4) if q != s]].mean(0)
        u, sv, vt = np.linalg.svd(T - T.mean(0), full_matrices=False)
        B = vt[:150].T
        g = ((X[s] @ B) * (T @ B)).mean(0) / ((T @ B)**2).mean(0)
        L = gauss(X[s] @ B, g * (T @ B))
        L = L - L.max(1, keepdims=True)
        own = L[np.arange(340), np.arange(340)]
        t = max(np.geomspace(.02, 5, 30), key=lambda t: np.mean(t * own - np.log(np.exp(t * L).sum(1))))
        L = L * t
        p = post[a + s][np.argsort(top[a + s])]                      # order only: [group of character c, character]
        S = L + np.log(p + 1e-6)
        r, c = lsa(-S)
        bad = np.flatnonzero(c != r)
        print(f'{m} {s+1}: own name is the best of 340 by responses alone {(L.argmax(1) == np.arange(340)).mean():.3f}; order and responses together change {len(bad)} names:',
              ' '.join(f'{ch[gal[k]]}->{ch[gal[c[k]]]} (responses {L[k, c[k]] - L[k, k]:+.1f}, order {np.log(p[k, c[k]] + 1e-6) - np.log(p[k, k] + 1e-6):+.1f})' for k in bad)[:700])
        w = np.flatnonzero(own * t < -4)
        print('      responses speak against the name by more than 4:', ' '.join(f'{ch[gal[k]]}({own[k]*t:.0f}, order {p[k, k]:.3f}, likes {ch[gal[L[k].argmax()]]})' for k in w)[:600], flush=True)
