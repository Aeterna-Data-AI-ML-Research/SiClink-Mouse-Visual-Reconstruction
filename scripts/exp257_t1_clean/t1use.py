"""EXP257: names Task 1 groups by who follows whom. For a group g of one recording and a character c: how well does the row and column of g in this recording's follow table
match those of c in the average table of the other seven recordings (other groups labelled by their current answer)? No picture evidence for g itself is used."""
import numpy as np
from gallery import *
z = np.load(OUT / 't1_clean.npz'); K = np.load(OUT / 't1order2.npz')['Ks'].astype('f8'); post = z['post']; n = 340; ar = np.arange(n)
# tables are stored by current character (K[r][c, c'] = group answered c followed by group answered c'); certainty of each answer
top = z['top']; cert = np.stack([post[r][np.argsort(top[r]), ar] for r in range(8)])
def f(x, t): return x if t == 0 else (np.exp(np.minimum(x, 12) * t) - 1)
def evidence(K, r, wt, t=0):
    o = [k for k in range(8) if k != r]; B = sum(wt[k] * f(K[k], t) * np.outer(cert[k], cert[k]) for k in o); X = f(K[r], t) * np.outer(np.ones(n), cert[r]); Y = f(K[r], t) * np.outer(cert[r], np.ones(n)); np.fill_diagonal(B, 0)
    X, Y = X.copy(), Y.copy(); np.fill_diagonal(X, 0); np.fill_diagonal(Y, 0)
    return X @ B.T + Y.T @ B          # [group (by current answer), character]
if __name__ == '__main__':
    for t in (0, .5, 1.):
        for w1 in (1, 3):
            res = []
            for r in range(8):
                wt = [w1] * 4 + [1] * 4; E = evidence(K, r, wt, t); E = (E - E.mean(1, keepdims=True)) / E.std(1, keepdims=True); hi = cert[r] > .95; lo = cert[r] < .7; res.append(((E.argmax(1) == ar)[hi].mean(), E[ar, ar][hi].mean(), E[ar, ar][lo].mean() if lo.any() else np.nan, lo.sum()))
            res = np.array(res); print('transform', t, 'weight mouse 1', w1, '| certain groups ranked first', res[:, 0].round(2), 'mean', res[:, 0].mean().round(3), '| z of the answer: certain', res[:, 1].round(1), 'uncertain', res[:, 2].round(1), res[:, 3].astype(int), flush=True)
