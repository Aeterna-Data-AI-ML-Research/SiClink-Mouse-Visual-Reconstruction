"""EXP260 analysis, rehearsal only: how large and of what kind are the errors of the predicted responses for the true Task 1 characters?
Runs truthll.py first (same variables).      usage: truth2.py mouse recording enc"""
from truthll import *

E_ = Q0 - P
V0 = np.diag(S)
print('--- as is: variance of measured minus predicted / assumed', ((E_**2).mean(0) / V0).round(2)[:10], 'mean', ((E_**2).mean(0) / V0).mean().round(2))
print('mean difference in units of the assumed spread', (E_.mean(0) / np.sqrt(V0))[:10].round(2))
print('correlation of measured and predicted', [round(float(np.corrcoef(P[:, i], Q0[:, i])[0, 1]), 2) for i in range(10)])
W2 = (E_ @ L)**2
print('whitened error, mean square (1 = right error model)', W2.mean().round(2), 'groups, quantiles .1 .5 .9', np.quantile(W2.mean(1), [.1, .5, .9]).round(2))


def rank(Q, Sx, name):
    Lx = np.linalg.cholesky(np.linalg.inv(Sx.astype('f8')))
    a, b, c = Q @ Lx, d['P'] @ Lx, P @ Lx
    l1, l2 = f(a, b), f(a, c)
    own = np.diag(l2)
    print(f'{name}: beats all {np.mean(own > l1.max(1)):.2f}; median number ahead {np.median((l1 > own[:, None]).sum(1)):.0f}; best of the 340 {np.mean(l2.argmax(1) == np.arange(340)):.2f}; lead {np.mean(own - l1.max(1)):.1f}')


Hx, N0 = d['H'] @ d['H'].T, np.diag(d['noise']**2 / 20)
for sc in (1., 2., 4.):
    rank(Q0, sc * Hx + N0, f'model error x {sc}')
Eo = E_ - E_.mean(0)
So = .5 * Eo.T @ Eo / 340 + .5 * np.diag((Eo**2).mean(0))
rank(Q0, So, 'error model from the true names (optimistic)')
rank(Q0 - E_.mean(0), So, 'the same, and the mean difference removed (optimistic)')
for k in (50, 100, 200):
    i = np.arange(k)
    Lx = np.linalg.cholesky(np.linalg.inv(S[np.ix_(i, i)].astype('f8')))
    l2 = f(Q0[:, i] @ Lx, P[:, i] @ Lx)
    print(f'first {k} directions only: best of the 340 {np.mean(l2.argmax(1) == np.arange(340)):.2f}')
