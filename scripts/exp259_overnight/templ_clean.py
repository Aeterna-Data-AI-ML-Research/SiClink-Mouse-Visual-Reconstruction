"""EXP259: was templ.py's estimate inflated? t2_ad_{mouse}.npz holds image embeddings of several models; those named full_* were trained on repeat 3 as well, the repeat used for judging.
Same measure as templ.py for each model alone and for the clean ones (index 1 and 2: sd1_t1, sd0, trained on repeats 0-2).   usage: templ_clean.py mouse"""
import sys
sys.argv = [sys.argv[0], sys.argv[1]]
from templ import *
print('--- by model')
e_ = V.shape[1] // int(z['nz'])
names = ['full_sd2 (saw repeat 3)', 'sd1 (clean)', 'sd0 (clean)', 'full_sd4 (saw repeat 3)'][:int(z['nz'])]
S = {n_: st(V[:, q * e_:(q + 1) * e_]) for q, n_ in enumerate(names)}
S['the clean two'] = st(V[:, e_:3 * e_])
S['the clean two + image kernel'] = np.c_[st(V[:, e_:3 * e_]), st(k_)]
S['all models + image kernel (as used in arnet4.py)'] = np.c_[st(V), st(k_)]
for name, F in S.items():
    A, B = F.T @ F, F.T @ M
    s = np.trace(A) / len(A)
    best = None
    for lam in (.3, 1., 3., 10.):
        P = np.zeros_like(M)
        for f in range(8):
            q = fold == f
            P[q] = F[q] @ np.linalg.solve(A - F[q].T @ F[q] + lam * s * np.eye(len(A)), B - F[q].T @ M[q])
        err = ((M - P)**2).sum(1).mean()
        if best is None or err < best[0]:
            best = err, P
    show(name, gain(best[1]))
