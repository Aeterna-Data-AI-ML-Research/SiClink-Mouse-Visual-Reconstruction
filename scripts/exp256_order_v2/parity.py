"""EXP256: which activity persists or alternates from one trial to the next?

Links come from the fast score only. For the reference recording they are the links as judged by the other seven recordings, so its own activity
is an honest test. Lagged covariance of whole-trial activity (character response removed), diagonalised on half of the positions, checked on the rest.
usage: parity.py vec_tag"""
import sys
import numpy as np
import torch
from nce import Rec, OUT, dev
from slots import EPS
from seq import Seq, load_rec, G, C1
from evoked import remove, mouse_tokens
from slow import counts

tag = sys.argv[1]
names = [f'mice{m}_{j}' for m in (1, 2) for j in range(1, 5)]
for refname in ('mice1_3', 'mice2_4'):
    S = Seq([load_rec(tag, n, 'judge') for n in names], [(G, 4), (C1, 20)], extra=2748, ref=names.index(refname), wm=0, wl=0)
    for _ in range(5):
        S.step(.4)
    r = S.ref
    x, F, B = S.R[r], S.F[r], S.B[r]
    m, j = refname.split('_')
    R, T = mouse_tokens(m)
    W = ((0, 50), (50, 100), (100, 175), (175, 250))
    Xs = [remove([counts(q, *w) for q in R], T)[int(j) - 1][torch.as_tensor(x['order'], device=dev)] for w in W]
    U = Xs[0].shape[1]
    X = torch.stack(Xs, 2)
    X = (X - X.mean(0)) / X.std(0)
    whole = X.sum(2)
    whole = (whole - whole.mean(0)) / whole.std(0)
    half = torch.as_tensor(np.random.default_rng(0).random(S.N) < .5, device=dev)
    M = [torch.zeros(U, U, device=dev), torch.zeros(U, U, device=dev)]
    lag = torch.zeros(U, 4, 4, device=dev)  # unit, window of trial, window of next trial
    mass, ms = 0., [0., 0.]
    for c in S.chunks:
        i = S.rows(c)
        own = torch.log(S.right(S.left(F, c, S.like(x, c)), B) + EPS)
        P = S.probs(i, own)
        for h in (0, 1):
            k = half[i] == bool(h)
            M[h] += whole[i][k].T @ (P[k] @ whole)
            ms[h] += float(P[k].sum())
        lag += torch.einsum('sua,sub->uab', X[i], (P @ X.reshape(S.N, -1)).reshape(-1, U, 4))
        mass += float(P.sum())
    print(f'== {refname}: link mass {mass:.0f}')
    C = (whole.T @ whole / S.N).cpu().double()
    e, v = torch.linalg.eigh(C + .05 * torch.eye(U, dtype=torch.double))
    Wh = v @ torch.diag(e**-.5) @ v.T
    A = [(Wh @ (q.cpu().double() / w) @ Wh) for q, w in zip(M, ms)]
    A = [(q + q.T) / 2 for q in A]
    ev, vec = torch.linalg.eigh(A[0])
    chk = (vec * (A[1] @ vec)).sum(0)
    print('most alternating directions: fit half', ev[:5].numpy().round(3), 'other half', chk[:5].numpy().round(3))
    print('most persistent directions:  fit half', ev[-5:].numpy().round(3), 'other half', chk[-5:].numpy().round(3))
    d = (whole @ (Wh @ vec[:, 0]).float().to(dev))
    d = (d - d.mean()) / d.std()
    print('alternating variable: kurtosis %.2f (two clear groups give about -2), deciles' % float((d**4).mean() - 3), np.percentile(d.cpu().numpy(), [5, 20, 35, 50, 65, 80, 95]).round(2))
    q = (lag / mass).cpu().numpy()
    same = np.array([np.trace(a) / 4 for a in q])
    o = np.argsort(same)
    print('units that alternate most (mean over windows):', [(int(u), round(float(same[u]), 3)) for u in o[:6]], '| persist most:', [(int(u), round(float(same[u]), 3)) for u in o[::-1][:6]])
    print('unit', int(o[0]), 'window of trial (rows) vs next trial (columns), windows', W, '\n', q[o[0]].round(3), flush=True)
    del S, M, lag
