"""EXP256: the persistent direction. How long does it last, and is its time course shared between sessions?

Links: fast score only, as judged by the other seven recordings (honest for the reference). Lag-k correlations use chains of links with p > .3 and
are divided by the summed chain probabilities, so 1 means perfectly persistent. usage: slowdir.py vec_tag reference"""
import sys
import numpy as np
import torch
from nce import OUT, dev
from slots import EPS
from seq import Seq, load_rec, G, C1
from evoked import remove, mouse_tokens
from slow import counts

tag, refname = sys.argv[1], sys.argv[2]
names = [f'mice{m}_{j}' for m in (1, 2) for j in range(1, 5)]
S = Seq([load_rec(tag, n, 'judge') for n in names], [(G, 4), (C1, 20)], extra=2748, ref=names.index(refname), wm=0, wl=0)
for _ in range(5):
    S.step(.4)
r = S.ref
x, F, B = S.R[r], S.F[r], S.B[r]
m, j = refname.split('_')
j = int(j) - 1
R, T = mouse_tokens(m)
X = remove([counts(q, 0, 250) for q in R], T)
o = torch.as_tensor(x['order'], device=dev)
Y = X[j][o]
U = Y.shape[1]
Ps = torch.zeros(S.N, S.N, device=dev)
for c in S.chunks:
    i = S.rows(c)
    own = torch.log(S.right(S.left(F, c, S.like(x, c)), B) + EPS)
    Ps[i] = S.probs(i, own)
del S.lam
mass = float(Ps.sum())
half = torch.as_tensor(np.random.default_rng(0).random(S.N) < .5, device=dev)
M = (Y[half].T @ (Ps[half] @ Y)).cpu().double() / float(Ps[half].sum())
C = (Y.T @ Y / S.N).cpu().double()
e, v = torch.linalg.eigh(C + .05 * torch.eye(U, dtype=torch.double))
Wh = v @ torch.diag(e**-.5) @ v.T
A = Wh @ M @ Wh
ev, vec = torch.linalg.eigh((A + A.T) / 2)
w = (Wh @ vec[:, -1]).float().to(dev)
print(refname, 'top persistent eigenvalues', ev[-4:].numpy().round(3))
D = [(lambda d: (d - d.mean()) / d.std())(q @ w) for q in X]
np.savez(OUT / f'slowdir_{refname}.npz', w=w.cpu().numpy(), d=np.stack([d.cpu().numpy() for d in D]))
d = D[j][o]
P = torch.where(Ps > .3, Ps, torch.zeros_like(Ps))
own_ = ~half
y, q = d.clone(), torch.ones(S.N, device=dev)
out = []
for lag in range(1, 9):
    y, q = P @ y, P @ q
    s = float(q[own_].sum())
    if s < 15:
        break
    out.append(f'{lag}: {float((d * y)[own_].sum()) / s:+.2f} (+-{float(((d * y)[own_]**2).sum())**.5 / s:.2f}, about {s:.0f} right chains)')
print('correlation at lag', '; '.join(out))
full = P + P.T
print('kurtosis %.2f' % float((d**4).mean() - 3), 'deciles', np.percentile(d.cpu().numpy(), [5, 20, 35, 50, 65, 80, 95]).round(2))
ab = remove([counts(q, 0, 125) for q in R], T)[j] @ w, remove([counts(q, 125, 250) for q in R], T)[j] @ w
print('agreement between the two halves of a trial: %.2f' % float(torch.corrcoef(torch.stack(ab))[0, 1]))
# shared time course: average over a character's trials, same direction in every session of the mouse
g = [torch.zeros(G + C1, device=dev).index_add_(0, torch.as_tensor(t[t >= 0], device=dev), q[torch.as_tensor(t >= 0, device=dev)]) for t, q in zip(T, D)]
tr = torch.stack([k[:G] for k in g])
print('character averages, session by session (training characters)\n', torch.corrcoef(tr).cpu().numpy().round(3), ' s.e. 0.019', flush=True)
W = Y.abs()
print('strongest units', [(int(k), round(float(w[k] / w.abs().max()), 2)) for k in w.abs().argsort(descending=True)[:8]])
