"""EXP258: which new predictors tell more about a trial, given its position? Linear trial model of ctxdec7.py, judged on known repeat-3 trials (never the hidden ones):
nats about the true position among 2,500 others, cross-fitted over characters.

  own+    the character means with the confidently placed unknown trials added (beliefs of the decoder, not their labels)
  m1own   the other mouse's mean response to the character;  m1prev  the same for the character before it
  inter   products of the image components of the character and of the one before it (does the response depend on what was shown before?)
  tail3   leftover after the character three steps back
usage: newpred.py mouse chain decode gaps"""
import sys
import time
import numpy as np
import torch
from nce import OUT, dev
from passchain import G, P
from groups2 import walks, NS
from carry import Light, tails, predictors

m, chain, name, gaps = sys.argv[1:5]
other = {'mice1': 'mice2', 'mice2': 'mice1'}[m]
t0 = time.time()
say = lambda *a: print(*a, f'| {time.time()-t0:.0f}s', flush=True)
J = np.load(OUT / f'joint_{chain}.npz')
names = [str(q) for q in J['names']]
nx = torch.as_tensor(np.where(J['p'] > .5, J['j'], -1), device=dev)
pv = torch.full_like(nx, -1)
for p in range(P):
    g = torch.where(nx[p] >= 0)[0]
    pv[p, nx[p, g]] = g
W = walks(nx, pv)


def means(X):
    d = X[0].win[0].numel()
    s, n = torch.zeros(G, d, device=dev), torch.zeros(G, device=dev)
    for x in X:
        t = torch.as_tensor(np.where(x.known)[0], device=dev)
        s.index_add_(0, t // 4, x.win[t].flatten(1))
        n.index_add_(0, t // 4, torch.ones(len(t), device=dev))
    return s, n


def pcs(A, k):
    A = A - A.mean(0)
    e, v = torch.linalg.eigh((A.T @ A).cpu().double())
    B = A @ v[:, -k:].float().to(dev)
    return B / B[:, -1].std()


O = [Light(other, j, J['post'][names.index(f'{other}_{j}')], .2) for j in range(1, 5)]
s_, n_ = means(O)
M1 = pcs(s_ / n_.clamp_min(1)[:, None], 150)
del O, s_, n_
ps = np.load(OUT / f'passes_{name}_{m}.npz')
X = [Light(m, j, ps[f'post{j}'], .2) for j in range(1, 5)]
S, cn = means(X)
S2, c2 = S.clone(), cn.clone()
for x in X:
    z = np.load(OUT / f'gaps_{gaps}_{m}_{x.j}.npz')
    pool = np.r_[4 * G + np.arange(G), 4 * x.hid + 3]
    w = z['p'].astype('f4')
    w = np.where(w > .6, w, 0)
    r, c = np.where(w > 0)
    t = torch.as_tensor(pool[r], device=dev)
    ch = torch.as_tensor(z['gap'][r, c].astype(int) % G, device=dev)
    v = torch.as_tensor(w[r, c], device=dev)
    S2.index_add_(0, ch, x.win[t].flatten(1) * v[:, None])
    c2.index_add_(0, ch, v)
say(f'{m}: features; confidently placed unknown trials added {float((c2 - cn).sum()):.0f} to {int(cn.sum())}')
T, n, pS, pN, left = tails(X, W, S, cn)
z = np.load(OUT / f't2_ad_{m}.npz')
e = z['V'].shape[1] // int(z['nz'])
V = pcs(torch.as_tensor(z['V'][:, e:3 * e].astype('f4'), device=dev), 200)
k_ = torch.as_tensor(z['k'].astype('f4'), device=dev)
Vi = torch.cat([V / V.std(), k_ / k_.std() * .5], 1)
Vz = (V[:, -24:] / V[:, -24:].std(0))
# leftover after the character three steps back
T3, n3 = torch.zeros(G, X[0].win[0].numel(), device=dev), torch.zeros(G, device=dev)
for k, t, L in left:
    q = W[0][3][k]
    ok = q >= 0
    T3.index_add_(0, q[ok] % G, L[ok])
    n3.index_add_(0, q[ok] % G, torch.ones(int(ok.sum()), device=dev))


def blocks(x, C, pos, L=None, y=None):
    g = pos % G
    q = W[0][1][pos]
    ok = (q >= 0).float()[:, None]
    qg = q.clamp_min(0) % G
    o = predictors(pos, W, S, cn, T, n, pS, pN, L, y)
    a, b = S2[g], c2[g]
    if y is not None:
        a, b = a - y, b - 1
    o['own+'] = a / b.clamp_min(1)[:, None]
    q3 = W[0][3][pos]
    a, b = T3[q3.clamp_min(0) % G], n3[q3.clamp_min(0) % G]
    if L is not None:
        a, b = a - L, b - 1
    o['tail3'] = a / (b.clamp_min(0) + 2)[:, None] * (q3 >= 0).float()[:, None]
    A, B = Vz[g], Vz[qg] * ok
    o |= dict(ctx=C[pos].float(), vown=Vi[g], m1own=M1[g], m1prev=M1[qg] * ok, inter=(A[:, :, None] * B[:, None, :]).flatten(1))
    return o


sc = dict(ctx=1., own=2., prev=2., tail=2., tail2=2., pos=1., vown=6., tail3=2., m1own=6., m1prev=6., inter=.7) | {'own+': 2.}
order = list(sc)
fold = torch.as_tensor(np.random.default_rng(7).permutation(G) % 4, device=dev)
C = [x.ctx(W).half() for x in X]
Y = torch.cat([x.win[t].flatten(1) for x, (k, t, L) in zip(X, left)])
F = torch.cat([fold[k % G] for k, t, L in left])
K = torch.cat([torch.stack([torch.full_like(t, x.j - 1), k, t]) for x, (k, t, L) in zip(X, left)], 1)
Zs, at = [], None
for x, c_, (k, t, L) in zip(X, C, left):
    for q in torch.arange(len(k), device=dev).split(4000):
        o = blocks(x, c_, k[q], L[q], x.win[t[q]].flatten(1))
        if at is None:
            at, i = {}, 0
            for b in order:
                at[b] = (i, i + o[b].shape[1])
                i += o[b].shape[1]
        Zs.append(torch.cat([o[b] * sc[b] for b in order], 1).half())
Z = torch.cat(Zs)
del Zs
GR = []
for f in range(4):
    A = B = 0
    for q in torch.where(F == f)[0].split(4000):
        z_ = Z[q].float()
        A, B = A + z_.T @ z_, B + z_.T @ Y[q]
    GR.append((A.cpu(), B.cpu()))
say('table', tuple(Z.shape))
rng = np.random.default_rng(1)
picks = []
for j in range(4):
    sel = torch.where((K[0] == j) & (K[2] % 4 == 3) & (K[2] < 4 * G))[0]
    for f in range(4):
        q = sel[F[sel] == f]
        q = q[torch.as_tensor(rng.permutation(len(q))[:350], device=dev)]
        neg = torch.as_tensor(rng.permutation(NS)[:2500], device=dev)
        pos = torch.cat([K[1, q], neg[~torch.isin(neg, K[1, q])]])
        o = blocks(X[j], C[j], pos)
        zp = torch.cat([o[b] * sc[b] for b in order], 1).half()
        zp[:len(q)] = Z[q]
        picks.append((j, f, q, zp))
base = ['ctx', 'own', 'prev', 'tail', 'tail2', 'pos', 'vown']
A0, B0 = sum(g[0] for g in GR), sum(g[1] for g in GR)
ref = None
runs = {'now': base, '+ own+': base + ['own+'], '+ m1own': base + ['m1own'], '+ m1own m1prev': base + ['m1own', 'm1prev'], '+ inter': base + ['inter'], '+ tail3': base + ['tail3'], '+ all': order}
for nm, use in runs.items():
    ix = torch.cat([torch.arange(*at[b]) for b in use])
    ixd = ix.to(dev)
    sub = lambda M: M[ix][:, ix]
    Wf = []
    for f in range(4):
        A = sub(A0 - GR[f][0])
        A.diagonal().add_(1e5)
        Wf.append(torch.cholesky_solve((B0 - GR[f][1])[ix], torch.linalg.cholesky(A)).to(dev))
    E = torch.zeros_like(Y)
    for f in range(4):
        for q in torch.where(F == f)[0].split(4000):
            E[q] = Y[q] - Z[q][:, ixd].float() @ Wf[f]
    r2 = 1 - float((E**2).sum() / (Y**2).sum())
    e, v = torch.linalg.eigh((E.T @ E / len(E)).cpu().double() + .02 * torch.eye(E.shape[1], dtype=torch.double))
    H = (v @ torch.diag(e**-.5) @ v.T).float().to(dev)
    o_ = []
    for j, f, q, zp in picks:
        mu = zp[:, ixd].float() @ Wf[f] @ H
        yy = Y[q] @ H
        yy = (yy / ((1 + yy.pow(2).mean(1, keepdim=True)) / 2).sqrt()).clamp(-3, 3)
        M = yy @ mu.T - .5 * (mu**2).sum(1)
        r = torch.arange(len(q), device=dev)
        o_.append(torch.stack([torch.log_softmax(M * c, 1)[r, r] + np.log(len(zp)) for c in (.4, .5, .6, .8)]).cpu().numpy())
    o_ = np.concatenate(o_, 1)
    b = o_[o_.mean(1).argmax()]
    ref = b if ref is None else ref
    say(f'{nm:18s} explained variance {r2:.4f} | {b.mean():.3f} nats, against now {np.mean(b - ref):+.3f} +- {np.std(b - ref) / len(b)**.5:.3f}')
