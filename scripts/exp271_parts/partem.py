"""EXP271: do the new Task 4 shapes reuse a SMALL STOCK OF PARTS, and does learning that stock from the unlabelled recordings (allowed since the hosts' FAQ of Dec 28, thread 773616) sharpen the answer?
Pair space of fonthalves.py: every first half (left / upper) with every second half (right / lower) of the hosts' font, parts left in place, 8.0 + 3.3 million pairs,
scored by the sum rule of fonthalves2.py (response of a pair = A r(first) + B r(second) + c, its error added to the error model).
New here: one share per HALF (pi_first, pi_second per layout) learned by EM over all shapes of a set, so that a part many shapes point to counts more for every shape.
Sets: real = the 300 new shapes (20 repeats); check = the check characters with a clean cut, measured (5 repeats), their true pair is in the space;
sim = 300 simulated pairs from a small stock (stock= first halves) or from the whole space (stock=0), 20 repeats, sum-rule error and model error included.
Judged out of sample: shares learned on one half of the shapes (or on the OTHER mouse) and used on the rest.
temp= divides the squared distances (the drawing step works at temperature 3.5); the saved counts allow shares that leave one shape out (pairtest.py).
usage: partem.py mouse set [alpha=.03] [iters=10] [stock=30] [seed=0] [dev=cpu] [pi=file] [temp=1] [tag=]      writes /tmp/siclink262/partem_{set}_{mouse}{tag}.npz"""
import sys
import time
import numpy as np
import torch
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
t0, m, SET = time.time(), sys.argv[1], sys.argv[2]
kw = dict(a.split('=') for a in sys.argv[3:])
ALPHA, ITERS, STOCK, SEED, TEMP = float(kw.get('alpha', .03)), int(kw.get('iters', 10)), int(kw.get('stock', 30)), int(kw.get('seed', 0)), float(kw.get('temp', 1))
dev = torch.device(kw.get('dev', 'cpu'))
torch.set_num_threads(4)
CL, D = R / 'runs/exp262/cloud17', Path('/tmp/siclink262')
rng = np.random.default_rng(SEED)
d = data(m, 6, '_famb', 300, .5, None, 'oofu')
P, Y, noise, H, held, Q = d['P'], d['Y'], d['noise'], d['H'], np.asarray(d['held']), d['Q']
C = np.load(CL / f'hvP_{m}_0.npy').astype('f4')
z = np.load(CL / 'hv_index.npz')
side, src, pa, pb, pk = z['side'], z['src'], z['pa'], z['pb'], z['pk']
nS, M = len(side), P.shape[1]
S, W = C[:nS], C[nS:]
NC = {q: (np.flatnonzero(side == 2 * q), np.flatnonzero(side == 2 * q + 1)) for q in (0, 1)}
rule = {}
for q in (0, 1):
    fitr, tst = np.flatnonzero(pk == q), np.flatnonzero(pk == 2 + q)
    X = np.concatenate([S[pa[fitr]], S[pb[fitr]], np.ones((len(fitr), 1), 'f4')], 1)
    h = len(fitr) * 4 // 5
    B = np.linalg.solve(X[:h].T @ X[:h] + 30 * np.eye(X.shape[1]), X[:h].T @ W[fitr[:h]])
    e = W[fitr[h:]] - X[h:] @ B
    rule[q] = (B.astype('f4'), (e.T @ e / len(e)).astype('f8'), fitr[h:])          # error of the rule from pairs with parts in place that it has not seen


def prep(q_, K):
    """whitened pieces per layout: ua [n, Nf], ub [n, Ns], cross [Nf, Ns], const [n]"""
    base = H @ H.T + np.diag(noise**2 / K)
    out = {}
    for q, (B, E, _) in rule.items():
        Aq = np.linalg.inv(base + E)
        Lq = np.linalg.cholesky(Aq).astype('f4')
        f, s = NC[q]
        a, b, y = S[f] @ B[:M] @ Lq, S[s] @ B[M:2 * M] @ Lq, (q_ - B[2 * M]) @ Lq
        out[q] = [torch.as_tensor(np.asarray(x, 'f4'), device=dev) for x in ((y @ a.T - .5 * (a**2).sum(1)) / TEMP, (y @ b.T - .5 * (b**2).sum(1)) / TEMP, a @ b.T / TEMP, -.5 * (y**2).sum(1) / TEMP + .5 * np.linalg.slogdet(Aq)[1])]
    return out


def estep(pc, lpa, lpb, true=None, bs=6):
    """per layout: log evidence [n], first-half and second-half shares of the belief [n, Nf], [n, Ns]; rank of the true pair if given"""
    res = {}
    for q, (ua, ub, cross, const) in pc.items():
        n = len(ua)
        lz, ra, rb = torch.empty(n), torch.empty(n, ua.shape[1]), torch.empty(n, ub.shape[1])
        rk = np.full(n, -1)
        for i in range(0, n, bs):
            v = (ua[i:i + bs] + lpa[q])[:, :, None] + (ub[i:i + bs] + lpb[q])[:, None, :] - cross[None]
            la = torch.logsumexp(v, 2)
            z_ = torch.logsumexp(la, 1)
            lz[i:i + bs], ra[i:i + bs], rb[i:i + bs] = z_.cpu(), (la - z_[:, None]).exp().cpu(), (torch.logsumexp(v, 1) - z_[:, None]).exp().cpu()
            if true is not None:
                for j in range(v.shape[0]):
                    if true['q'][i + j] == q:
                        rk[i + j] = int((v[j] > v[j, true['a'][i + j], true['b'][i + j]]).sum())
        res[q] = (lz + const.cpu(), ra, rb, rk)
    return res


def uniform():
    return ({q: torch.full((len(NC[q][0]),), -np.log(len(NC[q][0])), device=dev) for q in (0, 1)}, {q: torch.full((len(NC[q][1]),), -np.log(len(NC[q][1])), device=dev) for q in (0, 1)}, torch.log(torch.tensor([.5, .5])))


def evid(res, lrho):
    l = torch.stack([res[q][0] + lrho[q] for q in (0, 1)], 1)
    ev = torch.logsumexp(l, 1)
    return ev, (l - ev[:, None]).exp()


def em(pc, fit, alpha=ALPHA, iters=ITERS, say=''):
    lpa, lpb, lrho = uniform()
    fit = torch.as_tensor(fit)
    for it in range(iters):
        res = estep(pc, lpa, lpb)
        ev, w = evid(res, lrho)
        for q in (0, 1):
            na, nb = (w[fit, q, None] * res[q][1][fit]).sum(0), (w[fit, q, None] * res[q][2][fit]).sum(0)
            lpa[q], lpb[q] = torch.log((na + alpha) / (na.sum() + alpha * len(na))).to(dev), torch.log((nb + alpha) / (nb.sum() + alpha * len(nb))).to(dev)
        nq = w[fit].sum(0) + 1
        lrho = torch.log(nq / nq.sum())
        if say and it in (0, iters - 1):
            print(f'   {say} round {it}: evidence of the fitted shapes {ev[fit].mean():+.2f} | {time.time() - t0:.0f}s', flush=True)
    return lpa, lpb, lrho


def eff(lp):
    p = lp.exp().cpu().numpy()
    o = np.sort(p)[::-1].cumsum()
    return f'{np.exp(-(p * np.log(p + 1e-30)).sum()):.0f} effective, half of the share in {int(np.searchsorted(o, .5)) + 1}, 80% in {int(np.searchsorted(o, .8)) + 1} of {len(p)}'


def ident(res, lrho, true, name):
    ev, w = evid(res, lrho)
    kk = np.flatnonzero(true['q'] >= 0)
    rk = np.where(true['q'] == 0, res[0][3], res[1][3])[kk]
    T_ = [(i, int(true['q'][i]), true['a'][i], true['b'][i]) for i in kk]
    fa = np.array([res[q][1][i].argmax().item() == a for i, q, a, b in T_])
    fb = np.array([res[q][2][i].argmax().item() == b for i, q, a, b in T_])
    ma = np.array([res[q][1][i, a].item() * w[i, q].item() for i, q, a, b in T_])
    mb = np.array([res[q][2][i, b].item() * w[i, q].item() for i, q, a, b in T_])
    print(f'   {name:34s} true pair first {np.mean(rk == 0):.0%}, first 10 {np.mean(rk < 10):.0%}, first 100 {np.mean(rk < 100):.0%}, first 1,000 {np.mean(rk < 1000):.0%} | true first half: best {fa.mean():.0%}, belief {ma.mean():.2f} | '
          f'true second half: best {fb.mean():.0%}, belief {mb.mean():.2f} | evidence {ev.mean():+.2f}', flush=True)
    return dict(rank=rk, ma=ma, mb=mb, ev=ev.numpy())


def local(i):
    """index among the halves of its side"""
    return np.array([int(np.searchsorted(NC[side[h] // 2][side[h] % 2], h)) for h in i])


true = None
if SET == 'real':
    q_, K = Q, 20
    if 'reps' in kw:                                                    # fewer repeats of the real shapes, to compare with the check characters at equal noise
        K = int(kw['reps'])
        f_ = np.load(T / f'f_{m}_6.npz')
        Z = (f_['te'].astype('f4').reshape(-1, f_['te'].shape[2]) @ d['lin']).reshape(300, 20, -1) + d['off']
        q_ = np.stack([Z[i, rng.choice(20, K, replace=False)].mean(0) for i in range(300)])
elif SET == 'check':
    ow = {0: {}, 1: {}}
    for q in (0, 1):
        for k_ in (0, 1):
            for h in NC[q][k_]:
                if src[h] < 2748:
                    ow[q].setdefault(int(src[h]), [None, None])[k_] = h
    full = lambda c, q: int(c) in ow[q] and None not in ow[q][int(c)]
    tq = np.array([0 if full(c, 0) else 1 if full(c, 1) else -1 for c in held])
    q_, K = Y[held], 5
    true = dict(q=tq, a=np.array([local([ow[q][int(c)][0]])[0] if q >= 0 else 0 for c, q in zip(held, tq)]), b=np.array([local([ow[q][int(c)][1]])[0] if q >= 0 else 0 for c, q in zip(held, tq)]))
    print(f'check characters: {len(held)}, with a clean cut {(tq >= 0).sum()} ({(tq == 0).sum()} beside, {(tq == 1).sum()} above)')
else:
    n, K = 300, 20
    tq = (rng.random(n) < .3).astype(int)
    ta, tb = np.zeros(n, int), np.zeros(n, int)
    for q in (0, 1):
        k_ = np.flatnonzero(tq == q)
        st = rng.choice(len(NC[q][0]), STOCK, replace=False) if STOCK else np.arange(len(NC[q][0]))
        ta[k_], tb[k_] = rng.choice(st, len(k_)), rng.choice(len(NC[q][1]), len(k_))
    X = np.stack([S[NC[q][0][a]] @ rule[q][0][:M] + S[NC[q][1][b]] @ rule[q][0][M:2 * M] + rule[q][0][2 * M] + rng.multivariate_normal(np.zeros(M), rule[q][1]) for q, a, b in zip(tq, ta, tb)]).astype('f4')
    q_ = X + rng.normal(size=(n, M)).astype('f4') @ H.T + rng.normal(size=(n, M)).astype('f4') * noise / K**.5
    true = dict(q=tq, a=ta, b=tb)
    print(f'simulated: 300 pairs, first halves from a stock of {STOCK or "all"} per layout, second halves from all')
n = len(q_)
pc = prep(q_, K)
uni = uniform()
res0 = estep(pc, uni[0], uni[1], true)
ev0, w0 = evid(res0, uni[2])
print(f'{m} {SET}: {n} shapes, {K} repeats | all halves alike: evidence {ev0.mean():+.2f}, layout beside {w0[:, 0].mean():.0%} | {time.time() - t0:.0f}s', flush=True)
if true is not None:
    ident(res0, uni[2], true, 'all halves alike')
out = dict(ev0=ev0.numpy())
if 'pi' in kw:                                                          # shares learned elsewhere (the other mouse)
    zp = np.load(kw['pi'])
    lpa, lpb, lrho = {q: torch.as_tensor(zp[f'a{q}'], device=dev) for q in (0, 1)}, {q: torch.as_tensor(zp[f'b{q}'], device=dev) for q in (0, 1)}, torch.as_tensor(zp['rho'])
    res = estep(pc, lpa, lpb, true)
    ev, _ = evid(res, lrho)
    g = (ev - ev0).numpy()
    print(f'   shares from {kw["pi"]}: evidence {g.mean():+.2f} +- {g.std() / n**.5:.2f} per shape, above 0 in {np.mean(g > 0):.0%}')
    if 'topk' in kw:                                                    # the best pairs of every shape under these shares, as (first half, second half) numbers of hv_index
        Kt, n0, cov = int(kw['topk']), len(NC[0][0]) * len(NC[0][1]), []
        ta, tb, tv = np.zeros((n, Kt), 'i4'), np.zeros((n, Kt), 'i4'), np.zeros((n, Kt), 'f4')
        for i in range(n):
            v = torch.cat([((pc[q][0][i] + lpa[q])[:, None] + (pc[q][1][i] + lpb[q])[None, :] - pc[q][2] + (pc[q][3][i] + lrho[q].to(dev))).flatten() for q in (0, 1)])
            t_ = torch.topk(v, Kt)
            ix, tv[i] = t_.indices.cpu().numpy(), t_.values.cpu().numpy()
            cov.append(float((torch.logsumexp(t_.values, 0) - torch.logsumexp(v, 0)).exp()))
            for q in (0, 1):
                k_ = (ix >= n0) == bool(q)
                loc = ix[k_] - q * n0
                ta[i, k_], tb[i, k_] = NC[q][0][loc // len(NC[q][1])], NC[q][1][loc % len(NC[q][1])]
        np.savez(D / f'partem_top_{m}{kw.get("tag", "")}.npz', a=ta, b=tb, v=tv, cover=np.array(cov))
        print(f'   best {Kt} pairs per shape saved; they hold {np.mean(cov):.0%} of the belief over all pairs (median {np.median(cov):.0%}) | {time.time() - t0:.0f}s')
    sys.exit()
perm = rng.permutation(n)
folds = [np.sort(perm[:n // 2]), np.sort(perm[n // 2:])]
gain = np.zeros(n)
cv = {}
for k_, (fit, tst) in enumerate(((folds[0], folds[1]), (folds[1], folds[0]))):
    lpa, lpb, lrho = em(pc, fit)
    res = estep(pc, lpa, lpb, true)
    ev, _ = evid(res, lrho)
    gain[tst] = (ev - ev0)[tst].numpy()
    cv[k_] = (res, lrho, tst)
print(f'   shares learned on one half, used on the other (alpha {ALPHA}): evidence {gain.mean():+.2f} +- {gain.std() / n**.5:.2f} per shape, above 0 in {np.mean(gain > 0):.0%}', flush=True)
if true is not None:                                                    # identification out of sample: each shape judged with the shares learned on the other half
    rk = np.full(n, -1); ma = np.zeros(n); fa = np.zeros(n, bool); fb = np.zeros(n, bool)
    for res, lrho, tst in cv.values():
        _, w = evid(res, lrho)
        for i in tst:
            q = int(true['q'][i])
            if q < 0: continue
            rk[i] = res[q][3][i]; fa[i] = res[q][1][i].argmax().item() == true['a'][i]; fb[i] = res[q][2][i].argmax().item() == true['b'][i]; ma[i] = res[q][1][i, true['a'][i]].item() * w[i, q].item()
    kk = true['q'] >= 0; rk, fa, fb, ma = rk[kk], fa[kk], fb[kk], ma[kk]
    print(f'   {"shares from the other half":34s} true pair first {np.mean(rk == 0):.0%}, first 10 {np.mean(rk < 10):.0%}, first 100 {np.mean(rk < 100):.0%}, first 1,000 {np.mean(rk < 1000):.0%} | true first half: best {fa.mean():.0%}, belief {ma.mean():.2f} | true second half: best {fb.mean():.0%}')
    out.update(rank_cv=rk)
lpa, lpb, lrho = em(pc, np.arange(n), say='all shapes,')
res = estep(pc, lpa, lpb, true)
ev, w = evid(res, lrho)
print(f'   shares learned on all shapes: evidence {(ev - ev0).mean():+.2f} (in sample) | layout beside {lrho[0].exp():.0%}')
for q in (0, 1):
    print(f'   layout {("beside", "above")[q]}: first halves {eff(lpa[q])} | second halves {eff(lpb[q])}')
if true is not None:
    ident(res, lrho, true, 'shares from all shapes (in sample)')
top = np.stack([np.concatenate([res[q][1].max(1).values.numpy()[:, None] * w[:, q:q + 1].numpy(), res[q][2].max(1).values.numpy()[:, None] * w[:, q:q + 1].numpy()], 1) for q in (0, 1)], 1)
print(f'   belief in the best first half of a shape (median) {np.median(top[:, :, 0].max(1)):.2f}, best second half {np.median(top[:, :, 1].max(1)):.2f}')
cnt = {f'N{h}{q}': (w[:, q, None] * res[q][k_]).sum(0).numpy() for q in (0, 1) for h, k_ in (('a', 1), ('b', 2))}        # counts of the last round, for shares that leave one shape out
np.savez(D / f'partem_{SET}_{m}{kw.get("tag", "")}.npz', gain=gain, ev=ev.numpy(), rho=lrho.numpy(), w=w.numpy(), alpha=ALPHA, temp=TEMP, ids=held if SET == 'check' else np.arange(n), **cnt, **{f'a{q}': lpa[q].cpu().numpy() for q in (0, 1)}, **{f'b{q}': lpb[q].cpu().numpy() for q in (0, 1)},
         **{f'ra{q}': res[q][1].numpy().astype('f2') for q in (0, 1)}, **{f'rb{q}': res[q][2].numpy().astype('f2') for q in (0, 1)}, **out)
print(f'done | {time.time() - t0:.0f}s')
