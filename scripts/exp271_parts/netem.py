"""EXP271: the part shares learned again with the NETWORKS' fit of the pair pictures (pool of mkpool.py, predicted by fastpred.py) in place of the sum rule of partem.py, and pooled over both mice.
Model per shape: its recording comes from one picture of the pool; prior of a picture = layout share x share of its first half x share of its second half (made to sum to 1 over the pool);
fit = the response model at the temperature of the drawing step (3.5). EM as in partem.py, started from partem's shares.
Judged out of sample only (evidence in nats per shape, on the pool):   A: shares of partem.py from the other mouse (in use)   B: shares of this script from the other mouse
C: this script, both mice pooled, the shape itself left out (other mouse + own mouse without that shape).
Uses the unlabelled Task 4 test recordings (hosts' FAQ of Dec 28, answer 2).      usage: netem.py [pool=poolpp:pp] [alpha=.03] [iters=12] [temp=3.5]
writes /tmp/siclink262/netem_<mouse>.npz: a0 a1 b0 b1 rho (shares learned on that mouse, format of partem.py: a prior for the OTHER mouse); la0 la1 lb0 lb1 lrho [300, .]: per shape of that mouse, the pooled leave-one-out shares"""
import sys, time
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import data
t0 = time.time(); arg = dict(pool='poolpp:pp', alpha='.03', iters='12', temp='3.5'); arg.update(q.split('=') for q in sys.argv[1:])
ALPHA, ITERS, T = float(arg['alpha']), int(arg['iters']), float(arg['temp']); pool, tag = arg['pool'].split(':')
D, U = Path('/tmp/siclink260'), Path('/tmp/siclink262/up_bd')
side = np.load(R / 'runs/exp262/cloud17/hv_index.npz')['side']; zq = np.load(D / f'{pool}.npz'); pa, pb = zq['a'], zq['b']; q = side[pa] // 2
pos = np.zeros(len(side), int)
for k in range(4): pos[side == k] = np.arange((side == k).sum())
NS = [int((side == k).sum()) for k in range(4)]; ia, ib = pos[pa], pos[pb]; Q0, Q1 = q == 0, q == 1
lse = lambda x, ax: (lambda mx: mx + np.log(np.exp(x - np.expand_dims(mx, ax)).sum(ax)))(x.max(ax))


def prior(sh):
    """log prior of every pool picture; sh: a0 a1 b0 b1 [.., n] and rho [.., 2] (one set, or one per shape)"""
    lp = np.where(Q0, sh['rho'][..., 0:1], sh['rho'][..., 1:2]) + np.where(Q0, sh['a0'][..., ia % NS[0]], sh['a1'][..., ia % NS[2]]) + np.where(Q0, sh['b0'][..., ib % NS[1]], sh['b1'][..., ib % NS[3]])
    return lp - lse(lp, -1)[..., None]


def counts(Rs):
    """responsibilities [n shapes, pool] -> counts per first / second half of each layout and per layout, per shape"""
    f = lambda idx, msk, n: np.stack([np.bincount(idx[msk], weights=r[msk], minlength=n) for r in Rs])
    return dict(a0=f(ia, Q0, NS[0]), b0=f(ib, Q0, NS[1]), a1=f(ia, Q1, NS[2]), b1=f(ib, Q1, NS[3]), rho=np.stack([Rs[:, Q0].sum(1), Rs[:, Q1].sum(1)], 1))


def shares(N):
    o = {k: np.log((N[k] + ALPHA) / (N[k].sum(-1, keepdims=True) + ALPHA * N[k].shape[-1])) for k in ('a0', 'a1', 'b0', 'b1')}
    o['rho'] = np.log((N['rho'] + .5) / (N['rho'].sum(-1, keepdims=True) + 1.)); return o


LL, old = {}, {}
for m in ('mice1', 'mice2'):
    zb = np.load(U / f'b_{m}.npz'); H, noise = zb['H'], zb['noise']; l_ = np.load(U / f'lin_{m}.npz')
    Lw = np.linalg.cholesky(np.linalg.inv((H @ H.T + np.diag(noise**2 / 20)).astype('f8'))).astype('f4')
    x = np.load(D / f'e_{m}_6_{tag}.npz')['pred']; assert len(x) == len(pa) + 2748
    P = (x[2748:].astype('f4') @ l_['lin'] + l_['off']) @ Lw; del x
    dd = data(m, 6, '_famb', 300, .5, None, 'oofu'); assert np.allclose(H, dd['H']); Y = dd['Q'].astype('f4') @ Lw; del dd
    LL[m] = ((Y @ P.T - .5 * (P**2).sum(1)) / T).astype('f8'); del P
    zp = np.load(f'/tmp/siclink262/partem_real_{m}.npz'); old[m] = {k: zp[k].astype('f8') for k in ('a0', 'a1', 'b0', 'b1', 'rho')}
print(f'pool {pool}: {len(pa)} pictures, fit of both mice ready | {time.time() - t0:.0f}s', flush=True)
ev = lambda m, sh: lse(LL[m] + prior(sh), 1)


def em(m, fit, start):
    sh = start
    for it in range(ITERS):
        Rs = np.exp(LL[m][fit] + prior(sh)); Rs /= Rs.sum(1, keepdims=True); N = counts(Rs); sh = shares({k: v.sum(0) for k, v in N.items()})
    return sh, N


new, cnt, se = {}, {}, lambda x: f'{x.mean():+.2f} +- {x.std() / len(x)**.5:.2f}'
for m in LL:
    new[m], cnt[m] = em(m, np.arange(300), old[m])
flat = dict(a0=np.zeros(NS[0]), b0=np.zeros(NS[1]), a1=np.zeros(NS[2]), b1=np.zeros(NS[3]), rho=np.log(np.array([.5, .5])))
for m, o in (('mice1', 'mice2'), ('mice2', 'mice1')):
    e0, eA, eB = ev(m, flat), ev(m, old[o]), ev(m, new[o])
    tot = {k: cnt[m][k].sum(0) + cnt[o][k].sum(0) for k in cnt[m]}                       # pooled counts of both mice; every shape then leaves itself out
    loo = shares({k: tot[k][None] - cnt[m][k] for k in tot}); eC = lse(LL[m] + prior(loo), 1)
    rng = np.random.default_rng(3); p = rng.permutation(300); two = np.zeros(300)
    for f_, t_ in ((p[:150], p[150:]), (p[150:], p[:150])): two[t_] = ev(m, em(m, f_, old[m])[0])[t_]
    conc = lambda sh: int((np.cumsum(np.sort(np.exp(sh['a0']))[::-1]) < .5).sum()) + 1
    print(f'{m}: evidence per shape against all halves alike: A partem shares of {o} {se(eA - e0)} | B network shares of {o} {se(eB - e0)} | C pooled, shape left out {se(eC - e0)} | own mouse, two halves {se(two - e0)}')
    print(f'      B against A {se(eB - eA)} (above 0 in {np.mean(eB > eA):.0%}) | C against A {se(eC - eA)} (above 0 in {np.mean(eC > eA):.0%}) | C against B {se(eC - eB)} | first halves beside holding half the share: partem {conc(old[o])}, network {conc(new[o])}', flush=True)
    np.savez(f'/tmp/siclink262/netem_{m}.npz', **{k: new[m][k].astype('f4') for k in new[m]}, **{'l' + k: loo[k].astype('f4') for k in loo}, temp=T, alpha=ALPHA)
print(f'done | {time.time() - t0:.0f}s')
