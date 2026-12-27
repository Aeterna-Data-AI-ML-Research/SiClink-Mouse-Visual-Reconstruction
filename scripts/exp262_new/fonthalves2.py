"""EXP262: are the new Task 4 shapes halves of ANY two characters of the hosts' font (fonthalves.py)? A DIAGNOSIS on this computer: nothing goes back into a model, weight or drawing.
Response of a pair = A r(first half) + B r(second half) + c, fitted on 4,500 pairs predicted as whole pictures; the error of this rule is added to the error model of the pair.
Every shape against all pairs of halves (8.0 million left/right, 3.3 million upper/lower). Gain = evidence of the best pair - evidence of the best practice image, in nats, each with its own error model.
Yardsticks: (1) check characters with a clean cut: MEASURED responses (5 repeats), their own two halves are in the stock; with and without their own halves;
(2) pairs drawn the way a program would (cuts meet, centred), simulated from the model at 20 repeats; (3) 300 other check characters without a clean cut (no true pair in the stock).      usage: fonthalves2.py mouse cloud_dir [controls]"""
import sys
import time
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
t0, m, CL = time.time(), sys.argv[1], Path(sys.argv[2])
rng = np.random.default_rng(5)
d = data(m, 6, '_famb', 300, .5, None, 'oofu')
P, Y, noise, H, held, Q = d['P'], d['Y'], d['noise'], d['H'], d['held'], d['Q']
kind = np.load(T / 'pool.npz')['kind']
C = np.load(CL / f'hvP_{m}_0.npy').astype('f4')
z = np.load(CL / 'hv_index.npz')
side, src, pa, pb, pk = z['side'], z['src'], z['pa'], z['pb'], z['pk']
nS = len(side)
S, W = C[:nS], C[nS:]
assert len(W) == len(pk), (len(W), len(pk))
M = P.shape[1]
rule = {}
for q in (0, 1):
    fitr, tst = np.flatnonzero(pk == q), np.flatnonzero(pk == 2 + q)
    X = np.concatenate([S[pa[fitr]], S[pb[fitr]], np.ones((len(fitr), 1), 'f4')], 1)
    h = len(fitr) * 4 // 5
    B = np.linalg.solve(X[:h].T @ X[:h] + 30 * np.eye(X.shape[1]), X[:h].T @ W[fitr[:h]])
    e = W[fitr[h:]] - X[h:] @ B
    Xt = np.concatenate([S[pa[tst]], S[pb[tst]], np.ones((len(tst), 1), 'f4')], 1)
    et = W[tst] - Xt @ B
    v = W[fitr[h:]].var(0).sum()
    print(f'{m} {("left/right", "upper/lower")[q]}: the sum rule explains {1 - (e**2).sum() / len(e) / v:.3f} of unseen pairs with parts in place, {1 - (et**2).sum() / len(et) / W[tst].var(0).sum():.3f} of pairs that were centred | {time.time() - t0:.0f}s', flush=True)
    rule[q] = (B.astype('f4'), (et.T @ et / len(et)).astype('f8'))
NC = {q: (np.flatnonzero(side == 2 * q), np.flatnonzero(side == 2 * q + 1)) for q in (0, 1)}


def run(name, q_, K, own=None, drop=False):
    """q_ [n, M] responses, own [n] (kind of pair, first half, second half): the true pair, or None. drop: the true halves are taken out"""
    base = H @ H.T + np.diag(noise**2 / K)
    A = np.linalg.inv(base).astype('f4')
    XA = P @ A
    l = q_ @ XA.T - .5 * (XA * P).sum(1)
    if own is not None and own.get('char') is not None:
        l[np.arange(len(q_)), own['char']] = -1e9                              # the whole picture itself does not count as a practice image
    old = l.max(1) - .5 * ((q_ @ A) * q_).sum(1) + .5 * np.linalg.slogdet(A.astype('f8'))[1]
    best = np.full((len(q_), 2), -1e9)
    arg = np.zeros((len(q_), 2, 2), int)
    rank = np.full(len(q_), -1)
    for q, (B, E) in rule.items():
        Aq = np.linalg.inv(base + E)
        Lq = np.linalg.cholesky(Aq).astype('f4')
        f, s = NC[q]
        a = S[f] @ B[:M] @ Lq
        b = S[s] @ B[M:2 * M] @ Lq
        y = (q_ - B[2 * M]) @ Lq
        cross = a @ b.T
        ua, ub = y @ a.T - .5 * (a**2).sum(1), y @ b.T - .5 * (b**2).sum(1)
        const = -.5 * (y**2).sum(1) + .5 * np.linalg.slogdet(Aq)[1]
        for i in range(len(q_)):
            va, vb = ua[i].copy(), ub[i].copy()
            ti = own is not None and own['q'][i] == q
            if ti and drop:
                va[f == own['a'][i]] = -1e9; vb[s == own['b'][i]] = -1e9
            v = vb[None] - cross
            v += va[:, None]
            k = int(v.argmax())
            r, c = divmod(k, len(s))
            best[i, q], arg[i, q] = v[r, c] + const[i], (f[r], s[c])
            if ti and not drop:
                rank[i] = int((v > v[np.searchsorted(f, own['a'][i]), np.searchsorted(s, own['b'][i])]).sum())
    g = best.max(1) - old
    w = best.argmax(1)
    t = f'   {name:66s} gain {g.mean():+6.2f} (median {np.median(g):+.1f}) | above 0 / 3 / 8: {np.mean(g > 0):.0%} / {np.mean(g > 3):.0%} / {np.mean(g > 8):.0%}'
    if own is not None and not drop:
        t += f' | true pair first {np.mean(rank == 0):.0%}, first 100: {np.mean(rank < 100):.0%}, first 10,000: {np.mean(rank < 10000):.0%}'
    pick = arg[np.arange(len(g)), w]
    t += f' | different first / second halves {len(set(pick[:, 0]))} / {len(set(pick[:, 1]))} of {len(g)}'
    print(t + f' | {time.time() - t0:.0f}s', flush=True)
    return g, pick, w


if 'controls' in sys.argv:
    # other sorts of shapes that are not in the practice set either: is the gain special to pairs, or does the looser pair model win for every strange shape?
    sim = lambda X, K: X + rng.normal(size=(len(X), M)).astype('f4') @ H.T + rng.normal(size=(len(X), M)).astype('f4') * noise / K**.5
    for f, e in (('fampool', '_fam'), ('fampool2', '_fam2'), ('fampool3', '_fam3')):
        zf = np.load(T / f'{f}.npz')
        fam, names = zf['fam'], [str(x) for x in zf['names']]
        X = np.load(T / f'e_{m}_6{e}.npz')['pred'].astype('f4') @ d['lin'] + d['off']
        for i, nm in enumerate(names):
            k = np.flatnonzero(fam == i)
            k = rng.choice(k, min(120, len(k)), replace=False)
            run('simulated: ' + nm, sim(X[k], 20), 20)
    sys.exit()
held = np.asarray(held)
ow = {0: {}, 1: {}}
for q in (0, 1):
    for h in NC[q][0]:
        if src[h] < 2748:
            ow[q][int(src[h])] = [h]
    for h in NC[q][1]:
        if src[h] < 2748:
            ow[q][int(src[h])].append(h)
cl = [(c, q) for c in held for q in (0,) if int(c) in ow[q]] + [(c, 1) for c in held if int(c) in ow[1] and int(c) not in ow[0]]
c_, q_ = np.array([x[0] for x in cl]), np.array([x[1] for x in cl])
own = dict(q=q_, a=np.array([ow[q][int(c)][0] for c, q in cl]), b=np.array([ow[q][int(c)][1] for c, q in cl]), char=c_)
none = np.array([c for c in held if int(c) not in ow[0] and int(c) not in ow[1]])
print(f'check characters: {len(c_)} with a clean cut (both own halves in the stock), {len(none)} without')
run('check characters with a clean cut, own halves in the stock, 5 rep.', Y[c_], 5, own)
run('the same, own halves taken out', Y[c_], 5, own, drop=True)
run('check characters without a clean cut, 5 repeats', Y[none], 5, dict(q=np.full(len(none), -1), char=none))
f = np.load(T / f'f_{m}_6.npz')
Z = (f['te'].astype('f4').reshape(-1, f['te'].shape[2]) @ d['lin']).reshape(300, 20, -1) + d['off']
run('REAL new shapes, 5 of their repeats', np.stack([Z[i, rng.choice(20, 5, replace=False)].mean(0) for i in range(300)]), 5)
g, pick, w = run('REAL new shapes, 20 repeats', Q, 20)
sim = lambda X, K: X + rng.normal(size=(len(X), M)).astype('f4') @ H.T + rng.normal(size=(len(X), M)).astype('f4') * noise / K**.5
i = np.concatenate([rng.choice(np.flatnonzero(pk == 2), 200, replace=False), rng.choice(np.flatnonzero(pk == 3), 100, replace=False)])
o = dict(q=pk[i] - 2, a=pa[i], b=pb[i], char=None)
run('simulated program-made pairs, true halves in the stock, 20 rep.', sim(W[i], 20), 20, o)
run('the same, true halves taken out', sim(W[i], 20), 20, o, drop=True)
i = rng.choice(np.flatnonzero(kind == 1), 300, replace=False)
run('simulated font characters of the practice set, 20 repeats', sim(P[i], 20), 20)
np.savez(f'/tmp/siclink262/fonthalves_{m}.npz', gain=g, pick=pick, w=w)
