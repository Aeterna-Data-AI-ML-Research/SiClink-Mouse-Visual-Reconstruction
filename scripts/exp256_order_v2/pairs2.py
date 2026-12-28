"""EXP264: two neighbouring places that are BOTH open, placed together. arpair.py / arbp.py had tried this with one early network; here the pair score comes from the state (rests of the trials) and works inside the matching with all clues.
rest of trial a at place g = its unit counts - mean response to the character of g - state predicted from the known trials around g without the two direct neighbours. For known neighbours a ridge learns how the rest carries over to the next place;
s(a, b) = log likelihood ratio "b's rest follows from a's" against "b's rest is independent". Message to b: log sum_a q(a) exp(c s(a, b)) - e * sum_a q0(a) s(a, b); q without what b told a; the second term takes out what the filled-in neighbour gave already.
c, e chosen on three recordings, judged on the fourth. control=1: the scores of every pair of places are scrambled between the neighbour's candidates.
usage: pairs2.py [control=1] [K=40] [dist=1] mouse tags options of assign6.py ..."""
import sys
import time
import numpy as np
own = dict(q.split('=') for q in sys.argv[1:] if q.split('=')[0] in ('control', 'K', 'dist', 'store'))
sys.argv = [sys.argv[0]] + [q for q in sys.argv[1:] if q.split('=')[0] not in ('control', 'K', 'dist', 'store')]
import torch
import assign6 as A6
from assign6 import load, fit, match, judge, opt, tags, m, OUT, G
from clues6 import CH
from clues7 import rests, sets, state
torch.set_num_threads(3)
K, DIST, t0 = int(own.get('K', 40)), int(own.get('dist', 1)), time.time()
lse = lambda x, ax: np.logaddexp.reduce(x, ax)
D, extra = load(opt['reh'], tags, opt['free']), not int(opt['plain'])
W = [fit(D, [i for i in range(4) if i != j], extra) for j in range(4)]
g = (.85, .85 * 1.25)
R0 = [match(d, w, g) for d, w in zip(D, W)]
base = [judge(r, d) for r, d in zip(R0, D)]
print(f'{m} before: right {np.concatenate([b[0] for b in base]).mean():.4f} bits {np.mean([b[1].clip(-9).mean() for b in base]):.3f} | {time.time() - t0:.0f}s', flush=True)
nxt = np.full(5 * G, -1)
for p, ch in CH:
    if len(ch) > DIST: nxt[p * G + ch[:-DIST]] = p * G + ch[DIST:]
X = []
for j, d, r0 in zip(range(1, 5), D, R0):
    E, M, mean, xt, _ = rests(m, j, sets(m, opt['reh']), opt['free'], 2)
    P1, _, ex, _ = state(E, M, 1)
    F = E.shape[2]; Er = E.reshape(5 * G, F) - P1; k = M.reshape(-1) > 0; mean5 = np.tile(mean, (5, 1))
    i = np.flatnonzero(k & (nxt >= 0)); i = i[k[nxt[i]]]; A, B = Er[i], Er[nxt[i]]
    f = (np.arange(len(i)) // 100) % 5; V = Er[k].T @ Er[k] / k.sum(); V = .95 * V + .05 * np.diag(np.diag(V)); Vi = np.linalg.inv(V); sd = A.std(0) + 1e-6; A = A / sd
    AA, AB = [A[f == q].T @ A[f == q] for q in range(5)], [A[f == q].T @ B[f == q] for q in range(5)]; best = None
    for lam in (300., 1000., 3000., 10000.):
        pr = np.zeros_like(B)
        for q in range(5): pr[f == q] = A[f == q] @ np.linalg.solve(sum(AA) - AA[q] + lam * np.eye(F), sum(AB) - AB[q])
        s = 1 - ((B - pr)**2).sum() / (B**2).sum()
        if best is None or s > best[0]: best = (s, lam, pr)
    ll = lambda b_, p_: (b_ @ Vi * p_).sum(1) - .5 * (p_ @ Vi * p_).sum(1)
    sh = np.random.default_rng(0).permutation(len(i)); ti, tw = ll(B, best[2]), ll(B[sh], best[2])
    H = np.linalg.solve(sum(AA) + best[1] * np.eye(F), sum(AB)) / sd[:, None]                    # rest of a -> expected rest of b
    op = d['open'].numpy(); col = np.full(5 * G, -1); col[op] = np.arange(len(op)); a = op[(nxt[op] >= 0)]; a = a[col[nxt[a]] >= 0]; b = nxt[a]
    R = r0.numpy(); held = R.sum(0); a, b = (q[(held[col[a]] > .05) & (held[col[b]] > .05)] for q in (a, b))
    n = len(R); at = np.full((n, 5 * G), -1, 'i2'); at[np.arange(n)[:, None], d['gap']] = np.arange(d['gap'].shape[1])
    top = lambda c_: np.argsort(-R[:, c_], 0)[:K].T; ta, tb = top(col[a]), top(col[b])
    ra = xt[ta] - (mean5 + P1)[a][:, None]; rb = xt[tb] - (mean5 + P1)[b][:, None]; pa = ra @ H
    s = np.einsum('pbf,paf->pab', rb @ Vi, pa) - .5 * ((pa @ Vi) * pa).sum(2)[:, :, None]
    if 'control' in own: s = np.take_along_axis(s, np.random.default_rng(1).random(s.shape[:2]).argsort(1)[:, :, None], 1)
    print(f'recording {j}: carried over to the next place {best[0]:.4f} (ridge {best[1]:.0f}), known neighbours against exchanged ones {ti.mean():.3f} / {tw.mean():.3f} nats, {(ti > tw).mean():.3f} better; {len(a)} pairs of open places, spread of s {s.std():.2f} | {time.time() - t0:.0f}s', flush=True)
    x = dict(s=s.astype('f8'), ta=ta, tb=tb, ca=col[a], cb=col[b], ia=at[ta, a[:, None]], ib=at[tb, b[:, None]], same=ta[:, :, None] == tb[:, None], qa0=np.take_along_axis(R[:, col[a]].T, ta, 1), qb0=np.take_along_axis(R[:, col[b]].T, tb, 1)); X.append(x)


def solve(d, w, x, r0, c, e, its=3):
    s, R, ma, mb = x['s'], r0, 0., 0.
    la, lb = (x['s'] * x['qb0'][:, None]).sum(2), (x['s'] * x['qa0'][:, :, None]).sum(1)
    for it in range(its):
        Rn = R.numpy(); pa, pb = Rn[x['ta'], x['ca'][:, None]].astype('f8'), Rn[x['tb'], x['cb'][:, None]].astype('f8')
        cav = lambda p, q: (lambda v: v / np.maximum(v.sum(1, keepdims=True) + np.maximum(1 - p.sum(1, keepdims=True), .02), 1e-9))(p * np.exp(-np.clip(q, -8, 8)))
        qa, qb = cav(pa, ma), cav(pb, mb); oa, ob = np.maximum(1 - qa.sum(1), .02), np.maximum(1 - qb.sum(1), .02); cs = np.where(x['same'], -60., c * s)
        nb = np.logaddexp(lse(cs + np.log(qa + 1e-9)[:, :, None], 1), np.log(oa)[:, None]) - e * lb
        na = np.logaddexp(lse(cs + np.log(qb + 1e-9)[:, None], 2), np.log(ob)[:, None]) - e * la
        ma, mb = (.5 * ma + .5 * na, .5 * mb + .5 * nb) if it else (na, nb)
        add = np.zeros(d['gap'].shape)
        for t_, i_, v in ((x['ta'], x['ia'], ma), (x['tb'], x['ib'], mb)): ok = i_ >= 0; np.add.at(add, (t_[ok], i_[ok].astype(int)), v[ok])
        d2 = dict(d); d2['clue'] = d['clue'] + add; R = match(d2, w, g)
    return R


GR = [(0., 0.)] + [(c, e * c) for c in (.3, .6, 1.) for e in (0., 1.)]
S = [[base[j] if not c else judge(solve(D[j], W[j], X[j], R0[j], c, e), D[j]) for c, e in GR] for j in range(4)]
bits = np.array([[S[j][k][1].clip(-9).mean() for k in range(len(GR))] for j in range(4)]); right = np.array([[S[j][k][0].mean() for k in range(len(GR))] for j in range(4)])
for k, q in enumerate(GR): print(f'c {q[0]} e {q[1]}: right {right[:, k].mean():.4f} bits {bits[:, k].mean():.3f} by recording {bits[:, k].round(3)}')
pick = [int(bits[[i for i in range(4) if i != j]].mean(0).argmax()) for j in range(4)]; dif = np.concatenate([S[j][pick[j]][1].clip(-9) - base[j][1].clip(-9) for j in range(4)])
print(f'{m}{" CONTROL" if "control" in own else ""} chosen on the other three: right {np.concatenate([S[j][pick[j]][0] for j in range(4)]).mean():.4f}, bits {dif.mean():+.4f} +- {dif.std() / len(dif)**.5:.4f}, setting {[GR[q] for q in pick]} | {time.time() - t0:.0f}s')
