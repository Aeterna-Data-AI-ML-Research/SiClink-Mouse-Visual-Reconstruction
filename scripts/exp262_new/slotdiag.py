"""EXP262: all pairs of parts at once (slots.py). (1) check: response to a pair = part A + part B - black picture? (2) the real shapes: evidence of every layout, drawing, pair of parts and pair of edges by the additive rule; which edges, drawings and parts do the shapes choose?
Yardstick: simulated real predictions of random pairs (their true parts found?).      A DIAGNOSIS on this computer, nothing is fed back.      usage: slotdiag.py mouse"""
import sys
import numpy as np
from diag import load, D
T = '/tmp/siclink260/'; m = sys.argv[1]; d = load(m); q, L = d['q'], d['L']; rng = np.random.default_rng(0); N = 2748
z = np.load(T + 'poolsl.npz'); M, parts, FR, nC = z['meta'], [str(x) for x in z['parts']], [str(x) for x in z['frames']], int(z['nC']); u = np.load(D / f'up_e/lin_{m}.npz')
X = (np.load(T + f'e_{m}_6_sl.npz')['pred'][N:].astype('f4') @ u['lin'] + u['off']) @ L; blank, X = X[0], X[1:] - X[0]; S, C = X[:-nC], X[-nC:]; ms, mc = M[:-nC], M[-nC:]; K = len(parts)
key = {tuple(r): i for i, r in enumerate(ms.tolist())}
ia = [key[(a, l, 0, e // 10, p)] if l < 2 else key[(a, 2, 0, e, -1)] for a, l, e, p, b in mc.tolist()]; ib = [key[(a, l, 1, e % 10, b)] if l < 2 else key[(a, 2, 1, e, b)] for a, l, e, p, b in mc.tolist()]
add = S[ia] + S[ib]; res = C - add; print(f'{m}: additive rule on {nC} pairs: share of the variance explained {1 - (res**2).sum() / ((C - C.mean(0))**2).sum():.3f}; error per direction {(res**2).mean():.2f} (total error of a real shape = 1), {[round(float((res[mc[:, 1] == l]**2).mean()), 2) for l in range(3)]} per layout')
A = np.c_[S[ia], S[ib]]; tr = rng.random(nC) < .8; f = [np.linalg.lstsq(np.c_[S[ia][tr][:, k], S[ib][tr][:, k], np.ones(tr.sum())], C[tr][:, k], rcond=None)[0] for k in range(300)]; f = np.array(f)
fit = S[ia] * f[:, 0] + S[ib] * f[:, 1] + f[:, 2]; r2 = (C - fit)[~tr]; print(f'   with a slope per direction: error {(r2**2).mean():.2f}'); v = ((C - fit)[tr]**2).mean(0); W = 1 / np.sqrt(1 + v)
SA, SB, c0 = (S * f[:, 0]) * W, (S * f[:, 1]) * W, (blank + f[:, 2]) * W
# all groups: drawing x layout x edge A x edge B (or frame)
grp = []
for a in range(3):
    for l in range(2):
        for i in range(7):
            for j in range(i, 7):
                if (a, l, 0, i, 0) in key and (a, l, 1, j, 0) in key: grp.append((a, l, i, j, key[(a, l, 0, i, 0)], key[(a, l, 1, j, 0)]))
    if a < 2:
        for k in range(len(FR)): grp.append((a, 2, k, -1, key[(a, 2, 0, k, -1)], key[(a, 2, 1, k, 0)]))
def score(x, top=3):
    """x [n, 300]: evidence by group: log mean likelihood; best pair of every group"""
    y = x * W - c0; n = len(y); le, best, arg = np.zeros((n, len(grp)), 'f4'), np.zeros((n, len(grp)), 'f4'), np.zeros((n, len(grp)), int)
    for g, (a, l, i, j, p, r) in enumerate(grp):
        A = SA[p:p + 1] if l == 2 else SA[p:p + K]; B = SB[r:r + K]; G = A @ B.T
        ea, eb = y @ A.T - .5 * (A**2).sum(1), y @ B.T - .5 * (B**2).sum(1)
        for s in range(0, n, 25):
            e = (ea[s:s + 25][:, :, None] + eb[s:s + 25][:, None] - G[None]).reshape(len(ea[s:s + 25]), -1); mx = e.max(1); best[s:s + 25, g] = mx; arg[s:s + 25, g] = e.argmax(1); le[s:s + 25, g] = mx + np.log(np.exp((e - mx[:, None]) / 1.5).mean(1)) * 1.5
    return le, best, arg
if __name__ == '__main__':
    i = np.flatnonzero(~tr)[:200]; le, be, ar = score(C[i] + blank + rng.normal(size=(len(i), 300)).astype('f4')); g = be.argmax(1); t = mc[i]
    pa = np.where(t[:, 1] < 2, ar[np.arange(len(i)), g] // K, -1); pb = ar[np.arange(len(i)), g] % K; G_ = np.array([x[:4] for x in grp])[g]
    print(f'   yardstick, {len(i)} random pairs with noise: layout right {np.mean(G_[:, 1] == t[:, 1]):.0%}, drawing right {np.mean(G_[:, 0] == t[:, 0]):.0%}, second part right {np.mean(pb == t[:, 4]):.0%}, both parts right {np.mean((pb == t[:, 4]) & ((t[:, 1] == 2) | (pa == t[:, 3]))):.0%}')
    misT = 2 * (be.max(1)) - ((C[i] + blank)**2 * 0).sum(1)
    le, be, ar = score(q); np.savez(D / f'slot_{m}.npz', le=le, be=be, ar=ar, grp=np.array([x[:4] for x in grp]), parts=np.array(parts), fr=np.array(FR))
    # against the practice pictures: best and mean evidence of the light ones, same weights W
    P = np.asarray(d['P'][np.sort(rng.choice(np.flatnonzero(d['ink'] < .22), 60000, replace=False))]); e = np.concatenate([q[s:s + 50] @ P.T - .5 * (P**2).sum(1) for s in range(0, 300, 50)]); lp = e.max(1)
    H = np.array([x[:4] for x in grp]); g = be.argmax(1); print('   drawing of the best pair', {n: int((H[g, 0] == k).sum()) for k, n in enumerate(('skel', 'font', 'bold'))}, '| layout', {n: int((H[g, 1] == k).sum()) for k, n in enumerate(('beside', 'above', 'frame'))})
    from diag import em
    pi = em(le / 1.5)
    for a in range(3): print('   share by drawing', ('skel', 'font', 'bold')[a], round(float(pi[H[:, 0] == a].sum()), 2), {('beside', 'above', 'frame')[l]: round(float(pi[(H[:, 0] == a) & (H[:, 1] == l)].sum()), 2) for l in range(3)})
    for l in range(2):
        t = np.zeros((7, 7)); [t.__setitem__((x[2], x[3]), t[x[2], x[3]] + p) for x, p in zip(H, pi) if x[1] == l]; print('   edges', ('beside', 'above')[l], '(rows: end of A .26 to .56, columns: start of B .34 to .64), shares in 1000:'); print('      ' + '\n      '.join(' '.join(f'{1000 * v:4.0f}' for v in r) for r in t))
