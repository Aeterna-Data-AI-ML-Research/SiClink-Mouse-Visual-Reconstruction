"""EXP259: the split-half test with a control that is really free of successions: training characters, all pairs masked that are closer than 4 places in any of the five known passes.
If the masked control drops to zero and Task 1 does not, the Task 1 trials were shown in an order that the recordings share."""
import numpy as np
D = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/'
E = D + 'exp259_overnight/'
J = np.load(D + 'exp256_order_v2/joint_g3r.npz')
nx = np.where(J['p'] > .5, J['j'], -1).astype(int)
c = [5]
j1 = np.load(D + 'exp256_order_v2/joint_t1.npz')['j'][0]
while len(c) < 340:
    c.append(int(j1[c[-1]]))
sets = dict(order=np.array(c), rnd=np.random.default_rng(0).permutation(2748)[:340])


def links(q, far):
    pos = np.full(2749, -1)
    pos[q] = np.arange(340)
    L = np.zeros((340, 340), bool)
    for p in range(5):
        h = q.copy()
        for d in range(far):
            h = np.where(h >= 0, nx[p][h], -1)
            k = np.where(h >= 0, pos[h], -1)
            L[np.arange(340)[k >= 0], k[k >= 0]] = True
    return L


off = ~np.eye(340, dtype=bool)
F = [(m, j) for m in ('mice1', 'mice2') for j in range(1, 5)]
Z = [dict(np.load(E + f't1H_{m}_{j}.npz')) for m, j in F]
mice = np.array([f[0] for f in F])


def test(n, keep, t):
    U = []
    for z in Z:
        K = np.minimum(z[n][:, t], 1.)
        K = K - K.mean(-1, keepdims=True) - K.mean(-2, keepdims=True)
        K = K[..., keep]
        U.append((K - K.mean(-1, keepdims=True)) / K.std(-1, keepdims=True))
    L, R = U[0].shape[-1], len(U[0])
    C = np.array([[np.mean([(a[k, x, y] * b[k, 1 - x, 1 - y]).sum() / L for k in range(R) for x in (0, 1) for y in (0, 1)]) for b in U] for a in U])
    o = []
    for m in ('mice1', 'mice2'):
        B = C[np.ix_(mice == m, mice == m)]
        o += [np.diag(B).mean(), B[~np.eye(4, dtype=bool)].mean()]
    return o + [C[np.ix_(mice == 'mice1', mice == 'mice2')].mean()]


for t, w in ((0, 'mild'), (1, 'mutual')):
    for n, keep, name in (('order', off, 'known order, all pairs'), ('order', off & ~links(sets['order'], 3) & ~links(sets['order'], 3).T, 'known order, neighbours masked'),
                          ('rnd', off, 'random, all pairs'), ('rnd', off & ~links(sets['rnd'], 3) & ~links(sets['rnd'], 3).T, 'random, neighbours masked'), ('t1', off, 'TASK 1')):
        v = test(n, keep, t)
        print(f'{w:6s} {name:32s} pairs {int(keep.sum())} | mouse 1 within {v[0]:+.4f} between {v[1]:+.4f} | mouse 2 within {v[2]:+.4f} between {v[3]:+.4f} | mouse 1 with mouse 2 {v[4]:+.4f}', flush=True)
print('true direct successions among the pairs: known order', int(links(sets['order'], 1).sum()), 'random', int(links(sets['rnd'], 1).sum()))
