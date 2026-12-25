import itertools, sys
import numpy as np
m = sys.argv[1]; G = 2748
z = [dict(np.load(f'c_{m}_{s}.npz')) for s in range(1, 5)]
def norm(c):
    x = np.sqrt(c.astype(np.float32) + .375)
    return (x - x.mean(0)) / (x.std(0) + 1e-6)
E = [norm(q['e']).reshape(G, 4, -1) for q in z]; U = E[0].shape[2]
pairs = [(a, b) for a in range(4) for b in range(a)]
K = {p: E[p[0]] @ E[p[1]].transpose(0, 2, 1) / U for p in pairs}
print(m, 'early 1v1 corr by file-order repeat (cross-session)\n', np.round(np.mean([k.mean(0) for k in K.values()], 0), 4))
P = np.array(list(itertools.permutations(range(4))))
rng = np.random.default_rng(0)
def best(k): return sum(k[:, i, P[:, i]] for i in range(4)).max(1).mean()
same = np.mean([best(k) for k in K.values()])
rand = np.mean([best(E[a] @ E[b][rng.permutation(G)].transpose(0, 2, 1) / U) for a, b in pairs])
print('best 4x4 assignment score: same glyph %.4f random glyph %.4f' % (same, rand))
for s in range(4):
    x = norm(z[s]['a']).reshape(G, 4, -1)
    R = (x - x.mean(1, keepdims=True)).reshape(G * 4, -1); R /= R.std(0) + 1e-6
    ev = np.linalg.eigvalsh(R.T @ R / len(R))[::-1]
    print('  s%d residual top eigenvalues' % (s + 1), np.round(ev[:8], 2), 'noise edge ~%.2f' % (1 + np.sqrt(U / len(R))) ** 2)
