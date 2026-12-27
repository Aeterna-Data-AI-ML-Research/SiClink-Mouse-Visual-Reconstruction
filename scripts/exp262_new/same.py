"""EXP262: are the members of a near-twin group the SAME picture as far as the responses can tell? Groups are found on repeats 1 to 10 only, the test uses repeats 11 to 20 only (no selection effect).
F = spread of the members' mean responses / what trial noise alone gives (1 = the same picture). Control: the same number of shapes taken at random, and one shape split into pretended members.
Then: belief of each member alone and of the group pooled. A DIAGNOSIS on this computer; nothing is fed back.      usage: same.py mouse [thr]"""
import sys
import numpy as np
from pathlib import Path
R0 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R0 / 'scripts/exp260_task4'))
from dec import T, data
m = sys.argv[1]
thr = float(sys.argv[2]) if len(sys.argv) > 2 else .9
rng = np.random.default_rng(8)
d = data(m, 6, '_famb', 300, .5, None, 'oofu')
f = np.load(T / f'f_{m}_6.npz')
Z = (f['te'].astype('f4').reshape(-1, f['te'].shape[2]) @ d['lin']).reshape(300, 20, -1)
s = Z.std(1, ddof=1).mean(0)
ok = s > 1e-6 * s.max()
Z = Z[:, :, ok] / s[ok]
M = Z.shape[2]
A, B = Z[:, :10], Z[:, 10:]
acc, rel = np.zeros((300, 300)), np.zeros(300)
for _ in range(20):
    p = rng.permutation(10)
    a, b = A[:, p[:5]].mean(1), A[:, p[5:]].mean(1)
    a, b = a - a.mean(0), b - b.mean(0)
    a /= np.linalg.norm(a, axis=1, keepdims=True); b /= np.linalg.norm(b, axis=1, keepdims=True)
    C = a @ b.T
    acc += (C + C.T) / 40; rel += np.diag(C) / 20
rho = acc / np.sqrt(np.outer(rel.clip(.05), rel.clip(.05)))
np.fill_diagonal(rho, -1)
lab = np.arange(300)
for i, j in zip(*np.nonzero(rho > thr)):
    a, b = lab[i], lab[j]
    if a != b:
        lab[lab == max(a, b)] = min(a, b)
u, c = np.unique(lab, return_counts=True)
gs = [np.flatnonzero(lab == g) for g in u[np.argsort(-c)] if (lab == g).sum() >= 2]


def F(X):
    """X [members, repeats, directions] -> between-member mean square over within-member mean square, averaged over directions"""
    k, n = X.shape[:2]
    mu = X.mean(1)
    between = n * ((mu - mu.mean(0))**2).sum(0) / (k - 1)
    within = ((X - mu[:, None])**2).sum((0, 1)) / (k * (n - 1))
    return float(between.mean() / within.mean())


print(f'{m}: {M} directions; groups found on repeats 1 to 10 (link above {thr}): sizes {[len(g) for g in gs][:25]} ({sum(len(g) for g in gs)} shapes)', flush=True)
fr = [F(B[rng.choice(300, 4, replace=False)]) for _ in range(300)]
fs = [F(B[i][rng.permutation(10)].reshape(2, 5, M)) for i in range(300)]
print(f'   F on repeats 11 to 20: 4 shapes at random {np.mean(fr):.2f} (5% {np.quantile(fr, .05):.2f}); one shape split in two (the same picture) {np.mean(fs):.2f} +- {np.std(fs):.2f}')
big = [g for g in gs if len(g) >= 3]
for g in big[:8]:
    print(f'      group of {len(g)}: F = {F(B[g]):.2f} (the same picture: 1 +- {np.sqrt(2 / (M * (len(g) - 1))) * 1.5:.2f})', flush=True)
pf = np.array([F(B[g]) for g in gs if len(g) == 2])
if len(pf):
    print(f'      {len(pf)} pairs: F mean {pf.mean():.2f}, median {np.median(pf):.2f}, below 1.15: {np.mean(pf < 1.15):.0%}; pairs of shapes at random {np.mean([F(B[rng.choice(300, 2, replace=False)]) for _ in range(400)]):.2f}')
allF = np.array([F(B[g]) for g in gs])
print(f'   all {len(gs)} groups: F mean {allF.mean():.2f}; groups with F below 1.15: {np.mean(allF < 1.15):.0%}')
