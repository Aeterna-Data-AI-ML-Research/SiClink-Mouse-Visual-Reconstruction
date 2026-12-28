"""EXP266: is the set of 300 new shapes a DESIGN of a few parts in a few places (the same left part with several right parts and so on)? Model-free test on mean responses: in such a design the DIFFERENCE between
two shapes that share a part (x_ab - x_ab') appears again for every other shape pair with the same two parts (x_a'b - x_a'b'): parallelograms. For every pair of near shapes (each shape with its 15 nearest) the
smallest distance of its difference vector to the difference vector of a disjoint near pair, in units of the trial noise of such a double difference (1 = a perfect parallelogram, noise only).
Compared at the SAME number of repeats (5) with 300 training characters of the same recording (random, and the lightest third). Space: the response model's 300 directions, each scaled by its trial noise.
A DIAGNOSIS on this computer (Task 4 test recordings); nothing is fed back.      usage: para.py mouse"""
import sys, time
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
t0, m = time.time(), sys.argv[1]
rng = np.random.default_rng(11)
d = data(m, 6, '_famb', 300, .5, None, 'oofu'); noise, one, Q = d['noise'], d['one'], d['Q']
f, e = np.load(T / f'f_{m}_6.npz'), np.load(T / f'e_{m}_6_famb.npz'); W = e['W']; P = e['pred'].astype('f4') @ W; c = P[:2748].mean(0)
ev, V = np.linalg.eigh(np.cov((P[::3] - c).T)); V = np.ascontiguousarray(V[:, ::-1][:, :300])
te = ((f['te'].astype('f4') @ W - c) @ V); print(f'{m}: test trials projected, check against the stored means: largest difference {np.abs(te.mean(1) - Q).max():.4f}')
ink = (np.load(T / 'pool.npz')['images'][:2748] >= 128).mean((1, 2))


def stat(X, K, name, D=None):
    """X: shapes x repeats x directions, already in noise units"""
    x = X[:, :K].mean(1); n, M = x.shape
    sig = x.var(0) - 1 / K; keep = np.argsort(-sig)[:D or M]; x = x[:, keep]; M = x.shape[1]
    G = ((x[:, None] - x[None])**2).sum(2) / (M * 2 / K)                       # 1 = the same picture
    np.fill_diagonal(G, 1e9); nb = np.argsort(G, 1)[:, :15]
    I = np.repeat(np.arange(n), 15); J = nb.ravel(); g_ = G[I, J]; ok = g_ > 1.25; I, J, g_ = I[ok], J[ok], g_[ok]          # pairs that are clearly two pictures (1 = the same picture; 300 directions measure it to about +-.1)
    Dv = x[I] - x[J]; nn = (Dv**2).sum(1)
    best = np.full(len(I), 1e9, 'f4')
    for a in range(0, len(I), 500):
        dd = (nn[a:a + 500, None] + nn[None] - 2 * Dv[a:a + 500] @ Dv.T) / (M * 4 / K)
        bad = (I[a:a + 500, None] == I[None]) | (I[a:a + 500, None] == J[None]) | (J[a:a + 500, None] == I[None]) | (J[a:a + 500, None] == J[None])
        dd[bad] = 1e9; best[a:a + 500] = dd.min(1)
    rel = 2 * (best - 1) / (g_ - 1)                                               # part of the difference that is left over, noise taken off (0 = a perfect parallelogram, 1 to 2 = unrelated)
    rnd = np.median(G[G < 1e8])
    q = np.quantile(best, [.01, .05, .25, .5])
    print(f'   {name:44s} K={K:2d}, {M} directions: two shapes at random {rnd:.2f}, near pairs {len(I):4d} at {np.median(g_):.2f} | nearest other difference: 1% {q[0]:.2f}, 5% {q[1]:.2f}, 25% {q[2]:.2f}, median {q[3]:.2f} | share below 1.5: {np.mean(best < 1.5):.3f}, below 2: {np.mean(best < 2):.3f} | '
          f'part of the difference left over, median {np.median(rel):.2f}, share below .25: {np.mean(rel < .25):.3f}, below .5: {np.mean(rel < .5):.3f}', flush=True)
    return best


Xr = te / noise
for D in (300, 120):
    stat(Xr, 5, 'REAL SHAPES', D); stat(Xr[:, 5:], 5, 'REAL SHAPES, other repeats', D); stat(Xr, 20, 'REAL SHAPES', D)
    for s in range(2):
        stat(one[rng.choice(2748, 300, replace=False)] / noise, 5, f'training characters, 300 at random ({s})', D)
    lo = np.argsort(ink)[:916]; stat(one[rng.choice(lo, 300, replace=False)] / noise, 5, 'training characters, lightest third', D)
print(f'{time.time() - t0:.0f}s')
