"""EXP266: is the yardstick of the exact-match tests right on REAL data? Every "guess closed" verdict assumed that a true picture among the candidates stands about +10 (mouse 1) / +4 (mouse 2) above the best
other picture; that figure came from SIMULATED responses (prediction + model error + noise). Here the same margin for the 343 check characters of recording 6 (real responses, K repeats; the response model never saw
them; their true pictures are in the practice set), beside the simulation with the same K. Training recordings only.      usage: yard.py mouse"""
import sys, time
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
t0, m = time.time(), sys.argv[1]
rng = np.random.default_rng(3)
d = data(m, 6, '_famb', 300, .5, None, 'oofu')
P, noise, H, held, one = d['P'], d['noise'], d['H'], d['held'], d['one']
M = P.shape[1]; kind = np.load(T / 'pool.npz')['kind']
print(f'{m}: {len(held)} check characters, {len(P)} candidates')
for K in (1, 2, 5):
    A = np.linalg.inv(H @ H.T + np.diag(noise**2 / K)).astype('f4'); L = np.linalg.cholesky(A.astype('f8')).astype('f4')
    W = P @ L; h = .5 * (W**2).sum(1)
    near = [np.flatnonzero(((W - W[i])**2).sum(1) < 12) for i in held]                      # the true picture and its near copies
    def judge(q, name):
        e = (q @ L) @ W.T - h
        tr_ = e[np.arange(len(held)), held]; rank = (e > tr_[:, None]).sum(1)
        for a, nb in enumerate(near): e[a, nb] = -1e9
        mg = tr_ - e.max(1)
        mis = -2 * (tr_ - .5 * ((q @ L)**2).sum(1)) / M
        print(f'   K={K} {name:10s} true picture is first {np.mean(rank == 0):.2f}, in the first ten {np.mean(rank < 10):.2f}, median rank {int(np.median(rank))} | margin over the best other picture: mean {mg.mean():+6.1f}, median {np.median(mg):+6.1f}, share > 0: {np.mean(mg > 0):.2f}, > 5: {np.mean(mg > 5):.2f} | misfit of the truth {mis.mean():.2f}', flush=True)
    sel = np.stack([rng.permutation(5)[:K] for _ in held])
    judge(np.stack([one[i, s].mean(0) for i, s in zip(held, sel)]), 'REAL')
    judge(P[held] + rng.normal(size=(len(held), M)).astype('f4') @ H.T + rng.normal(size=(len(held), M)).astype('f4') * noise / K**.5, 'simulated')
print(f'{time.time() - t0:.0f}s')
