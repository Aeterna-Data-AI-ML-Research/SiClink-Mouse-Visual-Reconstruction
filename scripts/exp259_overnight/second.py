"""EXP259: second pass over the gaps next to unknown trials. A network has scored every trial twice: without unknown neighbours ({tag}N) and with the likeliest trial filled in where its belief is at least 1/4 ({tag}L).
Blend: log(q exp(c L) + (1 - q) exp(c N)) / c, q = belief that the filled neighbours are right, c = weight of the networks in the final score.
usage: second.py mouse belief chain gaps tag[,tag...] [c=.22]        writes argap_{tag}M_{mouse}.npz"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp256_order_v2'))
from nce import OUT
G = 2748
m, belief, chain, gaps, tags = sys.argv[1:6]
opt = dict(q.split('=') for q in sys.argv[6:])
c = float(opt.get('c', .22))
J = np.load(OUT / f'joint_{chain}.npz')
nxt = np.where(J['p'] > .5, J['j'], -1).astype(int)
prv = np.full_like(nxt, -1)
for p in range(5):
    k = np.flatnonzero(nxt[p] >= 0)
    prv[p, nxt[p, k]] = k
Q = []
for j in range(1, 5):
    z = np.load(OUT / f'gaps_{belief}_{m}_{j}.npz')
    b = np.zeros(5 * G)
    np.maximum.at(b, z['gap'].astype(int).reshape(-1), z['p'].astype('f8').reshape(-1))
    b = np.where(b >= .25, b.clip(0, .999), 1.)          # not filled: both scores are the same there, so q does not matter
    g = np.load(OUT / f'gaps_{gaps}_{m}_{j}.npz')['gap'].astype(int)
    p, k = g // G, g % G
    q = np.ones(g.shape)
    for nb in (prv, nxt):
        h = nb[p, k]
        q *= np.where(h >= 0, b[p * G + h.clip(0)], 1.)
    Q.append(q)
for tag in tags.split(','):
    N, L = (np.load(OUT / f'argap_{tag}{v}_{m}.npz') for v in 'NL')
    out = {}
    for j in range(1, 5):
        a, b, q = N[f'll{j}'].sum(2).astype('f8'), L[f'll{j}'].sum(2).astype('f8'), Q[j - 1]
        w = np.logaddexp(np.log(q) + c * b, np.log(1 - q + 1e-9) + c * a) / c
        out[f'll{j}'] = np.repeat((w[:, :, None] / 3).astype('f4'), 3, 2)
    np.savez(OUT / f'argap_{tag}M_{m}.npz', **out)
print('blended', tags, 'mean share of filled places', round(float(np.mean([(q < 1).mean() for q in Q])), 3))
