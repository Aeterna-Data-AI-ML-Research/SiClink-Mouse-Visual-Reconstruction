"""EXP264: which hidden trials are still named wrongly? Share right by the number of known direct neighbours of the true place, by the trial's own spikes, by how many places in a row are open, and what the real test trials look like in the same respect.   usage: failwhere.py mouse DECODE"""
import sys
import numpy as np
from nce import OUT
from passchain import G
from clues6 import CH
from clues7 import rests, sets
m, dec = sys.argv[1:3]; H = sets(m, 'p2'); J = np.load(OUT / 'joint_g3r.npz'); nm = [str(x) for x in J['names']]; PV, NX = np.full(5 * G, -1), np.full(5 * G, -1); R = []
for p, ch in CH: PV[p * G + ch[1:]] = p * G + ch[:-1]; NX[p * G + ch[:-1]] = p * G + ch[1:]
for j in range(1, 5):
    E, M, mean, xt, _ = rests(m, j, H, 't2', 1); M = M.reshape(-1); h = H[j]; tru = J['post'][nm.index(f'{m}_{j}')][h, 3].argmax(1) * G + h; z = np.load(OUT / f'gaps_{dec}_{m}_{j}.npz'); P = np.zeros((len(h), G), 'f4'); np.add.at(P, (np.arange(len(h))[:, None].repeat(160, 1), z['gap'][G:] % G), z['p'][G:])
    k = lambda N_: np.where(N_[tru] >= 0, M[N_[tru]], 0); both = k(PV) + k(NX); w = np.zeros(5 * G)
    for p, ch in CH: c = M[p * G + ch]; w[p * G + ch] = np.convolve(c, np.ones(11))[5:5 + len(c)]
    spk = (xt[G:]**2).sum(1); err = np.sqrt(((xt[G:] - mean[h])**2).mean(1)); R.append(np.c_[P.argmax(1) == h, both, w[tru], spk.argsort().argsort() / len(h), err.argsort().argsort() / len(h), P[np.arange(len(h)), h], P.max(1)])
R = np.concatenate(R); r = R[:, 0]; tab = lambda q: ', '.join(f'{v:g}: {100 * r[q == v].mean():.0f}% ({(q == v).sum()})' for v in np.unique(q))
print(f'{m} {dec}: right {100 * r.mean():.1f}%'); print('  by known direct neighbours', tab(R[:, 1])); print('  by known places among the 10 around', tab(np.clip(R[:, 2], 4, 10))); print('  by the trial\'s spikes, quarters low to high', tab(np.floor(4 * R[:, 3]))); print('  by the size of its rest, quarters', tab(np.floor(4 * R[:, 4])))
print('  belief of the true character when wrong: quantiles', np.round(np.quantile(R[r == 0, 5], [.1, .25, .5, .75, .9]), 3), '| belief of the chosen one when wrong', np.round(np.quantile(R[r == 0, 6], [.1, .5, .9]), 2))
for j in range(1, 5):
    e, M, *_ = rests(m, j, {i: np.zeros(0, int) for i in range(1, 5)}, 't3', 1); M = M.reshape(-1); op = np.nonzero(M == 0)[0]; k = lambda N_: np.where(N_[op] >= 0, M[N_[op]], 0); b = k(PV) + k(NX); print(f'  real recording {j}: open places {len(op)}, with 0, 1, 2 known neighbours', np.round(np.bincount(b.astype(int), minlength=3) / len(op), 2))
