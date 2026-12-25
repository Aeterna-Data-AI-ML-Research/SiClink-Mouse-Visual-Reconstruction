"""EXP259: is there a rhythm in the spike times that runs on from trial to trial (mains hum, screen refresh, breathing)? Its phase would tell where in the sequence a trial belongs.
For every frequency: Fourier sum of each unit's spikes in a trial, minus the usual one (locked to the stimulus); product of a trial's sum with the conjugate of the earlier trial's sum, averaged over
known neighbours 1, 2, 5 and 20 steps apart. A running rhythm gives a constant phase step and a mean far from zero. z: size of the mean against chance (about 1 without a rhythm).
Control: the same with random pairs of trials.      usage: phase.py mouse session"""
import sys
import time
import numpy as np
import torch
sys.path.insert(0, '../exp256_order_v2')
from nce import OUT
from passchain import G, P
from groups2 import walks
m, j = sys.argv[1], int(sys.argv[2])
t0 = time.time()
J = np.load(OUT / 'joint_g3r.npz')
nx = torch.as_tensor(np.where(J['p'] > .5, J['j'], -1))
pv = torch.full_like(nx, -1)
for p in range(P):
    g = torch.where(nx[p] >= 0)[0]
    pv[p, nx[p, g]] = g
from nce import dev
W = walks(nx.to(dev), pv.to(dev), 40)
e = np.load(OUT / f'ev_{m}_{j}.npz')
lab, kind, U = e['label'], e['kind'], int(e['units'])
i = np.where(kind == 0)[0]
full = i[np.argsort(lab[i], kind='stable')]
post = np.load(OUT / f'passes_r4_{m}.npz')[f'post{j}']
f_, k_ = post.max(1), post.argmax(1)
at = np.where(f_ > .9, 4 * np.arange(G)[:, None] + k_, -1).T.reshape(-1)
t, u = e['t'][full], e['u'][full]
n = len(full)
r, c = np.where(t >= 0)
ms, un = t[r, c] / 30., u[r, c].astype(np.int64)
key = r.astype(np.int64) * U + un
pairs = {}
for lag in (1, 2, 5, 20):
    q = W[0][lag].cpu().numpy()
    a = np.where((at >= 0) & (q >= 0))[0]
    a = a[at[q[a]] >= 0]
    pairs[lag] = (at[a], at[q[a]])
pairs['random'] = (pairs[1][0], np.random.default_rng(0).permutation(pairs[1][1]))
print(f'{m}_{j}: {len(r)} spikes, neighbouring pairs {[len(v[0]) for v in pairs.values()]} | {time.time()-t0:.0f}s', flush=True)
F = np.r_[np.arange(2, 40, 1.), np.arange(40, 260, .5), np.arange(260, 1000, 1.)]
Z = {k: np.zeros(len(F)) for k in pairs}
for q, f in enumerate(F):
    w = np.exp(2j * np.pi * f * ms / 1000)
    S = (np.bincount(key, w.real, n * U) + 1j * np.bincount(key, w.imag, n * U)).reshape(n, U)
    S -= S.mean(0)
    S /= np.sqrt((np.abs(S)**2).mean(0)).clip(1e-6)
    for k, (a, b) in pairs.items():
        x = (S[a] * S[b].conj()).sum(1)
        Z[k][q] = np.abs(x.mean()) / (np.abs(x - x.mean())**2).mean()**.5 * len(x)**.5
print(f'frequencies done | {time.time()-t0:.0f}s')
for k, z in Z.items():
    hi = F >= 20
    o = np.argsort(-z * hi)[:8]
    print(f'  {k:>6}: below 20 Hz mean {z[~hi].mean():5.2f}; 20-1000 Hz mean {z[hi].mean():.2f}, largest', ' '.join(f'{F[a]:.1f}Hz:{z[a]:.1f}' for a in o))
np.savez(OUT.parent / f'exp259_overnight/phase_{m}_{j}.npz', F=F, **{str(k): v for k, v in Z.items()})
