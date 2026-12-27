"""EXP262: at which time, and in which strength of noise, is the repeatable response of recording 6 that no model predicts? Training trials only.
repeatable = mean over characters of the product of two different repeats on the whitened scale (whitening learned on the other half of the characters), with characters shuffled as the control; explained = 2 z.p - p.p with a common slope, honest predictions (oofu).
usage: when.py mouse"""
import sys, time
import numpy as np, torch
from pathlib import Path
T, t0, m, dv = Path('/tmp/siclink260'), time.time(), sys.argv[1], 'cuda'
Y = np.load(T/f'f_{m}_6.npz')['tr'].astype('f4'); o = np.load(T/f'oofu_{m}.npz')
ids = o['ids']; Y = torch.as_tensor(Y[ids], device=dv).double(); P = torch.as_tensor(o['pred'].astype('f8'), device=dv)
n, K, D = Y.shape; B = 12; U = D // B
Y = Y - Y.mean((0, 1)); P = P - P.mean(0)
rng = np.random.default_rng(0); half = torch.as_tensor(rng.permutation(n) % 2 == 0, device=dv)
def white(R, a):                                        # R [trials, d] noise; shrunk covariance to the power -1/2
    C = R.T @ R / len(R); C = (1 - a) * C + a * torch.diag(torch.diag(C)); l, V = torch.linalg.eigh(C)
    return V, l
def run(name, f, a=.45, bands=0):
    out = []
    for h in (half, ~half):
        A, b = Y[h][:, :, f], ~h
        R = ((A - A.mean(1, keepdim=True)) * (K / (K - 1))**.5).reshape(-1, len(f))
        V, l = white(R, a)
        W = V / l.clamp_min(1e-9).sqrt()
        z, p = Y[b][:, :, f] @ W, P[b][:, f] @ W
        z = z - z.mean(0)
        s = z.sum(1)
        rep = (s**2 - (z**2).sum(1)) / (K * (K - 1))         # per character and direction
        sh = z.clone()
        for k in range(1, K): sh[:, k] = z[torch.randperm(len(z), generator=torch.Generator().manual_seed(k)).to(dv), k]
        c = ((sh.sum(1))**2 - (sh**2).sum(1)) / (K * (K - 1))
        g = (z.mean(1) * p).sum() / (p**2).sum()
        e = 2 * g * z.mean(1) * p - g * g * p * p
        out.append((rep, c, e, l))
    r, c, e = (torch.cat([q[i] for q in out]) for i in range(3))
    q = r.sum(1); se = float(q.std() / len(q)**.5)
    print(f'{m} {name:34s} {len(f):5d} features | repeatable {float(q.mean()):7.3f} +- {se:.3f} | shuffled {float(c.sum(1).mean()):+7.3f} | explained {float(e.sum(1).mean()):7.3f}', flush=True)
    if bands:                                              # from the noisiest to the quietest directions
        k = np.array_split(np.arange(len(f))[::-1].copy(), bands)
        print('   directions from noisy to quiet, repeatable / explained: ' + ' '.join(f'{float(r[:, i].sum(1).mean()):.2f}/{float(e[:, i].sum(1).mean()):.2f}' for i in k))
# layout of the features: units x bins or bins x units? the bins of one unit have a common rate
v = Y.reshape(-1, D).std(0).cpu().numpy()
a1, a2 = v.reshape(U, B).mean(1).std() / v.std(), v.reshape(B, U).mean(0).std() / v.std()
ub = a1 > a2
idx = np.arange(D).reshape(U, B) if ub else np.arange(D).reshape(B, U).T      # [unit, bin]
print(f'{m}: {n} characters, {K} repeats, {U} units, layout {"unit x bin" if ub else "bin x unit"} ({a1:.2f}, {a2:.2f}); mean spread per bin {v[idx].mean(0).round(3)}')
g = lambda q: torch.as_tensor(np.sort(q.ravel()), device=dv)
run('everything', g(idx), bands=10)
for b in range(B): run(f'bin {b}', g(idx[:, b]))
run('bins 0-1', g(idx[:, :2])); run('bins 0-5', g(idx[:, :6])); run('bins 6-11', g(idx[:, 6:]))
