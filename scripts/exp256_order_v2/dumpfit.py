"""EXP263: Task 3, mouse 2: readouts on what a stored network predicts for the hidden rehearsal trials (dump_{tag}_mice2_{1..4}.npz of cloud/job93.sh):
spikes N [trial, 5 parts of 50 ms, unit], predicted spikes lam [trial, 160 listed places, 5, unit], the network's own score ll [trial, 160] (Poisson, every unit and 5 ms bin on its own).
Rest r = (N - lam) / sqrt(lam). If the units were independent, the rests at the TRUE place would have the unit covariance. Readouts, all fitted on three recordings and judged on the fourth,
only on trials the network has not been trained on (not promoted):
  own      a * ll                                             (a fitted: the honest weight of the network's evidence)
  coarse   a * Poisson score of the 50 ms counts
  factK    a * ll + b * 1/2 sum_k (1 - 1/e_k) (u_k r)^2       shared directions u_k, e_k of the rests at the true place (K largest): deviations along them are forgiven as a Gaussian would
  learnK   a * ll + sum_f w_f r_f^2 + 1/2 sum_k (v_k r)^2     the same form, w and v learned to name the true place (Adam, weight decay)
Reported: share named right and bits (log2 of the probability of the true character among the 160 listed places).      usage: dumpfit.py tag"""
import sys
import math
import numpy as np
import torch
from pathlib import Path
tag, m, G = sys.argv[1], 'mice2', 2748
D = Path(__file__).resolve().parents[2] / 'runs/exp256_order_v2'
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(0)
Z = []
for j in range(1, 5):
    z = np.load(D / f'dump_{tag}_{m}_{j}.npz')
    true = torch.as_tensor((z['gap'] % G) == z['hid'][:, None])
    ok = torch.as_tensor(~z['prom']) & true.any(1)
    lam = torch.as_tensor(z['lam'].astype('f4')).flatten(2)[ok].to(dev)
    N = torch.as_tensor(z['N'].astype('f4')).flatten(1)[ok][:, None].to(dev)
    r = (N - lam) / (lam + .02).sqrt()
    Z.append(dict(r=r, pois=(N * (lam + 1e-6).log() - lam).sum(2), ll=torch.as_tensor(z['ll'].astype('f4'))[ok].to(dev), true=true[ok].to(dev)))
    print(f'{tag} recording {j}: {len(z["prom"])} hidden trials, promoted {int(z["prom"].sum())}, kept {int(ok.sum())}; features {r.shape[2]}', flush=True)


def judge(s, true):
    lp = torch.logsumexp(s.masked_fill(~true, -1e9), 1) - torch.logsumexp(s, 1)
    return float(true[torch.arange(len(s)), s.argmax(1)].float().mean()), float(lp.mean()) / math.log(2), lp


def fit(parts, train, steps=300, lr=.03, wd=0.):
    """parts(z) -> score; parameters are found by the caller; plain Adam on the mean log probability of the truth"""
    opt = torch.optim.Adam(parts.parameters(), lr=lr, weight_decay=wd)
    for _ in range(steps):
        loss = -sum(judge(parts(z), z['true'])[2].sum() for z in train) / sum(len(z['ll']) for z in train)
        opt.zero_grad(); loss.backward(); opt.step()
    return parts


class Own(torch.nn.Module):
    def __init__(s, key):
        super().__init__(); s.key, s.a = key, torch.nn.Parameter(torch.tensor(-.7))
    def forward(s, z):
        return s.a.exp() * z[s.key]


class Fact(torch.nn.Module):
    def __init__(s, U, e):
        super().__init__(); s.U, s.g = U, (1 - 1 / e); s.a, s.b = torch.nn.Parameter(torch.tensor(-.7)), torch.nn.Parameter(torch.tensor(-.7))
    def forward(s, z):
        return s.a.exp() * z['ll'] + s.b.exp() * .5 * (((z['r'] @ s.U)**2) * s.g).sum(2)


class Learn(torch.nn.Module):
    def __init__(s, U, e, F):
        super().__init__(); s.a = torch.nn.Parameter(torch.tensor(-.7)); s.w = torch.nn.Parameter(torch.zeros(F)); s.V = torch.nn.Parameter((U * (.3 * (1 - 1 / e)).sqrt()).clone())
    def forward(s, z):
        return s.a.exp() * z['ll'] + (z['r']**2 * s.w).sum(2) + .5 * ((z['r'] @ s.V)**2).sum(2)


res = {}
for h in range(4):
    train, test = [Z[i] for i in range(4) if i != h], Z[h]
    rt = torch.cat([z['r'][torch.arange(len(z['ll'])), z['true'].float().argmax(1)] for z in train])      # rests at the true place
    C = rt.T @ rt / len(rt)
    e, U = torch.linalg.eigh(C)
    e, U = e.flip(0), U.flip(1)
    if h == 0:
        print(f'rests at the true place ({len(rt)} trials of three recordings): mean square {float((rt**2).mean()):.3f} (1 = as predicted); largest eigenvalues {[round(float(x), 2) for x in e[:8]]}, median {float(e.median()):.2f}', flush=True)
    with torch.enable_grad():
        mods = {'own': fit(Own('ll'), train), 'coarse': fit(Own('pois'), train)}
        for K in (1, 3, 8, 20):
            mods[f'fact{K}'] = fit(Fact(U[:, :K], e[:K].clamp_min(1.0001)), train)
        for K in (8, 20):
            mods[f'learn{K}'] = fit(Learn(U[:, :K], e[:K].clamp_min(1.0001), U.shape[0]).to(dev), train, steps=400, lr=.01, wd=1e-3)
    with torch.no_grad():
        for k, md in mods.items():
            a = judge(md(test), test['true'])[:2]
            b = np.mean([judge(md(z), z['true'])[0] for z in train])
            res.setdefault(k, []).append((a[0], a[1], b))
print(f'{tag}: judged on the recording left out (named right; bits; named right on the three it was fitted on):')
for k, v in res.items():
    v = np.array(v)
    print(f'   {k:8s} {v[:, 0].mean():.4f} ({" ".join(f"{x:.3f}" for x in v[:, 0])})   bits {v[:, 1].mean():+.3f} ({" ".join(f"{x:+.2f}" for x in v[:, 1])})   fitted {v[:, 2].mean():.4f}')
