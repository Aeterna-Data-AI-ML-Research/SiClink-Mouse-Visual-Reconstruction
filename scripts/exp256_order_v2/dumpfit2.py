"""EXP263: Task 3, mouse 2, second readout test on the dumps of cloud/job93.sh: does the evidence of some UNITS or some PARTS of the window deserve another weight than the rest?
v[trial, place, part, unit] = Poisson score of the 50 ms counts. Readouts, fitted on three recordings (Adam, small weight decay), judged on the fourth:
  own      a * ll                                   (ll = the network's own score in 5 ms bins)
  unit     a * ll + sum_u w_u * v_u                 (a correction per unit: negative = this unit's evidence counts less)
  part     a * ll + sum_b w_b * v_b                 (a correction per 50 ms part)
  both     a * ll + sum (w_u + w_b) * v
  two      a * ll(k8f) + b * ll(k9f)                the two networks together, own weights (yardstick for what a second network adds)
usage: dumpfit2.py tag [tag2]"""
import sys
import math
import numpy as np
import torch
from pathlib import Path
tag, m, G = sys.argv[1], 'mice2', 2748
tag2 = sys.argv[2] if len(sys.argv) > 2 else None
D = Path(__file__).resolve().parents[2] / 'runs/exp256_order_v2'
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(0)
Z = []
for j in range(1, 5):
    z = np.load(D / f'dump_{tag}_{m}_{j}.npz')
    true = torch.as_tensor((z['gap'] % G) == z['hid'][:, None])
    ok = true.any(1)
    lam = torch.as_tensor(z['lam'].astype('f4'))[ok].to(dev)                # [n, 160, 5, U]
    N = torch.as_tensor(z['N'].astype('f4'))[ok][:, None].to(dev)
    v = N * (lam + 1e-6).log() - lam
    d = dict(vu=v.sum(2), vb=v.sum(3), ll=torch.as_tensor(z['ll'].astype('f4'))[ok].to(dev), true=true[ok].to(dev))
    if tag2:
        d['ll2'] = torch.as_tensor(np.load(D / f'dump_{tag2}_{m}_{j}.npz')['ll'].astype('f4'))[ok].to(dev)
    Z.append(d)
U = Z[0]['vu'].shape[2]


def judge(s, true):
    lp = torch.logsumexp(s.masked_fill(~true, -1e9), 1) - torch.logsumexp(s, 1)
    return float(true[torch.arange(len(s)), s.argmax(1)].float().mean()), float(lp.mean()) / math.log(2), lp


class Read(torch.nn.Module):
    def __init__(s, kind):
        super().__init__(); s.kind = kind; s.a = torch.nn.Parameter(torch.tensor(-.7)); s.b = torch.nn.Parameter(torch.tensor(-.7)); s.wu = torch.nn.Parameter(torch.zeros(U)); s.wb = torch.nn.Parameter(torch.zeros(5))
    def forward(s, z):
        o = s.a.exp() * z['ll']
        if s.kind in ('unit', 'both'):
            o = o + (z['vu'] * s.wu).sum(2)
        if s.kind in ('part', 'both'):
            o = o + (z['vb'] * s.wb).sum(2)
        if s.kind == 'two':
            o = o + s.b.exp() * z['ll2']
        return o


res, par = {}, {}
for h in range(4):
    train, test = [Z[i] for i in range(4) if i != h], Z[h]
    for kind in ['own', 'unit', 'part', 'both'] + (['two'] if tag2 else []):
        md = Read(kind).to(dev)
        opt = torch.optim.Adam(md.parameters(), lr=.02, weight_decay=1e-3 if kind in ('unit', 'both') else 0)
        for _ in range(400):
            loss = -sum(judge(md(z), z['true'])[2].sum() for z in train) / sum(len(z['ll']) for z in train)
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            a = judge(md(test), test['true'])[:2]
            res.setdefault(kind, []).append((a[0], a[1], np.mean([judge(md(z), z['true'])[0] for z in train])))
            par.setdefault(kind, []).append((float(md.a.exp()), float(md.b.exp()), md.wu.detach().cpu().numpy().copy(), md.wb.detach().cpu().numpy().copy()))
print(f'{tag}: judged on the recording left out (named right; bits; named right on the three it was fitted on):')
for k, v in res.items():
    v = np.array(v)
    print(f'   {k:6s} {v[:, 0].mean():.4f} ({" ".join(f"{x:.3f}" for x in v[:, 0])})   bits {v[:, 1].mean():+.3f} ({" ".join(f"{x:+.2f}" for x in v[:, 1])})   fitted {v[:, 2].mean():.4f}   weight of ll {np.mean([p[0] for p in par[k]]):.3f}' + (f', of the second {np.mean([p[1] for p in par[k]]):.3f}' if k == 'two' else ''))
wu = np.mean([p[2] for p in par['unit']], 0)
print('   corrections per unit, sorted (weight of ll about ' + f'{np.mean([p[0] for p in par["unit"]]):.2f}): lowest ' + ' '.join(f'{i}:{wu[i]:+.2f}' for i in np.argsort(wu)[:8]) + ' | highest ' + ' '.join(f'{i}:{wu[i]:+.2f}' for i in np.argsort(-wu)[:8]))
print('   corrections per part of the window: ' + ' '.join(f'{x:+.3f}' for x in np.mean([p[3] for p in par['part']], 0)))
