"""EXP269: official OCF of two mouse 1 drawings (q = entry of Dec 27, weights 1; t = package out9, added kinds x4) against the best candidate's picture, for the real shapes where that candidate
leads every clearly different picture by 5 nats or more (hits.py). The answer is a BELIEVED picture, not a known one: a diagnosis of the risk of the weights, nothing is fed back.   usage: hitscore.py"""
import sys
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / 'scripts/exp260_task4'))
import ocfdiff
h = np.load('/tmp/siclink262/hits_mice1.npz'); s, tr, lead, src = h['shape'], h['truth'].astype('u1'), h['lead'], h['src']
dr = {k: np.load(R / f'runs/exp260_task4/final_mice1_{k}.npz')['images'][s] for k in ('q', 't')}
sc = {k: ocfdiff.fast(v.astype('f4') / 255, tr) for k, v in dr.items()}; d = sc['t'] - sc['q']
names = ['practice', 'structure', 'rare', 'joined rc1', 'joined rc2']
print(f'{len(s)} shapes with a lead of 5 or more: drawing q {sc["q"].mean():.1f}, drawing t {sc["t"].mean():.1f}, t - q {d.mean():+.2f} +- {d.std() / len(d)**.5:.2f}')
for lo, hi in ((5, 8), (8, 99)):
    k = (lead >= lo) & (lead < hi); print(f'   lead {lo} to {hi}: {int(k.sum())} shapes, q {sc["q"][k].mean():.1f}, t {sc["t"][k].mean():.1f}, t - q {d[k].mean():+.2f}')
for i, n in enumerate(names):
    k = src == i
    if k.any(): print(f'   answer from {n:10s}: {int(k.sum()):2d} shapes, q {sc["q"][k].mean():.1f}, t {sc["t"][k].mean():.1f}, t - q {d[k].mean():+.2f}')
print('   per shape (lead, q, t):', ' '.join(f'{l:.0f}:{a:.0f}/{b:.0f}' for l, a, b in sorted(zip(lead, sc['q'], sc['t']), reverse=True)))
allq, allt = (np.load(R / f'runs/exp260_task4/final_mice1_{k}.npz')['images'] for k in ('q', 't'))
same = ocfdiff.fast(allt.astype('f4') / 255, (allq >= 128).astype('u1')); print(f'all 300 shapes: drawing t scored against drawing q as the answer: mean {same.mean():.1f}, shapes below 50: {int((same < 50).sum())}')
