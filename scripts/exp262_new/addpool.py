"""EXP262: adds further pictures as kind 45 to a practice set and its predictions.      usage: addpool.py base_pool base_enc add_pool add_enc out_pool out_enc [kind=45]      (add_pool: 2,748 training pictures first)"""
import sys
import numpy as np
from pathlib import Path
T = Path('/tmp/siclink260')
bp, be, ap, ae, op, oe = sys.argv[1:7]
K = int(sys.argv[7]) if len(sys.argv) > 7 else 45
p, a = np.load(T / f'{bp}.npz'), np.load(T / f'{ap}.npz')
n = len(a['images']) - 2748
np.savez(T / f'{op}.npz', images=np.concatenate([p['images'], a['images'][2748:]]), kind=np.concatenate([p['kind'], np.full(n, K, p['kind'].dtype)]), names=p['names'])
for m in ('mice1', 'mice2'):
    x, y = np.load(T / f'e_{m}_6{be}.npz'), np.load(T / f'e_{m}_6{ae}.npz')
    P, Y = x['pred'], y['pred']
    assert np.abs(P[:2748].astype('f4') - Y[:2748].astype('f4')).max() < .05, 'not the same models'
    np.savez(T / f'e_{m}_6{oe}.npz', pred=np.concatenate([P, Y[2748:]]), held=x['held'], W=x['W'])
print(f'{n} pictures added as kind {K}')
