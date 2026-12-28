"""EXP262: the practice set with the further families of fampool.py. Kinds 0 to 3 as in pool.npz, kind 10 + i = family i.
Weights are fixed beforehand and not tuned: every further family gets the same total weight, `share` (default .03) of the old practice set, split evenly over its images.
usage: widepool.py images encA encB out [share=.03] [base=1,1,1,.5] [name=poolw] [mice=mice1,mice2]     joins pool + fampool and the predictions e_{mouse}_6{encA} + e_{mouse}_6{encB}; prints the weights for mbr.py"""
import sys
import numpy as np
from pathlib import Path
T = Path('/tmp/siclink260')
images, a, b, out = sys.argv[1:5]
arg = dict(x.split('=') for x in sys.argv[5:])
share, base, name = float(arg.get('share', .03)), [float(x) for x in arg.get('base', '1,1,1,.5').split(',')], arg.get('name', 'poolw')
p, z = np.load(T / f'{images}.npz'), np.load(T / 'fampool.npz')
fam = z['fam'][2748:]
kind = np.concatenate([p['kind'].astype('i2'), 10 + fam.astype('i2')])
np.savez(T / f'{name}.npz', images=np.concatenate([p['images'], z['images'][2748:]]), kind=kind)
for m in arg.get('mice', 'mice1,mice2').split(','):
    x, y = np.load(T / f'e_{m}_6{a}.npz'), np.load(T / f'e_{m}_6{b}.npz')
    assert np.abs(x['pred'][:2748].astype('f4') - y['pred'][:2748].astype('f4')).max() < .05, 'not the same models'
    np.savez(T / f'e_{m}_6{out}.npz', pred=np.concatenate([x['pred'], y['pred'][2748:]]), held=x['held'], W=x['W'])
w = np.zeros(10 + fam.max() + 1)
w[:len(base)] = base
tot = w[p['kind'].clip(0, 9)].sum()
n = np.bincount(fam)
w[10:] = share * tot / n
print(','.join(f'{x:.3f}'.rstrip('0').rstrip('.') for x in w))
print({str(k): (int(c), round(float(x), 2)) for k, c, x in zip(z['names'], n, w[10:])}, file=sys.stderr)
