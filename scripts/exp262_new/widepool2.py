"""EXP262: the practice set with all 24 further families (fampool.py kinds 10-25, fampool2.py 26-29, fampool3.py 30-33).
Weights are fixed beforehand and not tuned: each of the first 20 families gets `share` (.02) of the total weight of the old practice set, each of the four composed ones `comp` (.10), split evenly over the images of the family.
usage: widepool2.py images encA encB,encC,encD out [share=.02] [comp=.1] [base=1,1,1,.5] [name=poolv] [mice=mice1,mice2]      encB-D: predictions for fampool, fampool2, fampool3"""
import sys
import numpy as np
from pathlib import Path
T = Path('/tmp/siclink260')
images, a, bs, out = sys.argv[1:5]
arg = dict(x.split('=') for x in sys.argv[5:])
share, comp, base, name = float(arg.get('share', .02)), float(arg.get('comp', .1)), [float(x) for x in arg.get('base', '1,1,1,.5').split(',')], arg.get('name', 'poolv')
p = np.load(T / f'{images}.npz')
im, kind, names = [p['images']], [p['kind'].astype('i2')], []
for f in ('fampool', 'fampool2', 'fampool3'):
    z = np.load(T / f'{f}.npz')
    im.append(z['images'][2748:])
    kind.append((10 + len(names) + z['fam'][2748:]).astype('i2'))
    names += [str(k) for k in z['names']]
kind = np.concatenate(kind)
assert len(names) == 24
np.savez(T / f'{name}.npz', images=np.concatenate(im), kind=kind, names=np.array(names))
for m in arg.get('mice', 'mice1,mice2').split(','):
    x = np.load(T / f'e_{m}_6{a}.npz')
    P = [x['pred']]
    for b in bs.split(','):
        y = np.load(T / f'e_{m}_6{b}.npz')['pred']
        assert np.abs(P[0][:2748].astype('f4') - y[:2748].astype('f4')).max() < .05, 'not the same models'
        P.append(y[2748:])
    P = np.concatenate(P)
    assert len(P) == len(kind)
    np.savez(T / f'e_{m}_6{out}.npz', pred=P, held=x['held'], W=x['W'])
w = np.zeros(34)
w[:len(base)] = base
tot = w[p['kind'].clip(0, 9)].sum()
n = np.bincount(kind, minlength=34)[10:]
w[10:30], w[30:] = share * tot / n[:20], comp * tot / n[20:]
print(','.join(f'{x:.3f}'.rstrip('0').rstrip('.') for x in w))
print({k: (int(c), round(float(x), 2)) for k, c, x in zip(names, n, w[10:])}, file=sys.stderr)
