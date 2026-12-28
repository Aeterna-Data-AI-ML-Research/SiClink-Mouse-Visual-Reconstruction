"""EXP262: poolv (widepool2.py) and the many simple signs of bigpool.py: kind 40 random strokes, 41 to 44 composed signs. The big families take over the total weight of their small versions (kinds 3 and 30 to 33), so only the number of images changes.
usage: widepool3.py weights_of_poolv encV encBig out [name=poolb] [base=poolv] [mice=mice1,mice2]      prints the weights for mbr.py"""
import sys
import numpy as np
from pathlib import Path
T = Path('/tmp/siclink260')
w0, a, b, out = [float(x) for x in sys.argv[1].split(',')], *sys.argv[2:5]
arg = dict(x.split('=') for x in sys.argv[5:])
p, z = np.load(T / f"{arg.get('base', 'poolv')}.npz"), np.load(T / 'bigpool.npz')
kind = np.concatenate([p['kind'], (40 + z['fam'][2748:]).astype('i2')])
np.savez(T / f"{arg.get('name', 'poolb')}.npz", images=np.concatenate([p['images'], z['images'][2748:]]), kind=kind, names=p['names'])
for m in arg.get('mice', 'mice1,mice2').split(','):
    x, y = np.load(T / f'e_{m}_6{a}.npz'), np.load(T / f'e_{m}_6{b}.npz')
    P, Y = x['pred'], y['pred']
    assert np.abs(P[:2748].astype('f4') - Y[:2748].astype('f4')).max() < .05, 'not the same models'
    np.savez(T / f'e_{m}_6{out}.npz', pred=np.concatenate([P, Y[2748:]]), held=x['held'], W=x['W'])
n = np.bincount(kind, minlength=45)
w = np.zeros(45)
w[:len(w0)] = w0
for new, old in [(40, 3)] + [(41 + i, 30 + i) for i in range(4)]:
    w[new], w[old] = w[old] * n[old] / n[new], 0
print(','.join(f'{x:.5f}'.rstrip('0').rstrip('.') for x in w))
