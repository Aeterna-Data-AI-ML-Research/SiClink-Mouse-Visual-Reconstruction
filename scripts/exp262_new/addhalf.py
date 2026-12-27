"""EXP262: poolxb (poolxv and bigpool) and halfpool.py together; kinds 2 and 5 (two halves) and kind 6 (thirds) keep their total weight, spread evenly over all images of the sort.
usage: addhalf.py weights_z1 encXB encHalf out [name=poolxc] [mice=mice1,mice2]      prints the weights for mbr.py"""
import sys
from pathlib import Path
import numpy as np
T = Path('/tmp/siclink260')
w, a, b, out = np.array([float(x) for x in sys.argv[1].split(',')]), *sys.argv[2:5]
arg = dict(x.split('=') for x in sys.argv[5:])
p, z = np.load(T / 'poolxb.npz'), np.load(T / 'halfpool.npz')
k0 = p['kind']
kind = np.concatenate([k0, (5 + z['fam'][2748:]).astype(k0.dtype)])
np.savez(T / f"{arg.get('name', 'poolxc')}.npz", images=np.concatenate([p['images'], z['images'][2748:]]), kind=kind, names=p['names'])
for m in arg.get('mice', 'mice1,mice2').split(','):
    x, y = np.load(T / f'e_{m}_6{a}.npz'), np.load(T / f'e_{m}_6{b}.npz')
    P, Y = x['pred'], y['pred']
    assert np.abs(P[:2748].astype('f4') - Y[:2748].astype('f4')).max() < .05, 'not the same models'
    np.savez(T / f'e_{m}_6{out}.npz', pred=np.concatenate([P, Y[2748:]]), held=x['held'], W=x['W'])
w = np.r_[w, np.zeros(45 - len(w))]
n0, n = np.bincount(k0, minlength=45), np.bincount(kind, minlength=45)
two, three = w[2] * n0[2] + w[5] * n0[5], w[6] * n0[6]
w[2] = w[5] = two / (n[2] + n[5])
w[6] = three / n[6]
print(','.join(f'{x:.5f}'.rstrip('0').rstrip('.') for x in w))
