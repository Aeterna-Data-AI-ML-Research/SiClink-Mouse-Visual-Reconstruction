"""EXP260: the practice set without the extra images of pool2.py (first 61,628; recombined images with halves of check characters stay switched off) -> poolo.npz, e_{mouse}_6_AO.npz. Much faster to load."""
import numpy as np
T, n = '/tmp/siclink260/', 61628
p = np.load(T + 'poolx.npz')
np.savez(T + 'poolo.npz', images=p['images'][:n], kind=p['kind'][:n])
for m in ('mice1', 'mice2'):
    e = np.load(T + f'e_{m}_6_AX.npz')
    np.savez(T + f'e_{m}_6_AO.npz', pred=e['pred'][:n], held=e['held'], W=e['W'])
