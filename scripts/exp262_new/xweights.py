"""EXP262: weights of poolxv + bigpool for a given weight of the kinds 4 to 7 (variants, halves, thirds, more strokes); the further families keep their share of the total (.02, composed ones .10), as in widepool2.py and widepool3.py.
usage: xweights.py w4 w5 w6 w7 [pool=poolxb]"""
import sys
import numpy as np
x = [float(v) for v in sys.argv[1:5]]
n = np.bincount(np.load(f"/tmp/siclink260/{dict(a.split('=') for a in sys.argv[5:]).get('pool', 'poolxb')}.npz")['kind'], minlength=45)
w = np.zeros(45)
w[:8] = [1, 1, 1, .5] + x
tot = (w * n)[:8].sum()
w[10:30], w[30:34] = .02 * tot / n[10:30], .1 * tot / n[30:34]
for new, old in [(40, 3)] + [(41 + i, 30 + i) for i in range(4)]:
    w[new], w[old] = w[old] * n[old] / n[new], 0
print(','.join(f'{v:.5f}'.rstrip('0').rstrip('.') for v in w))
