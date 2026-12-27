"""EXP262: predicted responses of the full models -> the 300 directions of the belief (matrices linG_{mouse}.npz of makebd.py), so that the files sent back are five times smaller.      usage: project300.py tag newtag [out folder]"""
import sys
import numpy as np
X, O = '/tmp/siclink260/', sys.argv[3] if len(sys.argv) > 3 else '/workspace/siclink/out/'
for m in ('mice1', 'mice2'):
    p, l = np.load(X + f'e_{m}_6{sys.argv[1]}.npz')['pred'], np.load(X + f'linG_{m}.npz')
    q = np.concatenate([(p[i:i + 32768].astype('f4') @ l['lin'] + l['off']).astype('f2') for i in range(0, len(p), 32768)])
    np.savez(O + f'e_{m}_6{sys.argv[2]}.npz', pred=q); print(m, sys.argv[2], q.shape, 'largest value', np.abs(q).max())
