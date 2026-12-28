"""EXP263: the sequence of cut stretches along the recovered order, all recordings: distances between neighbouring safe cuts (both trials of a pair silent for 79 samples), and tails of exactly cut trials. usage: cutseq.py mouse"""
import sys
import numpy as np
from collections import Counter
m, G, N = sys.argv[1], 2748, 7500
R = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2/'
src = open('/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp263_clock/cutclue.py').read()
exec(src[src.index('J = np.load(R'):src.index('LAM = [0')])
for nm in [f'{m}_{j}' for j in range(1, 5)]:
    at = AT[nm]
    D, D2, par, runs = Counter(), Counter(), [], []
    for p, q in chains:
        t = at[p, q]
        c = np.flatnonzero((t[:-1] >= 79) & (t[1:] >= 79))                      # starts of safe pairs
        c = c[np.r_[True, np.diff(c) > 1]]
        d = np.diff(c)
        D.update(d.tolist())
        D2.update((c[2:] - c[:-2]).tolist())
        runs.append(c)
    print(nm, 'safe pairs', sum(len(c) for c in runs), 'known places', int((at >= 0).sum()))
    print('   next safe pair after:', ' '.join(f'{k}:{v}' for k, v in sorted(D.items()) if v >= 4)[:700])
    c = max(runs, key=len)
    print('   longest chain, starts of the first 60 safe pairs:', c[:60].tolist())
