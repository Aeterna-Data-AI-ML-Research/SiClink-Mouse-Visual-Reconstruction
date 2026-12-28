"""EXP262: paired comparison of the variants of the weights of the further practice images (cloud/job71.sh, job72.sh) on 343 real characters, 5 repeats.      usage: zcomp.py reference name name..."""
import glob
import sys
import numpy as np
f = lambda n, m: np.load(sorted(glob.glob(f'/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp262/cloud?/v_{n}_{m}.npz'))[-1])['scores'][1]
for m in ('mice1', 'mice2'):
    a = f(sys.argv[1], m)
    print(m, f'{sys.argv[1]} {a.mean():.2f}', *(f'| {n} {f(n, m).mean():.2f} ({(f(n, m) - a).mean():+.2f} +- {(f(n, m) - a).std() / len(a)**.5:.2f})' for n in sys.argv[2:]))
