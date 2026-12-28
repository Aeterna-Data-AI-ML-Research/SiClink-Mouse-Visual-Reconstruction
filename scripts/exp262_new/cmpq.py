"""EXP262: paired official scores of a cross-fitted variant (a0 judged on half 0, a1 on half 1) against a base run.      usage: cmpq.py half.npy a base mice [folder]"""
import sys
import numpy as np
L = sys.argv[5] if len(sys.argv) > 5 else '/workspace/siclink/out/'
h, a_, b_ = np.load(sys.argv[1]), sys.argv[2], sys.argv[3]
for m in sys.argv[4].split(','):
    s = {o: np.load(f'{L}v_{o}_{m}.npz')['scores'][1] for o in (a_ + '0', a_ + '1', b_)}
    a = np.where(h == 0, s[a_ + '0'], s[a_ + '1'])
    d = a - s[b_]
    print(f"{m}: base {s[b_].mean():.2f}, {a_} {a.mean():.2f}, difference {d.mean():+.2f} +- {d.std() / len(d)**.5:.2f} (half 0 {d[h == 0].mean():+.2f}, half 1 {d[h == 1].mean():+.2f})")
