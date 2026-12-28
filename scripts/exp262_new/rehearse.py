"""EXP262: rehearsal of the final setting with 16 repeats (cloud/job59.sh, job69.sh, job70.sh), paired over characters.      usage: rehearse.py name reference_mouse1 reference_mouse2"""
import glob
import sys
import numpy as np
R = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp262/'
f = lambda n, k, m: next(iter(sorted(glob.glob(R + f'cloud?/r7_{n}{k}_{m}.npz'))[::-1]), None)
for m, ref in zip(('mice1', 'mice2'), sys.argv[2:4]):
    D = []
    for k in range(1, 8):
        a, b = f(ref, k, m), f(sys.argv[1], k, m)
        if a and b:
            a, b = np.load(a), np.load(b)
            assert (a['held_ids'] == b['held_ids']).all()
            d = b['scores'][1] - a['scores'][1]
            D.append(d)
            print(f"{m} part {k}: {ref} {a['scores'][1].mean():.2f} -> {sys.argv[1]} {b['scores'][1].mean():.2f} ({d.mean():+.2f} +- {d.std() / len(d)**.5:.2f})")
    if D:
        d = np.concatenate(D)
        print(f'{m} together {d.mean():+.2f} +- {d.std() / len(d)**.5:.2f}, {len(d)} characters')
