"""EXP262: the chosen setting against the new drawing step alone (f) on parts that were not used for any choice (cloud/job61.sh).      usage: confirm.py"""
import glob
import numpy as np
R = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp262/'
for m, names in (('mice1', ('ha', 'hl')), ('mice2', ('ha',))):
    for n in names:
        D = []
        for k in (5, 6, 7, 0):
            f = glob.glob(R + f'cloud?/p_{n}{k}_{m}.npz')
            if not f:
                continue
            a, b = np.load(R + f'pairs/d_{m}_6_bestx_f{k}.npz'), np.load(f[0])
            assert (a['held_ids'] == b['held_ids']).all()
            d = b['scores'][1] - a['scores'][1]
            D.append(d)
            print(f"{m} {n} part {k}: f {a['scores'][1].mean():.2f} -> {b['scores'][1].mean():.2f} ({d.mean():+.2f} +- {d.std() / len(d)**.5:.2f})")
        if D:
            d = np.concatenate(D)
            print(f'{m} {n} together: {d.mean():+.2f} +- {d.std() / len(d)**.5:.2f}, {len(d)} characters')
