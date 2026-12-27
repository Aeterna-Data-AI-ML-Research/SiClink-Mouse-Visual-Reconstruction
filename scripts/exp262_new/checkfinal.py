"""EXP262: checks of the finished drawings of the 600 real shapes before they go into the notebook: number, ids, different images, ink, equal to a training character, likeness to the submitted drawings.
Mac only.      usage: checkfinal.py out_mouse1 out_mouse2      (files /tmp/siclink260/final_{mouse}_{out}.npz)"""
import sys
import numpy as np
from pathlib import Path
T, R = Path('/tmp/siclink260'), Path('/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp260_task4')
known = np.load(T / 'pool.npz')['images'][:2748]
kb = np.packbits(known >= 128, axis=-1).reshape(2748, -1)
total = 0
for m, o, old in (('mice1', sys.argv[1], 'final_mice1_g.npz'), ('mice2', sys.argv[2], 'final_mice2_h.npz')):
    z, a = np.load(T / f'final_{m}_{o}.npz'), np.load(R / old)
    x, y = z['images'], a['images']
    f6 = np.load(T / f'f_{m}_6.npz')['ids']
    assert x.shape == (300, 64, 64) and x.dtype == np.uint8 and (z['ids'] == a['ids']).all() and (z['ids'] == f6).all()
    xb = np.packbits(x >= 128, axis=-1).reshape(300, -1)
    d = np.unpackbits(xb[:, None] ^ kb[None], axis=-1).sum(-1).min(1)
    same = int((d == 0).sum())
    total += same
    print(f'{m}: {len(np.unique(x.reshape(300, -1), axis=0))} different images of 300, ids as submitted and as in the recording, ink {x.mean() / 255:.3f} (submitted {y.mean() / 255:.3f}), empty {(x.max((1, 2)) < 128).sum()}, '
          f'exactly a training character after rounding {same} (submitted {int((np.unpackbits(np.packbits(y >= 128, axis=-1).reshape(300, -1)[:, None] ^ kb[None], axis=-1).sum(-1).min(1) == 0).sum())}), '
          f'correlation with the submitted drawing: median {np.median([np.corrcoef(p.ravel(), q.ravel())[0, 1] for p, q in zip(x.astype("f4"), y.astype("f4"))]):.2f}')
print('exactly a training character, both mice:', total)
