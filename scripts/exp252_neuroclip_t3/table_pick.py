"""EXP252: picks from one posterior under different approximate OCF tables, for exact scoring. python table_pick.py OUT POSTNAME [sessions]"""
import sys
import numpy as np, torch
from nc import N, OUT
A, B = (torch.as_tensor(np.load(OUT / f).astype('f4')) for f in ('util_full.npy', 'table2.npy')); out = {}; T = dict(old=A, new=B, mix=.5 * (A + B)); S = [int(c) for c in (sys.argv[3] if len(sys.argv) > 3 else '0123')]; ar = torch.arange(N); c = []
for m in ('mice1', 'mice2'):
    for j in S:
        p = torch.as_tensor(np.load(OUT / f'post_{sys.argv[2]}_{m}_{j}.npy').astype('f4')); a = {k: (p @ t.T).argmax(1) for k, t in T.items()}
        for k, v in a.items(): out[f'all_{m}_{j}_{k}'] = v.numpy().astype('i2')
        c.append([float((a['old'] == a[k]).float().mean()) for k in ('new', 'mix')])
print('share of picks unchanged: new', np.mean(c, 0)[0].round(3), 'mix', np.mean(c, 0)[1].round(3)); np.savez(OUT / f'actions_{sys.argv[1]}.npz', **out)
