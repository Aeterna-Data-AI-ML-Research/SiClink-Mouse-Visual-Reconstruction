"""EXP262: does every character of recording 6 have the same character before it in all its repeats? Then the first 30 ms of a trial (before the picture reaches the cortex) would repeat from trial to trial of a character,
and the after-effect of the character before would sit in the measured mean responses, where no picture model can explain it. Repeatable share of the variance (one trial) by 10 ms steps, all units; recordings 1 to 4 as control (there the character before differs).
usage: early.py mouse"""
import sys, glob
import numpy as np
m = sys.argv[1]
U = '/Volumes/pics/kaggle/SiClink/Untitled/data/'
fs = [(f'recording {j}', U + f'official_dataset/train/{m}/session{j}.npz', 'target') for j in (1, 3)]
F6 = [x for x in sys.argv[2:]]
fs += [(f'recording 6 {"training" if "train" in f else "new shapes"}', f, None) for f in F6]
for name, f, _ in fs:
    z = np.load(f); 
    key = 'target' if 'target' in z.files else [k for k in z.files if k in ('sample', 'sample_index', 'group', 'trial_group')]
    if name.startswith('recording 6 new') and key != 'target':
        print(name, z.files, [z[k].shape for k in z.files])
    tp, s, u = z['trial_ptr'], z['spike_samples'], z[[k for k in z.files if 'unit' in k and z[k].shape == z['spike_samples'].shape][0]]
    n = len(tp) - 1; t = np.repeat(np.arange(n), np.diff(tp)); nu = int(u.max()) + 1
    if 'target' in z.files:
        g = z['target']
    else:
        g = np.repeat(np.arange(len(z['group_ptr']) - 1), np.diff(z['group_ptr']))
    o = np.argsort(g, kind='stable'); K = np.bincount(g.astype(int)); K = int(K[K > 0].min()); C = len(np.unique(g))
    if K * C != n: print('   uneven repeats', n, C, K)
    out = []
    for a in range(0, 250, 10):
        k = (s >= a * 30) & (s < (a + 10) * 30)
        X = np.zeros((n, nu), 'f4'); np.add.at(X, (t[k], u[k]), 1)
        X = X[o].reshape(C, K, nu) if K * C == n else None
        X = X - X.mean((0, 1)); tot = (X**2).sum() / (n - 1)
        M = X.mean(1); wi = ((X - M[:, None])**2).sum() / (C * (K - 1)); be = (M**2).sum() / (C - 1) * K
        out.append((be - wi) / K / tot * 100)
    print(f'{m} {name:26s} {C} pictures x {K}: repeatable share in % by 10 ms: ' + ' '.join(f'{v:.2f}' for v in out), flush=True)
