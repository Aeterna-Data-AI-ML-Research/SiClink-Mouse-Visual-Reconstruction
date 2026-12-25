"""EXP256: spike-event files for the Task 2 session (unlabelled groups of four trials), same layout as prep.py, kind 3, label = group number"""
import numpy as np
from prep import load, OUT
for m in ('mice1', 'mice2'):
    d, nu = load(m, 'session5', 'test', 'task2'); p = d['trial_ptr'].astype(np.int64); n = len(p) - 1; gp = np.diff(d['group_ptr']); assert (gp == 4).all() and n == 10992; lab = np.repeat(np.arange(2748), 4); c = np.diff(p); t, u = d['spike_samples'].astype(np.int64), d['unit_index'].astype(np.int64); E = int(c.max())
    tr = np.repeat(np.arange(n), c); o = np.lexsort((t, tr)); t, u = t[o], u[o]; pos = np.arange(len(t)) - np.repeat(np.r_[0, np.cumsum(c)[:-1]], c); A = np.full((n, E), -1, 'i2'); B = np.zeros((n, E), 'u1'); A[tr, pos] = t; B[tr, pos] = u
    np.savez(OUT / f'ev_{m}_5.npz', t=A, u=B, label=lab.astype('i4'), kind=np.full(n, 3, 'u1'), units=nu, ids=np.asarray(d['sample_ids']).astype(str)); print(m, A.shape, nu, flush=True)
