"""EXP264: columns from a stored network's predicted spikes (dump_{net}_{mouse}_{j}.npz: spikes N and prediction lam in 5 parts of 50 ms) and the state of clues9.py, in square roots of counts with the full covariance:
0 evidence of the prediction alone; 1 (trial - prediction) V^-1 state; 2 - state V^-1 state / 2; 3 the network's own score.   usage: dumpcols.py net [state tag]  -> clueD{tag}_p2_t2_mice2_{j}.npy (hidden rehearsal trials only)"""
import sys
import numpy as np
from pathlib import Path
from nce import OUT
from passchain import G
net, tag, m = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else ''), 'mice2'; W = Path('/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp262/cloud18')
L = np.linspace(0, 40, 4001); k = np.arange(120); lf = np.cumsum(np.log(np.maximum(k, 1))); T = np.array([(np.exp(k * np.log(max(l, 1e-9)) - l - lf) * np.sqrt(k)).sum() for l in L])       # mean square root of a Poisson count
for j in range(1, 5):
    z = np.load(W / f'dump_{net}_{m}_{j}.npz'); gap = np.load(OUT / f'gaps_p2_{m}_{j}.npz')['gap'].astype(int)[G:]; assert (z['gap'] == gap).all(), 'other list of places'; s = np.load(OUT / f'state9{tag}_p2_t2_{m}_{j}.npz'); Vi, P = s['Vi0'], s['P0'].astype('f4')
    N = np.sqrt(z['N'].astype('f4')).transpose(0, 2, 1).reshape(len(gap), -1); lam = z['lam'].astype('f4'); n, g, p, u = lam.shape; h = np.interp(lam, L, T).astype('f4').transpose(0, 1, 3, 2).reshape(n, g, -1); o = np.zeros((n, g, 4), 'f4')          # unit * 5 + part, as in clues6.counts
    for a in range(0, n, 64): q = P[gap[a:a + 64]]; hv = h[a:a + 64] @ Vi; qv = q @ Vi; o[a:a + 64, :, 0] = np.einsum('nf,ngf->ng', N[a:a + 64], hv) - .5 * (hv * h[a:a + 64]).sum(2); o[a:a + 64, :, 1] = ((N[a:a + 64, None] - h[a:a + 64]) * qv).sum(2); o[a:a + 64, :, 2] = -.5 * (qv * q).sum(2)
    o[:, :, 3] = z['ll'] if 'll' in z.files else 0; np.save(OUT / f'clueD{tag}_p2_t2_{m}_{j}.npy', o); print(j, 'done', o.std((0, 1)).round(2), flush=True)
