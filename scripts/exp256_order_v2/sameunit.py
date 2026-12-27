"""EXP264: is unit n the same cell in every recording of a mouse? For every pair of recordings: correlation over the 2,748 characters between the average response of unit u in one and unit v in the other; does u fit itself best?
Also the firing rate and the share of units whose own match is not first."""
import sys
import numpy as np
from clues6 import DATA
G = 2748
for m, nu in (('mice1', 134), ('mice2', 78)):
    R, rate = {}, {}
    for j in range(1, 5):
        d = np.load(DATA + f'train/{m}/session{j}.npz'); tp, u, s = d['trial_ptr'], d['unit_index'].astype(int), d['spike_samples'].astype(int); nt = len(tp) - 1; t = np.repeat(np.arange(nt), np.diff(tp)); X = np.zeros((nt, nu, 5), 'f4'); np.add.at(X, (t, u, np.minimum(s // 1500, 4)), 1); o = np.argsort(d['target'], kind='stable'); X = np.sqrt(X[o]).reshape(G, 4, nu, 5).mean(1); rate[j] = np.bincount(u, minlength=nu) / nt / .25; X -= X.mean(0); R[j] = X / (np.sqrt((X**2).sum(0)) + 1e-6)
    for a, b in ((1, 2), (1, 3), (1, 4), (2, 3), (3, 4)):
        C = np.einsum('gut,gvt->uv', R[a], R[b]) / 5; dg = np.diag(C).copy(); off = C.copy(); np.fill_diagonal(off, -1); best = off.max(1); bad = np.nonzero(best > dg)[0]; strong = dg > .02
        print(f'{m} recordings {a} and {b}: own correlation median {np.median(dg):.3f}, best other unit median {np.median(best):.3f}; another unit fits better for {len(bad)} of {nu} units, clearly (by .03) for {[(int(q), int(off[q].argmax()), round(float(dg[q]), 3), round(float(best[q]), 3)) for q in bad if best[q] > dg[q] + .03]}; rate correlation {np.corrcoef(np.log(rate[a] + .01), np.log(rate[b] + .01))[0, 1]:.3f}', flush=True)
    r = np.stack([rate[j] for j in range(1, 5)]); print(m, 'units whose rate changes more than threefold between recordings:', [(int(q), np.round(r[:, q], 2).tolist()) for q in np.nonzero(r.max(0) / (r.min(0) + .02) > 3)[0]][:20])
