"""EXP255: compare the v10 and our own gallery on the characters where they differ, and calibrate the size of a misleading lead."""
import numpy as np
from audit import OUT, R, pool
ch, im = pool(); z = np.load(OUT / 'audit.npz'); gal, tot, m1, m2 = z['gal'], z['tot'], z['m1'], z['m2']; key = {(p >= 128).tobytes(): i for i, p in reversed(list(enumerate(im)))}
own = np.array([key.get((p >= 128).tobytes(), -1) for p in np.load(R.parent / 'Untitled/runs/exp232_235/public_corrected.npz')['pix']]); print('our gallery images not in the pool', (own < 0).sum()); a, b = sorted(set(gal) - set(own)), sorted(set(own) - set(gal)); print('only in v10', [ch[i] for i in a], '| only in ours', [ch[i] for i in b])
for i in a:
    r = int(np.flatnonzero(gal == i)[0]); print('  v10', ch[i], 'against ours:', [(ch[j], 'lead of ours', round(float(tot[r, j] - tot[r, i]), 1), 'm1', round(float(m1[r, j] - m1[r, i]), 1), 'm2', round(float(m2[r, j] - m2[r, i]), 1)) for j in b])
kn = np.flatnonzero(gal < 300); lead = np.array([np.delete(tot[r], gal[r]).max() - tot[r, gal[r]] for r in kn]); print('known characters: best rival minus truth, wrong cases', np.sort(lead[lead > 0]).round(1).tolist(), '| nearest right cases', np.sort(lead[lead < 0])[-8:].round(1).tolist(), 'median', np.median(lead).round(1))
nw = np.flatnonzero(gal >= 300); lead = np.array([np.delete(tot[r], gal[r]).max() - tot[r, gal[r]] for r in nw]); o = np.argsort(-lead)[:10]; print('least certain inferred characters:', [(ch[gal[nw[i]]], round(float(lead[i]), 1)) for i in o])
