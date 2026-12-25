"""EXP257: joins the three runs into one answer. Characters: summed evidence of the runs. Groups: average probability. Writes t1_clean.npz [2,720 answers]."""
import numpy as np
from gallery import *
Z = [np.load(OUT / f'final_{s}.npz') for s in (1, 2, 3)]
votes = np.bincount(np.concatenate([z['gal'] for z in Z]), minlength=C)
ev = np.zeros(C)
for z in Z: ev[z['gal'][300:]] += np.clip(z['lead'], -20, 20) + 21
gal = np.r_[np.arange(300), 300 + np.argsort(-(ev[300:]))[:40]]
pos = {c: k for k, c in enumerate(gal)}
P = np.zeros((8, 340, 340))
for z in Z:
    k = [pos.get(c, -1) for c in z['gal']]
    q = np.zeros((8, 340, 341))
    np.add.at(q, (slice(None), slice(None), k), z['post'])
    P += q[:, :, :340] / 3
P = np.stack([soft(np.log(p + 1e-6), np.arange(340), 100) for p in P])
top = np.stack([lsa(-np.log(p + 1e-9))[1] for p in P])
print('in all three runs', sum(votes[gal[300:]] == 3), 'of 40 | in two', sum(votes[gal[300:]] == 2), '| in one', sum(votes[gal[300:]] == 1), '|', ''.join(ch[c] for c in gal[300:]))
print('certainty per recording', P.max(2).mean(1).round(3), 'mean', P.max(2).mean().round(4))
np.savez(OUT / 't1_clean.npz', gal=gal, chars=np.array([ch[c] for c in gal]), post=P.astype('f4'), top=top, images=im[gal])
