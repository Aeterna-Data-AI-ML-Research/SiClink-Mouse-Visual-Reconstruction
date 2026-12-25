"""EXP257, last step: adds the follow-table fingerprint (t1use.evidence) to the answers. Its scale is fitted on groups that the other evidence already settles
(certainty above .95), then halved, because it partly repeats what the session-to-session map knows. Writes t1_fused.npz."""
import numpy as np
from gallery import *
from t1use import evidence, n, ar
z = np.load(OUT / 't1_clean.npz'); K0 = np.load(OUT / 't1order2.npz')['Ks'].astype('f8'); L0 = np.log(z['post'].astype('f8') + 1e-7); inv0 = np.argsort(z['top'], 1)       # K0[r] is indexed by character: group inv0[r][c]
Kg = np.stack([k[np.ix_(t, t)] for k, t in zip(K0, z['top'])])                                                                    # by group
top, post = z['top'].copy(), z['post'].astype('f8'); half = float(arg.get('part', .5))
for it in range(6):
    inv = np.argsort(top, 1); K = np.stack([k[np.ix_(i, i)] for k, i in zip(Kg, inv)]); cert = np.stack([p[i, ar] for p, i in zip(post, inv)]); import t1use; t1use.cert = cert; new, P = [], []; ts = []
    for r in range(8):
        E = evidence(K, r, [1] * 8); E = (E - E.mean(1, keepdims=True)) / E.std(1, keepdims=True); E = E[top[r]]      # rows back to groups
        _, (fit, t) = temper(E, top[r], post[r].max(1) > .95); ts.append(t); J = L0[r] + half * t * E; P.append(soft(J, ar, 100)); new.append(lsa(-J)[1])
    new = np.stack(new); mv = (new != top).mean(1); top, post = new, np.stack(P); print('round', it, 'moved', mv.round(3), 'certainty', post.max(2).mean(1).round(3), 'mean', post.max(2).mean().round(4), 'scale', np.round(ts, 2), flush=True)
    if mv.max() == 0: break
print('changed against the start', (top != z['top']).sum(1), 'of 340')
np.savez(OUT / 't1_fused.npz', gal=z['gal'], chars=z['chars'], post=post.astype('f4'), top=top, images=(z['images'] >= 128).astype('u1') * 255)
