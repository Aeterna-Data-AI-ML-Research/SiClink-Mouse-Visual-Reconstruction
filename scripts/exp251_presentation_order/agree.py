# Do links found in one mouse replicate in the other (independent recordings of the same sequence)?
import numpy as np
G = 2748
def dc(S):
    S = S.copy(); np.fill_diagonal(S, np.nan)
    S -= np.nanmean(S, 1, keepdims=True); S -= np.nanmean(S, 0, keepdims=True); np.fill_diagonal(S, -50); return S
M = {m: dc(sum(np.load(f'S_{m}_{s}.npy') for s in range(1, 5))) for m in ('mice1', 'mice2')}
def test(A, B, n):
    i = np.argsort(A, axis=None)[::-1][:n]; g, h = np.unravel_index(i, A.shape)
    fwd = (B[g] < B[g, h][:, None]).mean(1)        # percentile of the link in the other mouse
    bwd = (B[g] < B[h, g][None].T).mean(1)         # reversed direction = control
    return fwd, bwd
for a, b in (('mice1', 'mice2'), ('mice2', 'mice1')):
    for n in (200, 1000, 5000, 20000):
        f, r = test(M[a], M[b], n)
        print(f'top {n:6d} links from {a}: mean percentile in {b} {f.mean()*100:.1f}% (chance 50) | in top 1%: {np.mean(f > .99)*100:.1f}% | reversed control {r.mean()*100:.1f}%')
o = ~np.eye(G, dtype=bool)
print('off-diagonal correlation of link matrices m1 vs m2: %.4f | transposed control %.4f' % (np.corrcoef(M['mice1'][o], M['mice2'][o])[0, 1], np.corrcoef(M['mice1'][o], M['mice2'].T[o])[0, 1]))
