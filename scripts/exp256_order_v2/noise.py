"""Does trial-specific activity continue across a boundary, or only the previous character's average response?

For a true link g -> h, one of the 4 x 4 trial pairs is the real neighbour. If trial noise continues, that single cell stands out (interaction);
if only the evoked response carries over, a whole column (the right trial of h) stands out for all four trials of g.
Links come from sessions 1-3 only and from the first score, which was never trained on boundaries. Tested on session 4.
"""
import numpy as np, torch
from em import R4, G, OUT, dev
pi = torch.as_tensor(np.load(OUT / 'pi_no4.npy')).to(dev); gen = torch.Generator().manual_seed(0)
def cells(r, i, j): a = r.a.reshape(G, 4, -1)[i]; b = r.b.reshape(G, 4, -1)[j]; return torch.einsum('nad,nbd->nab', a, b) + r.u.reshape(G, 4)[i][:, :, None] + r.v.reshape(G, 4)[j][:, None] + np.log(r.n)
def stats(M):
    I = M - M.mean(1, keepdim=True) - M.mean(2, keepdim=True) + M.mean((1, 2), keepdim=True); c = M.mean(1); c = c - c.mean(1, keepdim=True); row = M.mean(2); row = row - row.mean(1, keepdim=True); f = lambda x: (float(x.mean()), float(x.std() / len(x)**.5))
    return dict(mean=f(M.mean((1, 2))), best_column=f(c.amax(1)), best_row=f(row.amax(1)), best_cell_after_row_and_column=f(I.amax((1, 2))))
i, j = torch.where(pi > .9); print('links p>.9:', len(i))
for tag, nm in (('', 'score v1 (inside-trial training only)'), ('v2no4', 'score v2')):
    for rec in ('mice1_4', 'mice2_4'):
        r = R4(rec, tag=tag); p = torch.randperm(G, generator=gen).to(dev); A, B, C = stats(cells(r, i, j)), stats(cells(r, i, p[j])), stats(cells(r, j, i)); print(nm, rec)
        for k in A: print(f'   {k:32s} links {A[k][0]:+.3f}  random partner {B[k][0]:+.3f}  reversed {C[k][0]:+.3f}   (s.e. {A[k][1]:.3f})  z {(A[k][0]-B[k][0])/np.hypot(A[k][1],B[k][1]):+.1f}', flush=True)
