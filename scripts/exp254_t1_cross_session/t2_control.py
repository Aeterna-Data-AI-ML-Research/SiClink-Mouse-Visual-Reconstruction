"""EXP254: does the label-free noisy-channel combination of t2_fuse.py work where the truth is known?

Held-out days from EXP231 (four per mouse, 2,408 glyphs, truth on the diagonal). One decoder contributes only its picks, the
other its scores. OCF is from the approximate table. Run from the main checkout with PYTHONPATH=.
"""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp252_neuroclip_t3'))
from siclink.exp121_core.common import fold_ctx
from fuse4 import sink, util
import t2_fuse as F
torch.set_num_threads(4); R = Path('runs/exp231_t2_cnn_fusion'); U = util(); n = 2408; ar = torch.arange(n)


def temp(Ls):
    g = np.geomspace(.05, 8, 40); return float(g[int(np.argmin([sum(float((torch.logsumexp(L / t, 1) - L.diagonal() / t).mean()) for L in Ls) for t in g]))])


def em(L, v, SS):
    best = None
    for b in (0., 4., 8., 12., 16., 24.):
        q = b * SS; q = q.clone(); q.fill_diagonal_(-1e9); C = (q - torch.logsumexp(q, 0, keepdim=True))[v]; off, on = torch.logsumexp(L + C, 1), L[ar, v]
        for a in np.r_[.001, np.arange(.02, .96, .02)]:
            ll = float(torch.logaddexp(on + np.log(a), off + np.log(1 - a)).mean())
            if best is None or ll > best[0]: best = (ll, float(a), b)
    return best[1:]


D = {}
for f in range(4):
    ids = np.asarray(fold_ctx(f)['ids'])
    for m in ('mice1', 'mice2'):
        c = np.load(R / f'f{f}/cnn_{m}_outer.npy'); D[f, m] = (ids, torch.as_tensor(np.load(R / f'f{f}/exp192_{m}_d3.npz')['L']), torch.as_tensor(np.asarray(c, 'f4')).reshape(n, n))
T = {(k, m): temp([D[f, m][k + 1] for f in range(4)]) for k in (0, 1) for m in ('mice1', 'mice2')}; print('temperatures', {k: round(v, 3) for k, v in T.items()})
for strong, soft, lab in ((0, 1, 'EXP192 picks + CNN scores'), (1, 0, 'CNN picks + EXP192 scores')):
    rows = []
    for (f, m), x in D.items():
        ids = x[0]; u = U[ids][:, ids]; SS = F.S[ids][:, ids]; A = torch.log_softmax(x[strong + 1] / T[strong, m], 1); B = torch.log_softmax(x[soft + 1] / T[soft, m], 1); v = (sink(A) @ u.T).argmax(1); o = lambda a: float(u[a, ar].mean()); a, b = em(B, v, SS)
        q = b * SS; q = q.clone(); q.fill_diagonal_(-1e9); C = (q - torch.logsumexp(q, 0, keepdim=True))[v] + np.log(1 - a); C[ar, v] = np.log(a); r = [o(v), o((sink(B) @ u.T).argmax(1)), float((v == ar).float().mean()), a]
        for c in (.4, .7, 1.): r.append(o((sink(c * B + C) @ u.T).argmax(1)))
        r.append(o((sink(.6 * A + .6 * B) @ u.T).argmax(1))); rows.append(r)
    r = np.array(rows); print(lab); print('   fold/mouse   picks  soft   true acc  est acc | c=.4   .7    1.0  | full scores of both')
    for (f, m), q in zip(D, r): print(f'   f{f} {m}   {q[0]:.2f}  {q[1]:.2f}  {q[2]:.3f}  {q[3]:.3f} | {q[4]:.2f} {q[5]:.2f} {q[6]:.2f} | {q[7]:.2f}')
    print('   mean gain over the picks alone: c=.4', (r[:, 4] - r[:, 0]).mean().round(2), 'c=.7', (r[:, 5] - r[:, 0]).mean().round(2), 'c=1', (r[:, 6] - r[:, 0]).mean().round(2), 'full scores', (r[:, 7] - r[:, 0]).mean().round(2), 'folds improved at .7:', int((r[:, 5] > r[:, 0]).sum()), 'of 8', flush=True)
