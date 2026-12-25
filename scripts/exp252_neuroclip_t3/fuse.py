"""EXP252: add NeuroCLIP to our Task 3 posterior on the identical held-out queries used for EXP70 and EXP243.

Rows: 2 folds x 2 mice x 3 sessions x 2408 repeat-3 queries. For each session, the two fusion weights are fit by
likelihood on the mouse's other sessions only. Run from the main checkout. Usage: fuse.py SEEDS(e.g. 0,1) [--score]
"""
import sys, time, json
from pathlib import Path
import numpy as np, torch
from siclink.exp121_core.common import fold_ctx, util_t3
ONLY = [a[2:] for a in sys.argv if a.startswith('--mice')]
R = Path(__file__).resolve().parents[2] / 'runs/exp252_neuroclip_t3'; N = 2408; M = tuple(ONLY) or ('mice1', 'mice2')
torch.set_num_threads(4)
SEEDS = sys.argv[1].split(','); TF = 'anscombe'
def lsm(x): return x - torch.logsumexp(x, 1, keepdim=True)
def fit(A, Bs):
    """weights (a, b) minimising NLL of a*A + b*B; Newton steps on a convex problem"""
    w = torch.tensor([1., 0.] if A is not None else [0., 1.], dtype=torch.float64)
    for _ in range(12):
        g = torch.zeros(2, dtype=torch.float64); H = torch.eye(2, dtype=torch.float64) * 1e-6
        for a, b in zip(A or [None] * len(Bs), Bs):
            X = [a if a is not None else torch.zeros_like(b), b]; p = torch.softmax(w[0] * X[0] + w[1] * X[1], 1)
            m = [(p * x).sum(1) for x in X]
            for i in (0, 1):
                g[i] += (m[i] - X[i].diagonal()).mean()
                for j in (0, 1): H[i, j] += ((p * X[i] * X[j]).sum(1) - m[i] * m[j]).mean()
        w = w - torch.linalg.solve(H, g)
    return w
def sink(L, n=40):
    v = torch.zeros(L.shape[1], dtype=L.dtype)
    for _ in range(n):
        u = -torch.logsumexp(L + v, 1); v = -torch.logsumexp(L + u[:, None], 0)
    return torch.softmax(L + v, 1)
nc = {m: np.mean([np.load(R / f'll_{m}_{TF}_sd{s}.npy') for s in SEEDS], 0) for m in M}
rows = []; out = {}
for f in (0, 1):
    c = fold_ctx(f); ids = np.asarray(c['ids']); u = torch.as_tensor(util_t3(f)); ss = [int(x[-1]) - 1 for x in c['train_sessions']]
    for m in M:
        A = [torch.log(torch.as_tensor(np.load(f'.cache_tmp/exp216_220/outer_ref_f{f}_{m}_s{j}.npy')).clamp_min(1e-12)) for j in range(3)]
        Q = [lsm(torch.as_tensor(nc[m][s][np.ix_(ids, ids)])) for s in ss]
        for j in range(3):
            o = [k for k in range(3) if k != j]; t = time.time()
            w1 = fit(None, [Q[k] for k in o]); w0 = fit([A[k] for k in o], [torch.zeros_like(Q[k]) + 0 * Q[k] for k in o]) if False else None
            w = fit([A[k] for k in o], [Q[k] for k in o])
            P = dict(ours=torch.softmax(A[j], 1), ours_sink=sink(A[j]), nc_sink=sink(w1[1] * Q[j]), fused=torch.softmax(w[0] * A[j] + w[1] * Q[j], 1), fused_sink=sink(w[0] * A[j] + w[1] * Q[j]))
            row = dict(f=f, m=m, s=ss[j], w=w.tolist())
            for k, p in P.items():
                act = (p @ u.T).argmax(1).numpy(); out[f'{f}_{m}_{j}_{k}'] = ids[act].astype('i2')
                row[k] = (float(-torch.log(p.diagonal().clamp_min(1e-12)).mean()), float((p.argmax(1) == torch.arange(N)).float().mean()), float(u[act, torch.arange(N)].mean()))
            rows.append(row)
print('variant       NLL    top1%   approx-table OCF')
for k in ('ours', 'ours_sink', 'nc_sink', 'fused', 'fused_sink'):
    v = np.array([r[k] for r in rows]); print(f'{k:11s} {v[:,0].mean():.3f}  {100*v[:,1].mean():.2f}   {v[:,2].mean():.3f}   mice', v.reshape(2, len(M), 3, 3).mean((0, 2))[:, [1, 2]].round(3).tolist())
print('weights ours/nc', {m: np.mean([r['w'] for r in rows if r['m'] == m], 0).round(3).tolist() for m in M})
np.savez(R / f"actions_{'-'.join(SEEDS)}.npz", **out)
