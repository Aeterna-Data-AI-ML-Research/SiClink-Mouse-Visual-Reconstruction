"""EXP256: finer time structure. usage: passes.py mouse
(1) does the repeat number follow time?  classifier repeat 0 vs 3 (training), 0-4 vs 15-19 (Task 1)
(2) is every character shown once per pass?  Then the slow activity of a character's repeats, seen before the character responds (0-40 ms), must
    be negatively correlated (they avoid each other in time); random order gives 0. Slow directions = shared by 0-20 and 20-40 ms of a trial.
(3) how concentrated is slow activity: groups (clusters) in the slow directions"""
import sys, numpy as np, torch
from nce import Rec, dev; from slow import counts; from blocks_fn import cv
m = sys.argv[1]
for j in range(1, 5):
    r = Rec(m, j); kind, lab = np.asarray(r.kind), np.asarray(r.label); rep = np.zeros(r.n, int)
    for k in (0, 1):
        i = np.where(kind == k)[0]; o = i[np.argsort(lab[i], kind='stable')]; n = 4 if k == 0 else 20; rep[o] = np.tile(np.arange(n), len(o) // n)
    X = counts(r, 0, 250); X4 = counts(r, 0, 40); out = []
    for k, a, b in ((0, [0], [3]), (0, [1], [2]), (1, [0, 1, 2, 3, 4], [15, 16, 17, 18, 19])):
        q = torch.as_tensor((kind == k) & np.isin(rep, a + b), device=dev); y = torch.as_tensor(np.isin(rep, b), device=dev)[q]; out.append(f'{cv(X[q], y):.3f}')
    i = torch.as_tensor(np.where(kind == 2)[0], device=dev); out.append(f'Task 3 file order {cv(X[i], torch.arange(len(i), device=dev) >= len(i) // 2):.3f}')
    res = []
    for k, n in ((0, 4), (1, 20)):
        i = np.where(kind == k)[0]; o = torch.as_tensor(i[np.argsort(lab[i], kind='stable')], device=dev)
        A, B = counts(r, 0, 20)[o], counts(r, 20, 40)[o]; Z = X4[o]
        z = lambda x: (x - x.mean(0)) / x.std(0).clamp_min(1e-3)
        A, B, Z = z(A), z(B), z(Z); C = (A.T @ B / len(A)).cpu().double(); C = (C + C.T) / 2; e, v = torch.linalg.eigh(C); D = Z @ v[:, -8:].flip(1).float().to(dev); D = z(D).reshape(-1, n, 8)
        s = D.sum(1); icc = ((s**2 - (D**2).sum(1)).mean(0) / (n * (n - 1))).cpu().numpy(); res.append(f"{'train' if k == 0 else 'T1'} {np.round(icc, 3)} s.e. {(2 / (len(s) * n * (n - 1)))**.5:.4f}")
    print(m, j, 'repeat 0 vs 3 / 1 vs 2 / T1 early vs late:', *out, '| repeat correlation, 8 slow directions:', ' ; '.join(res), flush=True)
