"""EXP259: Task 1 in small form: per recording, trial responses in noise-whitened axes, reduced to the 80 directions in which characters differ most (fitted on training characters).
writes t1compact_{mouse}.npz: train [4, 2748, 4, 80], t1 [4, 340, 20, 80], ev [4, 80]     usage: t1compact.py mouse"""
import sys
import numpy as np
R = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/'
m, K = sys.argv[1], 80
z = np.load(R + f'runs/exp254_t1_cross_session/data_{m}.npz')
tr, t1 = z['train'].astype('f4'), z['t1'].astype('f4')
print(m, tr.shape, t1.shape, flush=True)
A, B, V = [], [], []
for s in range(4):
    x = tr[s]
    mu = x.mean((0, 1))
    r = (x - x.mean(1, keepdims=True)).reshape(-1, x.shape[-1])
    C = r.T @ r / (len(x) * (x.shape[1] - 1))
    C = .9 * C + .1 * np.diag(np.diag(C))
    e, v = np.linalg.eigh(C.astype('f8'))
    W = v / np.sqrt(np.maximum(e, 1e-6))
    a = (x.mean(1) - mu) @ W
    e2, v2 = np.linalg.eigh(a.T @ a / len(a))
    W = (W @ v2[:, ::-1][:, :K]).astype('f4')
    A.append((x - mu) @ W)
    B.append((t1[s] - t1[s].mean((0, 1))) @ W)
    V.append(e2[::-1][:K])
    print(m, s + 1, 'signal variance of the axes (noise of a 4-trial mean = 0.25):', np.round(e2[::-1][[0, 9, 19, 39, 59, 79]], 2), flush=True)
np.savez(R + f'runs/exp259_overnight/t1compact_{m}.npz', train=np.stack(A), t1=np.stack(B), ev=np.stack(V))
