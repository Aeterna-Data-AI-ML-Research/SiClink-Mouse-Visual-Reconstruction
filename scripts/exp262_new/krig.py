"""EXP262: can the errors of the response model be guessed from its errors at similar characters? Honest errors (every character predicted by models that never saw it), averages of 16 repeats, kernel regression on image features,
cross-validated over characters. If yes, every practice image could get a corrected prediction. Training recordings only.      usage: krig.py mouse"""
import sys, time
import numpy as np, torch
sys.path.insert(0, '/workspace/siclink/scripts/exp260_task4')
from dec import T
import regev
t0 = time.time(); m = sys.argv[1]; N, M, dv = 2748, 300, 'cuda'
f, e, o, p = np.load(T/f'f_{m}_7.npz'), np.load(T/f'e_{m}_7_Z.npz'), np.load(T/f'oofz_{m}.npz'), np.load(T/'pool.npz')
W, tr = e['W'], f['tr'].astype('f4')
P = e['pred'].astype('f4') @ W
c = P[:N].mean(0)
V = np.ascontiguousarray(np.linalg.eigh(np.cov((P[::3] - c).T))[1][:, ::-1][:, :M])
ids = o['ids']; g = lambda x: torch.as_tensor(np.asarray(x, 'f8'), device=dv)
A = g((tr[ids] @ W - c) @ V); O = g((o['pred'].astype('f4') @ W - c) @ V); K = tr.shape[1]
noise = ((A - A.mean(1, keepdim=True))**2).sum((0, 1)) / (len(ids) * (K - 1)) / K
Y = A.mean(1); am, bm = O.mean(0), Y.mean(0)
s = ((O - am) * (Y - bm)).sum(0) / ((O - am)**2).sum(0)
R = Y - bm - s * (O - am)
err = R.var(0) - noise
print(f'{m}: {len(ids)} characters; per direction: predicted {(s * s * O.var(0)).mean():.4f}, model error {err.mean():.4f}, noise of the average {noise.mean():.4f}')
F = regev.features(p['images'][ids], dv).double()
F0, sets = F - F.mean(0), {}
im = torch.nn.functional.avg_pool2d(g(p['images'][ids] / 255.)[:, None], 4).flatten(1); im = im - im.mean(0)
sets['contours and ink'] = F0
sets['contours, fine'] = F0[:, :1024]
sets['contours, coarse'] = F0[:, 2048:2304]
sets['ink 16 x 16'] = im
sets['predicted response'] = O - am
sets['measured noise-free part: prediction whitened'] = (O - am) / O.std(0)
fold = torch.as_tensor(np.random.default_rng(0).permutation(len(ids)) % 8, device=dv)
for name, x in sets.items():
    d2 = torch.cdist(x, x)**2; md = d2.median(); best = None
    for wid in (.1, .25, .5, 1., 3.):
        Q = torch.exp(-d2 / (2 * md * wid))
        for lam in (.3, 1., 3., 10., 30., 100.):
            z = torch.zeros_like(R)
            for k in range(8):
                i, b = fold != k, fold == k
                z[b] = Q[b][:, i] @ torch.linalg.solve(Q[i][:, i] + lam * torch.eye(int(i.sum()), device=dv, dtype=torch.float64), R[i])
            gain = (R**2).mean() - ((R - z)**2).mean()
            if best is None or gain > best[0]:
                best = (gain, wid, lam)
    print(f'{m} {name:48s} explains {float(best[0] / err.mean()):+.4f} of the model error (width {best[1]}, ridge {best[2]}) | {time.time() - t0:.0f}s', flush=True)
