"""EXP260: as honest.py, error model from the 2,405 characters that are not scored. Best practice image and average of the practice images under the posterior, official OCF on the 343 check characters.
usage: honest2.py mouse enc images kinds M,M,... shr,shr,..."""
import sys, time
import numpy as np
import torch
import ocfdiff
T, dev, t0 = '/tmp/siclink260/', 'cuda', time.time()
m, enc, images, kinds, Ms, sh = sys.argv[1:7]
g = lambda x: torch.as_tensor(np.asarray(x), device=dev).float()
p, e, o = np.load(T + f'{images}.npz'), np.load(T + f'e_{m}_6{enc}.npz'), np.load(T + f'oof_{m}.npz')
img, use = p['images'], np.array([float(x) for x in kinds.split(',')])[p['kind']]
tr, held, W = np.load(T + f'f_{m}_6.npz')['tr'].astype('f4'), e['held'], g(e['W'])
use[held] = 0
w = np.flatnonzero(use > 0)
pred = e['pred']
P = torch.cat([g(pred[w[i:i + 20000]]) @ W for i in range(0, len(w), 20000)])
c = P[:2405].mean(0)
V = torch.linalg.eigh(torch.cov((P[::3] - c).T).double())[1].flip(1).float()
K, k = tr.shape[1], np.setdiff1d(o['ids'], held)
q = lambda x: (g(x) @ W - c) @ V
P, Yh, a, b = (P - c) @ V, q(tr[held].mean(1)), q(o['pred'][np.searchsorted(o['ids'], k)]), q(tr[k].mean(1))
noise = ((g(tr[k] - tr[k].mean(1, keepdims=True)) @ W @ V)**2).sum((0, 1)) / (len(k) * (K - 1))
am, bm = a.mean(0), b.mean(0)
cov, var = ((a - am) * (b - bm)).mean(0), ((a - am)**2).mean(0)
s = ((cov + 30 / len(a) * var.mean() * cov.sum() / var.sum()) / (var + 30 / len(a) * var.mean())).clamp(0, 1.5)
r = b - bm - s * (a - am)
C0 = r.T @ r / len(a)
bi, res, names = g((img[w] >= 128).reshape(len(w), -1)).half(), [], []
for M in sorted({min(int(x), P.shape[1]) for x in Ms.split(',')}):
    for shr in map(float, sh.split(',')):
        C = C0[:M, :M]
        S = ((1 - shr) * C + shr * torch.diag(C.diag())).double()              # model error plus noise of K repeats, as measured
        L = torch.linalg.cholesky(torch.linalg.inv(S)).float()
        X = (s * (P - am) + bm)[:, :M] @ L
        ll = Yh[:, :M] @ L @ X.T - .5 * (X**2).sum(1)
        res.append(bi[ll.argmax(1)].float().reshape(-1, 64, 64).cpu().numpy())
        v, i = torch.softmax(ll / 1.5, 1).topk(300, 1)
        res.append(torch.bmm((v / v.sum(1, keepdim=True))[:, None], bi[i].float())[:, 0].reshape(-1, 64, 64).cpu().numpy())
        names.append((M, shr))
y = (img[held] >= 128).astype('f4')
z = ocfdiff.fast(np.concatenate(res).clip(0, 1), np.tile(y, (len(res), 1, 1))).reshape(len(res), 343)
for i, n in enumerate(names):
    print(f'{m} {images} n={len(w)} directions {n[0]}, diagonal {n[1]}: best practice image {z[2 * i].mean():.2f} +- {z[2 * i].std() / 343**.5:.2f}, average under the posterior {z[2 * i + 1].mean():.2f} | {time.time() - t0:.0f}s', flush=True)
