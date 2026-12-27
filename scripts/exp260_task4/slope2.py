"""EXP260: the same question in the coordinates of the drawing code (dec.data: directions from the PREDICTIONS on practice images). Evidence for the true check character among the practice images, with the slopes as used, with one common slope, and without"""
import sys
import numpy as np
import torch
from torch.nn import functional as F
from dec import T, data
dev, M = 'cuda', 300
g = lambda x: torch.as_tensor(np.asarray(x, 'f4'), device=dev)
p = np.load(T / 'poolo.npz')
k = p['kind']
for m in ('mice1', 'mice2'):
    d = data(m, 6, '_U', M, .5, None, 'oofu')
    e, o, f = np.load(T / f'e_{m}_6_U.npz'), np.load(T / f'oofu_{m}.npz'), np.load(T / f'f_{m}_6.npz')['tr'].astype('f4')
    W, h = e['W'], d['held']
    P = e['pred'].astype('f4') @ W
    c = P[:2748].mean(0)
    V = np.linalg.eigh(np.cov((P[::3] - c).T))[1][:, ::-1][:, :M]
    P = (P - c) @ V
    i = np.setdiff1d(o['ids'], h)
    a, one = (o['pred'][np.searchsorted(o['ids'], i)].astype('f4') @ W - c) @ V, (f @ W - c) @ V
    Y, K = one.mean(1), 5
    b = Y[i]
    noise = ((one[i] - Y[i][:, None])**2).sum((0, 1)) / len(i) / (K - 1)
    nh = ((one[h] - Y[h][:, None])**2).sum((0, 1)) / len(h) / (K - 1)
    sh = lambda q, j, n: 1 - (((Y[j] - q)**2).sum() - len(j) * n.sum() / K) / (((Y[j] - b.mean(0))**2).sum() - len(j) * n.sum() / K)
    am, bm = a.mean(0), b.mean(0)
    cov, var = ((a - am) * (b - bm)).mean(0), ((a - am)**2).mean(0)
    s = np.clip((cov + 30 / len(i) * var.mean() * cov.sum() / var.sum()) / (var + 30 / len(i) * var.mean()), 0, 1.5)
    c0 = cov.sum() / var.sum()
    x, y = P[h] - P[h].mean(0), Y[h] - Y[h].mean(0)
    print(f'{m}: repeatable response, training / check characters {((b - bm)**2).sum(1).mean() - noise.sum() / K:.2f} / {(y**2).sum(1).mean() * len(h) / (len(h) - 1) - nh.sum() / K:.2f}; slope honest training {c0:.3f}, averaged models on check {(x * y).sum() / (x**2).sum():.3f}; '
          f'share: training as it is {sh(a, i, noise):.3f}, with slopes {sh(bm + s * (a - am), i, noise):.3f}; check as it is {sh(P[h], h, nh):.3f}, with slopes {sh(bm + s * (P[h] - am), h, nh):.3f}, common slope {sh(bm + c0 * (P[h] - am), h, nh):.3f}, slope 1 and the new average {sh(bm + P[h] - am, h, nh):.3f}', flush=True)
    use = np.array([1, 1, 1, .5, 0, 0, 0, 0, 0, 0])[k]
    use[h] = 0
    w = np.flatnonzero(use > 0)
    lp = g(np.log(use[w]))
    bi = torch.as_tensor(p['images'] >= 128, device=dev).view(len(k), -1)
    t_ = bi[h].float()
    for name, sl, ce in (('slopes (used now)', s, 1), ('common slope', c0, 1), ('slope 1', 1., 1), ('as it is', 1., 0), ('slopes pulled half way to 1', .5 + .5 * s, 1)):
        A, B = (am, bm) if ce else (0., 0.)
        r = b - (B + sl * (a - A)) if ce else b - a
        r = r - r.mean(0) if ce else r
        C = r.T @ r / len(i)
        C = .5 * C + .5 * np.diag(np.diag(C))
        S = C - np.diag(noise / K) + np.diag(noise / K)
        L = np.linalg.cholesky(np.linalg.inv(S.astype('f8')))
        X, Yh, Xh = g((B + sl * (P[w] - A)) @ L), g(Y[h] @ L), g((B + sl * (P[h] - A)) @ L)
        l0 = Yh @ X.T - .5 * (X**2).sum(1) + lp
        tr = (Yh * Xh).sum(1) - .5 * (Xh**2).sum(1)
        q2 = float(((Yh - Xh)**2).sum(1).mean() / M)
        out = []
        for te in (1., 1.5, 2., 2.5, 3.5):
            l = torch.cat([tr[:, None], l0], 1) / te
            q = torch.softmax(l0 / te, 1)
            j = torch.multinomial(q, 64, replacement=True)
            ov = 0
            for z in range(64):
                aa = bi[torch.as_tensor(w, device=dev)[j[:, z]]].float()
                ov = ov + ((aa * t_).sum(1) / (aa + t_ - aa * t_).sum(1)).mean() / 64
            out.append(f'{te:g}: {float(F.cross_entropy(l, torch.zeros(len(l), dtype=torch.long, device=dev))):.3f} / {float(ov):.4f}')
        print(f'   {m} {name}: error of the true image {q2:.3f} of the assumed; cross entropy / overlap of the samples at temperature ' + ', '.join(out), flush=True)
