"""EXP262: evidence from the other direction. A regression from the MEASURED response to image features (contour energy in 4 directions at three scales, blurred ink; principal components), learned on real responses of training characters only.
Every practice image x gets log N(F(x); prediction, error) - log N(F(x); mean, spread of the training characters), i.e. how much the response speaks for it. Added to the evidence of the response model with a small weight (belief8.py, mbr.py reg=).
No scored character is in the regression (d['held'] is left out); the ridge and the error matrix come from cross-validation inside the training characters."""
import numpy as np
import torch
from torch.nn import functional as F
from ocfdiff import fields, filt


@torch.no_grad()
def features(img, dev, bs=2048):
    out = []
    for i in range(0, len(img), bs):
        x = torch.as_tensor(img[i:i + bs].astype('f4') / 255, device=dev)
        v = []
        for s, k in ((1, 4), (2, 4), (4, 8)):
            f = fields(F.pad(x, (8,) * 4), s).square()[..., 8:72, 8:72].reshape(-1, 1, 64, 64)
            f = F.avg_pool2d(filt(f, 2), k).clamp_min(0).sqrt().reshape(len(x), -1)
            v.append(f / f.norm(dim=1).mean())
        b = F.avg_pool2d(filt(x[:, None], 2), 4).flatten(1)
        v.append(b / b.norm(dim=1).mean())
        out.append(torch.cat(v, 1))
    return torch.cat(out)


@torch.no_grad()
def evidence(Y, tr, Q, f, w, name='curved', C=150, seed=3, a=.2, fair=True, raw=False, V=None, say=True, dirs=None):
    """Y [2748, M] measured averages, tr training characters, Q [n, M] responses to explain, f features of all images, w the practice images -> a x evidence [n, len(w)]
    fair: every image loses log mean exp(a x evidence) over the responses to all training characters (each predicted without itself). Without this the evidence prefers images that look like training characters
    whatever the response is (regcheck.py: 7.9 of 12.8 nats came from that), which would be wrong for shapes that are no characters."""
    dv = f.device if f.device.type == 'cuda' else torch.device('cpu')            # double precision
    g = lambda x: torch.as_tensor(np.asarray(x, 'f8'), device=dv)
    M, ti = Y.shape[1], torch.as_tensor(tr, device=dv)
    fc = f.to(dv)
    mu = fc[ti].mean(0)
    if V is None:                                                       # V: directions chosen before, for a practice set that is worked through in pieces (post.py)
        dirs = w if dirs is None else dirs                              # dirs: the practice images that choose the directions (the old set, also when the wide one is scored)
        some = torch.as_tensor(np.r_[tr, dirs[dirs >= 2748][::7]], device=dv)
        ev, V = torch.linalg.eigh(torch.cov((fc[some] - mu).T.double()))
        V = V.flip(1)[:, :min(C, int((ev > 1e-5 * ev[-1]).sum()))]      # no empty directions
    G = torch.cat([(fc[i:i + 8192] - mu).double() @ V for i in range(0, len(fc), 8192)])
    G = G / G[ti].std(0)
    Y, Q = g(Y), g(Q)
    m, s = Y[ti].mean(0), Y[ti].std(0).mean()
    X, Z = (Y[ti] - m) / s, (Q - m) / s

    def d2(a, b):
        return ((a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T).clamp_min(0) / M
    if name == 'linear':
        K, Kq, lams = X @ X.T / M, Z @ X.T / M, (.03, .1, .3, 1., 3., 10., 30.)
    else:
        r2 = d2(X, X)
        md = r2.median()
        K, Kq, lams = torch.exp(-r2 / (2 * md)), torch.exp(-d2(Z, X) / (2 * md)), (.01, .03, .1, .3, 1.)
    n, c, T = len(tr), G[ti].mean(0), G[ti]
    fold, top = torch.as_tensor(np.random.default_rng(seed).permutation(n) % 6, device=dv), None

    def eye(k):
        return torch.eye(k, device=dv, dtype=torch.float64)
    for lam in lams:
        o = torch.zeros_like(T)
        for q in range(6):
            i, b = fold != q, fold == q
            o[b] = c + K[b][:, i] @ torch.linalg.solve(K[i][:, i] + lam * eye(int(i.sum())), T[i] - c)
        e = float(1 - ((o - T)**2).mean() / T.var(0).mean())
        if top is None or e > top[0]:
            top = (e, lam, o)
    te = c + Kq @ torch.linalg.solve(K + top[1] * eye(n), T - c)

    def half(r):
        return torch.linalg.cholesky(torch.linalg.inv(.7 * (r.T @ r / len(r)) + .3 * torch.diag((r**2).mean(0))))
    A, B = half(top[2] - T), half(T - c)
    wt = torch.as_tensor(w, device=dv)
    x, y = G[wt] @ A, te @ A
    if say:
        print(f'regression from responses to images ({name}): explains {top[0]:.3f} of the features of left-out characters, ridge {top[1]}', flush=True)
    own = .5 * (((G[wt] - c) @ B)**2).sum(1) - .5 * (x**2).sum(1)

    def ratio(y):
        return a * (y @ x.T - .5 * (y**2).sum(1)[:, None] + own)
    if raw:                                                          # evidence (weight 1) of the asked responses, then of the training responses, for fair_() with any weight
        return ratio(y).float(), ratio(top[2] @ A).float()
    l = ratio(y)
    if fair:
        l = l - (torch.logsumexp(torch.cat([torch.logsumexp(ratio(v), 0, keepdim=True) for v in (top[2] @ A).split(300)]), 0) - np.log(n))
    return l.float()


@torch.no_grad()
def fair_(l, a):
    """raw evidence (evidence(raw=True)) with weight a, corrected so that no image is preferred on average over the training responses"""
    q, t = l
    m = torch.logsumexp(torch.stack([torch.logsumexp(a * v.double(), 0) for v in t.split(300)]), 0) - np.log(len(t))
    return a * q.double() - m
