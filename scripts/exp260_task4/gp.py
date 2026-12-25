"""EXP260: a second, very different vision model: kernel regression from hand-made picture features (blurred pixels; edge energy in 4 directions, bright and dark apart) to the responses of the new session.
Does it add something to the networks (e_{mouse}_6_{enc}.npz)? Kernels and ridge are chosen on the training characters only; the 343 check characters give the share explained.
usage: gp.py [enc=_U] [part=0]      part 1-7: another eighth left out (confirmation, enc=_r1 ...)"""
import sys
import time
from pathlib import Path
import numpy as np
import torch
from ocfdiff import fields, filt
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp252_neuroclip_t3'))
import v10_encoder as E
T, t0, dev = Path('/tmp/siclink260'), time.time(), 'cuda'
arg = dict(a.split('=') for a in sys.argv[1:])
enc, part, N = arg.get('enc', '_U'), int(arg.get('part', 0)), 2748
te = np.array_split(np.random.default_rng(9).permutation(N), 8)[part] if part else np.random.default_rng(9).permutation(N)[:N // 8]
tr = np.setdiff1d(np.arange(N), te)
x = torch.as_tensor(np.load(T / 'pool.npz')['images'][:N].astype('f4') / 255, device=dev)
FE = {}
for s in (1.5, 3., 5.):
    FE[f'pix{s}'] = filt(x, s)[:, ::2, ::2].flatten(1)
for s in (1., 2., 3.):
    f = fields(x, s) * s**2
    for p in (3., 6.):
        g = torch.cat([filt(f.clamp_min(0), p), filt((-f).clamp_min(0), p)], 1)
        FE[f'edge{s}/{p}'] = g[:, :, ::4, ::4].flatten(1)
        FE[f'energy{s}/{p}'] = filt(f.square(), p)[:, :, ::4, ::4].clamp_min(0).sqrt().flatten(1)
KER = {}
for k in list(FE):
    f = FE.pop(k).double()
    f = f - f[tr].mean(0)
    f = f / (f[tr]**2).sum(1).mean().sqrt()
    G = f @ f.T
    KER[k + ' lin'] = (G / G[tr, tr].mean()).float().cpu()
    d2 = (G.diagonal()[:, None] + G.diagonal()[None] - 2 * G).clamp_min(0)
    m2 = d2[tr][:, tr].mean()
    for w in (.5, 1.5):
        KER[k + f' rbf{w}'] = torch.exp(-d2 / (2 * w * m2)).float().cpu()
del f, G, d2, x
torch.cuda.empty_cache()
print(len(KER), 'kernels', f'{time.time() - t0:.0f}s', flush=True)
LAM = torch.as_tensor(np.geomspace(.003, 300, 16), device=dev)
fold = np.random.default_rng(5).permutation(len(tr)) % 6
trt = torch.as_tensor(tr, device=dev)


def fit(G, A, noise_free=None):
    """cross-validated predictions of the training characters and predictions of the check characters, ridge per direction"""
    G = G.to(dev).double()
    G = G / G[tr, tr].mean()
    o = torch.zeros(len(LAM), len(tr), A.shape[1], device=dev, dtype=torch.float64)
    for f in range(6):
        a, b = trt[torch.as_tensor(fold != f, device=dev)], trt[torch.as_tensor(fold == f, device=dev)]
        l, Q = torch.linalg.eigh(G[a][:, a])
        c = A[a].mean(0)
        u, v = G[b][:, a] @ Q, Q.T @ (A[a] - c)
        for i, z in enumerate(LAM):
            o[i, torch.as_tensor(fold == f, device=dev)] = c + (u / (l + z)) @ v
    pick = ((o - A[tr])**2).sum(1).argmin(0)
    cv = o.gather(0, pick[None, None].expand(1, len(tr), A.shape[1]))[0]
    l, Q = torch.linalg.eigh(G[trt][:, trt])
    c = A[tr].mean(0)
    u, v = G[te][:, tr] @ Q, Q.T @ (A[tr] - c)
    return cv, c + torch.stack([(u / (l + LAM[pick[k]])) @ v[:, k] for k in range(A.shape[1])], 1)


for m in ('mice1', 'mice2'):
    Y = np.load(T / f'f_{m}_6.npz')['tr'].astype('f4')
    K = Y.shape[1]
    e = np.load(T / f'e_{m}_6{enc}.npz')
    W = E.compute_whitener((Y - Y.mean(1, keepdims=True)).reshape(-1, Y.shape[2]) * np.sqrt(K / (K - 1)), alpha=.45)
    Z = torch.as_tensor(Y @ W, device=dev).double()
    net = torch.as_tensor(e['pred'][:N].astype('f4') @ W, device=dev).double()
    C = Z[tr] - Z[tr].mean((0, 1))
    S = (C.sum(1).T @ C.sum(1) - torch.einsum('nki,nkj->ij', C, C)) / (len(tr) * K * (K - 1))
    V = torch.linalg.eigh((S + S.T) / 2)[1].flip(1)[:, :200]
    A, net = Z.mean(1) @ V, net @ V
    full = Z.mean(1)
    n_te = (((Z[te] @ V) - A[te][:, None])**2).sum() / (K - 1) / K
    n_tr = (((Z[tr] @ V) - A[tr][:, None])**2).sum() / (K - 1) / K
    sh = lambda p, i, n: float(1 - (((A[i] - p)**2).sum() - n) / (((A[i] - A[tr].mean(0))**2).sum() - n))
    cv = {k: sh(fit(G, A)[0], tr, n_tr) for k, G in KER.items()}
    top = sorted(cv, key=lambda k: -cv[k])
    print(f'{m} (first 200 directions): best single kernels on training characters', [(k, round(cv[k], 3)) for k in top[:6]], flush=True)
    use, best = [top[0]], cv[top[0]]                                  # forward selection of an equal-weight sum
    for _ in range(4):
        c = [(sh(fit(sum(KER[q] / KER[q][tr, tr].mean() for q in use + [k]), A)[0], tr, n_tr), k) for k in top[:14]]
        b = max(c)
        if b[0] < best + .001:
            break
        best, use = b[0], use + [b[1]]
    p = fit(sum(KER[q] / KER[q][tr, tr].mean() for q in use), A)[1]
    a = sh(net[te], te, n_te)
    print(f'{m} sum of {use}: training characters {best:.3f}; CHECK characters: kernel model {sh(p, te, n_te):.3f}, networks {a:.3f}, mixed ' + ', '.join(f'{b}: {sh((1 - b) * net[te] + b * p, te, n_te):.3f}' for b in (.1, .2, .3, .4, .5)) + f' | {time.time() - t0:.0f}s', flush=True)
