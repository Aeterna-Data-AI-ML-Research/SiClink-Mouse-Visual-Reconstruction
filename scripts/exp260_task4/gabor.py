"""EXP260 (outside suggestion B): pairs of Gabor filters, 5 sizes, 8 directions: simple cells, complex cells (energy) and divisive normalisation; kernel regression to the responses of the new session.
Does it add something to the networks (e_{mouse}_6_{enc}.npz)? Kernels and ridge are chosen on the training characters only; the 343 check characters give the share explained.
usage: gabor.py [enc=_U] [part=0]      part 1-7: another eighth left out (confirmation, enc=_r1 ...)"""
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


def gabors(x, wl, n=8):
    """[b, 64, 64] -> even and odd answers [b, n, 64, 64] of n directions"""
    r = int(np.ceil(wl))
    g = torch.arange(-r, r + 1, device=dev).float()
    yy, xx = torch.meshgrid(g, g, indexing='ij')
    ke, ko = [], []
    for a in range(n):
        t = np.pi * a / n
        u = xx * np.cos(t) + yy * np.sin(t)
        v = -xx * np.sin(t) + yy * np.cos(t)
        w = torch.exp(-(u**2 + .5 * v**2) / (2 * (.42 * wl)**2))
        e = w * torch.cos(2 * np.pi * u / wl)
        e = e - w * e.sum() / w.sum()
        o = w * torch.sin(2 * np.pi * u / wl)
        ke.append(e / e.norm())
        ko.append(o / o.norm())
    f = lambda k: torch.cat([torch.nn.functional.conv2d(x[i:i + 256, None], torch.stack(k)[:, None], padding=r) for i in range(0, len(x), 256)])
    return f(ke), f(ko)


down = lambda f, p: filt(f, p)[:, :, 2::4, 2::4].flatten(1)
x_all = x
for wl in (5., 8., 12., 18., 26.):
    e_, z_ = [], None
    A, B_, C_ = [], [], []
    with torch.no_grad():
        m_ = np.mean([float((lambda t: (t[0].square() + t[1].square()).mean())(gabors(x_all[i:i + 256], wl))) for i in range(0, 1024, 256)])
        for i in range(0, len(x_all), 256):
            e, o = gabors(x_all[i:i + 256], wl)
            q = (e.square() + o.square()).clamp_min(1e-8)
            z = filt(q.mean(1, keepdim=True), max(wl / 2, 3.)).clamp_min(0)
            A.append(down(q / (z + .5 * m_), 3.))
            B_.append(down(q.sqrt(), 3.))
            C_.append(down(torch.cat([e.clamp_min(0), (-e).clamp_min(0), o.clamp_min(0), (-o).clamp_min(0)], 1), 3.))
    FE[f'normalised{wl:g}'], FE[f'complex{wl:g}'], FE[f'simple{wl:g}'] = torch.cat(A), torch.cat(B_), torch.cat(C_)
    del e, o, q, z, A, B_, C_
one = lambda f: (f - f[tr].mean(0)) / (f[tr] - f[tr].mean(0)).pow(2).sum(1).mean().sqrt()
for k in ('normalised', 'complex', 'simple'):
    FE[f'{k} all sizes'] = torch.cat([one(FE[f'{k}{wl}']) for wl in (5, 8, 12, 18, 26)], 1)
FE['all'] = torch.cat([one(FE[f'{k} all sizes']) for k in ('normalised', 'complex', 'simple')], 1)
for k in list(FE):
    if 'all' not in k:
        FE.pop(k)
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
