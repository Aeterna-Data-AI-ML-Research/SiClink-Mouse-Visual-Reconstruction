"""EXP261: how good can the usual response of a character in one recording be known? Templates from repeats 0-2 of recordings 1-4 and from the picture, judged by naming repeat 3 among all 2,748 characters (Gaussian decoder, whitened, no context).
 avg: average of the 12 known trials, shrunk; +img: average and picture prediction, one weight each (about what the networks get); blup: picture prediction as prior, every direction with its own shrinkage;
 own: the same with a part for every recording.      usage: blup.py mouse"""
import sys
from pathlib import Path
import numpy as np
import torch
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp252_neuroclip_t3'))
import v10_encoder as E
m, N, dev = sys.argv[1], 2748, 'cuda' if torch.cuda.is_available() else 'cpu'
Z = [np.load(f'/tmp/siclink260/f_{m}_{j}.npz')['tr'].astype('f4') for j in (1, 2, 3, 4)]
W = E.compute_whitener(np.concatenate([(f[:, :3] - f[:, :3].mean(1, keepdims=True)).reshape(-1, f.shape[2])[::3] * 1.5**.5 for f in Z]), alpha=.45)
Z = torch.stack([torch.as_tensor((f @ W).astype('f4'), device=dev).double() for f in Z], 1)                      # [character, recording, repeat, D]
Z = Z - Z[:, :, :3].mean((0, 2), keepdim=True)
z = np.load(R / f'runs/exp256_order_v2/t2_ad_{m}.npz')
st = lambda A: (A - A.mean(0)) / A.std() / A.shape[1]**.5
e = z['V'].shape[1] // int(z['nz'])
cp = np.load(R / 'runs/exp259_overnight/crosspred.npz')
F = torch.as_tensor(np.c_[st(z['V'][:, e:3 * e].astype('f8')), st(z['k'].astype('f8')), st(cp[f'{m}_0'].astype('f8')), st(cp[f'{m}_1'].astype('f8'))], device=dev)
G = F @ F.T
g0 = float(G.diagonal().mean())
fold = torch.as_tensor(np.random.default_rng(3).permutation(N) % 8, device=dev)
Y = Z[:, :, :3].mean(2)                                                      # average per recording
A = Y.mean(1)                                                                # over all
S = A.T @ A / N - ((Z[:, :, :3] - Y[:, :, None])**2).sum((0, 1, 2)).diag() / (N * 4 * 2) / 12
l, V = torch.linalg.eigh((S + S.T) / 2)
V = V.flip(1)[:, :600]                                                       # directions by size of the signal
Z = Z @ V
Y, A = Y @ V, A @ V
nv = ((Z[:, :, :3] - Y[:, :, None])**2).sum((0, 1, 2)) / (N * 4 * 2)         # noise of one trial per direction
LAM = [g0 * q for q in (.1, .3, 1., 3., 10., 30., 100., 300., 1000.)]
EIG = []
for k in range(8):
    a, b = torch.where(fold != k)[0], torch.where(fold == k)[0]
    l, Q = torch.linalg.eigh(G[a][:, a])
    EIG.append((a, b, l, Q, G[b][:, a] @ Q))


def ridge(T_, one=False):
    """left-out predictions; every direction with its own ridge (or one for all)"""
    o = torch.zeros((len(LAM),) + T_.shape, dtype=torch.double, device=dev)
    for a, b, l, Q, x in EIG:
        c = T_[a].mean(0)
        y = Q.T @ (T_[a] - c)
        for i, q in enumerate(LAM):
            o[i, b] = c + (x / (l + q)) @ y
    err = ((o - T_)**2).sum(1)
    if one:
        i = err.sum(1).argmin()
        return o[i]
    i = err.argmin(0)
    p = o.gather(0, i[None, None].expand(1, N, -1))[0]
    return p * (2 * p * T_ - p * p).mean(0).gt(0)


def bits(T_, v=0.):
    """repeat 3 of every recording against the templates [character, recording, D] with remaining uncertainty v [recording, D]"""
    r, h = [], []
    for j in range(4):
        y, t, s = Z[:, j, 3], T_[:, j], nv + (v[j] if torch.is_tensor(v) else v)
        L = (y / s) @ t.T - .5 * (t * t / s).sum(1)
        best = max((float(torch.log_softmax(L * q, 1).diagonal().mean()), q) for q in (.3, .4, .5, .6, .7, .8, .9, 1., 1.15))
        r.append((np.log(N) + best[0]) / np.log(2))
        h.append(float((L.argmax(1) == torch.arange(N, device=dev)).double().mean()))
    return f'{np.mean(r):.3f} bits, first {np.mean(h):.3f} ' + str([round(q, 2) for q in r])


ex = lambda n: n[:, None].expand(-1, 4, -1)
print(m, 'avg         ', bits(ex(A * 12 / 15)), flush=True)
I1, I = ridge(A, one=True), ridge(A)
print(m, 'image, one ridge', bits(ex(I1)), '| ridge per direction', bits(ex(I)), flush=True)
print(m, 'avg and image', max((bits(ex(a * A + b * I1)) for a in (.2, .3, .4, .5) for b in (.4, .5, .6, .8))), flush=True)


def var(X):
    """shared and own variance of residuals X [character, recording, repeat, D] per direction, from products of different trials"""
    y = X.mean(2)
    tot = y.sum(1)
    sh = ((tot**2).mean(0) - (y**2).mean(0).sum(0)) / 12                     # different recordings
    wi = (((X.sum(2))**2).mean(0) - (X**2).sum(2).mean(0)) / 6               # same recording, different repeats
    return sh.clamp_min(1e-4), (wi - sh)


def smooth(q):                                                              # variances of neighbouring directions averaged
    w = 15
    k = torch.ones(1, 1, w, device=dev, dtype=torch.double) / w
    q = q[None] if q.dim() == 1 else q
    return torch.nn.functional.conv1d(torch.nn.functional.pad(q[:, None], (w // 2, w // 2), mode='replicate'), k)[:, 0]


def blup(prior, own):
    """prior [character, recording, D]"""
    X = Z[:, :, :3] - prior[:, :, None]
    sh, r = var(X)
    sh, r = smooth(sh)[0], smooth(r).clamp_min(1e-4)
    if not own:
        r = r * 0 + 1e-6
    y, o, vv = X.mean(2), [], []
    for j in range(4):
        p, q = 1 / sh, 0.
        for k in range(4):
            if k != j:
                w = 1 / (r[k] + nv / 3)
                p, q = p + w, q + w * y[:, k]
        mo, v = q / p, 1 / p + r[j]
        w = v / (v + nv / 3)
        o.append(prior[:, j] + mo + w * (y[:, j] - mo))
        vv.append(v * (1 - w))
    return torch.stack(o, 1), torch.stack(vv), (float(sh.sum()), float(r.sum(1).mean()))


t, v, q = blup(ex(I * 0), False)
print(m, 'blup, no image', bits(t, v), flush=True)
t, v, q = blup(ex(I), False)
print(m, 'blup         ', bits(t, v), 'variances shared, own', q, flush=True)
t, v, q = blup(ex(I), True)
print(m, 'blup own     ', bits(t, v), 'variances shared, own', q, flush=True)
J = torch.stack([I + ridge(Y[:, j] - I) for j in range(4)], 1)
print(m, 'image with own part', bits(J), flush=True)
t, v, q = blup(J, True)
print(m, 'blup own, image own', bits(t, v), 'variances shared, own', q, flush=True)
