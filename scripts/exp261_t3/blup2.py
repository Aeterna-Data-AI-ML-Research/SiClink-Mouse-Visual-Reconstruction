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


def path(T_):
    o = torch.zeros((len(LAM),) + T_.shape, dtype=torch.double, device=dev)
    for a, b, l, Q, x in EIG:
        c = T_[a].mean(0)
        y = Q.T @ (T_[a] - c)
        for i, q in enumerate(LAM):
            o[i, b] = c + (x / (l + q)) @ y
    return o


P = path(A)
print(m, 'one ridge', [(q, bits(ex(p))[:10]) for q, p in zip((.1, .3, 1, 3, 10, 30, 100, 300, 1000), P)], flush=True)
i = 3
print(m, 'image (ridge 3) and a share of the average', [(w, bits(ex((1 - w) * P[i] + w * A))[:10]) for w in (0, .02, .05, .1, .15)], flush=True)
for w in (.5, 1.):
    for k in range(3, 8):
        J = torch.stack([P[i] + w * path(Y[:, j] - P[i])[k] for j in range(4)], 1)
        print(m, f'own part, weight {w}, ridge {(.1, .3, 1, 3, 10, 30, 100, 300, 1000)[k]}', bits(J), flush=True)
n = 600
for n in (50, 100, 200, 400):
    q = torch.zeros(600, device=dev, dtype=torch.double)
    q[:n] = 1
    print(m, 'first directions only', n, bits(ex(P[i] * q))[:10], flush=True)
