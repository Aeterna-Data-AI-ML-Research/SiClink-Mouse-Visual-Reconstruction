"""EXP259: low-memory version of t1links.py, from the stored scores (t1score.py). One recording per call; tables are compared with "t1links2.py compare".

Look-alike characters raise the score of all 400 trial pairs of two groups, a real succession raises ONE of the 20 x 20. The average of each block is removed first.
usage: t1links2.py mouse session | t1links2.py compare"""
import sys
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(3)
D = '../../runs/exp259_overnight/'
off = ~np.eye(340, dtype=bool)


def tab(S, rep):
    """succession table [340, 340] from one raw score matrix ordered by character"""
    n = 340
    S -= S.mean(1, keepdim=True)
    S -= S.mean(0, keepdim=True)
    V = S.view(n, rep, n, rep)
    V -= V.mean((1, 3), keepdim=True)
    V[torch.arange(n), :, torch.arange(n)] = -50
    V = V.reshape(n * rep, n * rep)
    r, c = torch.logsumexp(V, 1), torch.logsumexp(V, 0)
    top = float((V.amax(1) - r).exp().mean())
    out = []
    for t in (.5, 1.):          # .5: geometric mean of both directions, 1.: product, only mutual favourites count
        K = torch.zeros(n, n)
        for g in range(n):
            x = V[g * rep:(g + 1) * rep]
            K[g] = ((2 * x - r[g * rep:(g + 1) * rep, None] - c) * t).exp().view(rep, n, rep).sum((0, 2))
        out.append(K.numpy())
    return np.stack(out), top


if sys.argv[1] != 'compare':
    m, j = sys.argv[1], int(sys.argv[2])
    k = (0 if m == 'mice1' else 4) + j - 1
    z = np.load(D + f't1S_{m}_{j}.npz')
    top = np.load('../../runs/exp257_t1_clean/t1_fused.npz')['top']
    o = (np.argsort(top[k])[:, None] * 20 + np.arange(20)).ravel()
    out, say = {}, []
    for n, rep in (('order', 4), ('rnd', 4), ('t1', 20)):
        S = z[n]
        if n == 't1':
            S = S[o][:, o]
        out[n], p = tab(torch.from_numpy(S.astype('f4')), rep)
        say.append(f'{n} {p:.3f}')
    np.savez(D + f't1K_{m}_{j}.npz', **out)
    print(m, j, 'share of the best next trial:', ', '.join(say), flush=True)
else:
    F = [(m, j) for m in ('mice1', 'mice2') for j in range(1, 5) if Path(D + f't1K_{m}_{j}.npz').exists()]
    Z = [np.load(D + f't1K_{m}_{j}.npz') for m, j in F]
    print(F)
    for n, w in (('order', 'training characters that follow each other'), ('rnd', 'random training characters'), ('t1', 'TASK 1')):
        for t in (0, 1):
            K = [np.minimum(z[n][t], 1.) for z in Z]
            K = [k - k.mean(1, keepdims=True) - k.mean(0, keepdims=True) for k in K]
            C = np.corrcoef([k[off] for k in K])
            sh = np.random.default_rng(0).permutation(340)
            s = np.corrcoef([k[sh][:, sh][off] if a % 2 else k[off] for a, k in enumerate(K)])
            iu = np.triu_indices(len(K), 1)
            print(f'{w}, {"mutual favourites" if t else "mild"}: correlation of the tables, mouse 1 with itself {np.round([C[a, b] for a, b in zip(*iu) if F[a][0] == F[b][0] == "mice1"], 3)}, '
                  f'mouse 2 {np.round([C[a, b] for a, b in zip(*iu) if F[a][0] == F[b][0] == "mice2"], 3)}, across {np.round([C[a, b] for a, b in zip(*iu) if F[a][0] != F[b][0]], 3)}; shuffled names {np.std([s[a, b] for a, b in zip(*iu) if (a + b) % 2]):.4f}')
