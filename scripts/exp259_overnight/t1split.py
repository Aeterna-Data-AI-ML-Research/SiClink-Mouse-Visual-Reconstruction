"""EXP259: shared order or look-alike characters? The decisive comparison.

The 20 trials of every group are split into halves. Table K[x, y](g, h) = evidence that a trial of half y of h follows a trial of half x of g.
Look-alike characters: K[0, 0] and K[1, 1] of the SAME recording agree at least as well as those of two recordings.
Shared order: g is followed by h exactly once per recording, by one trial pair, so K[0, 0] and K[1, 1] of the same recording cannot share it, but two recordings can.
=> between recordings minus within recordings > 0 only if the order is shared. Controls: training characters in known order (must be > 0) and random ones (must be <= 0).
usage: t1split.py tables mouse session | t1split.py compare"""
import sys
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(3)
D = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/'
E = D + 'exp259_overnight/'
off = ~np.eye(340, dtype=bool)
REP = 6


def halves(S, rep, rng):
    n = 340
    S -= S.mean(1, keepdim=True)
    S -= S.mean(0, keepdim=True)
    V = S.view(n, rep, n, rep)
    V[torch.arange(n), :, torch.arange(n)] = -50
    r, c = torch.logsumexp(S, 1), torch.logsumexp(S, 0)
    out = np.zeros((REP, 2, 2, 2, n, n), 'f4')
    H = np.stack([np.stack([rng.permutation(rep) for _ in range(n)]) < rep // 2 for _ in range(REP)])      # [split, character, trial]
    H = torch.from_numpy(H.astype('f4'))
    for ti, t in enumerate((.5, 1.)):
        for g in range(n):
            x = ((2 * S[g * rep:(g + 1) * rep] - r[g * rep:(g + 1) * rep, None] - c) * t).exp().view(rep, n, rep)
            for k in range(REP):
                hg = torch.stack([1 - H[k, g], H[k, g]])                       # [half, trial]
                hh = torch.stack([1 - H[k], H[k]])                             # [half, character, trial]
                out[k, ti, :, :, g] = torch.einsum('xa,anb,ynb->xyn', hg, x, hh).numpy()
    return out


if sys.argv[1] == 'tables':
    m, j = sys.argv[2], int(sys.argv[3])
    k = (0 if m == 'mice1' else 4) + j - 1
    z = np.load(E + f't1S_{m}_{j}.npz')
    top = np.load(D + 'exp257_t1_clean/t1_fused.npz')['top']
    o = (np.argsort(top[k])[:, None] * 20 + np.arange(20)).ravel()
    out = {}
    for n, rep in (('order', 4), ('rnd', 4), ('t1', 20)):
        S = z[n]
        if n == 't1':
            S = S[o][:, o]
        out[n] = halves(torch.from_numpy(S.astype('f4')), rep, np.random.default_rng(k))
    np.savez(E + f't1H_{m}_{j}.npz', **out)
    print(m, j, 'ok', flush=True)
else:
    F = [(m, j) for m in ('mice1', 'mice2') for j in range(1, 5) if Path(E + f't1H_{m}_{j}.npz').exists()]
    Z = [dict(np.load(E + f't1H_{m}_{j}.npz')) for m, j in F]
    for n, w in (('order', 'known order    '), ('rnd', 'random         '), ('t1', 'TASK 1         ')):
        for t in (0, 1):
            U = []
            for z in Z:
                K = np.minimum(z[n][:, t], 1.)
                K = K - K.mean(-1, keepdims=True) - K.mean(-2, keepdims=True)
                K = K[..., off]
                K = (K - K.mean(-1, keepdims=True)) / K.std(-1, keepdims=True)
                U.append(K)                                                     # [split, 2, 2, pairs]
            L = U[0].shape[-1]

            def agree(a, b):
                """disjoint halves on both sides: (0,0)-(1,1) and (0,1)-(1,0)"""
                v = [(a[k, x, y] * b[k, 1 - x, 1 - y]).sum() / L for k in range(REP) for x in (0, 1) for y in (0, 1)]
                return float(np.mean(v))
            C = np.array([[agree(a, b) for b in U] for a in U])
            m = np.array([f[0] for f in F])
            s = []
            for name, p, q in (('mouse 1', m == 'mice1', m == 'mice1'), ('mouse 2', m == 'mice2', m == 'mice2'), ('across', m == 'mice1', m == 'mice2')):
                B = C[np.ix_(p, q)]
                if name == 'across':
                    s.append(f'mouse 1 with mouse 2 {B.mean():.4f}')
                    continue
                e = ~np.eye(len(B), dtype=bool)
                d = [B[a, b] - (B[a, a] + B[b, b]) / 2 for a in range(len(B)) for b in range(a)]
                s.append(f'{name}: within {np.diag(B).mean():.4f}, between {B[e].mean():.4f}, between minus within {np.mean(d):+.4f} (pairs from {min(d):+.4f} to {max(d):+.4f})')
            print(w, 'mutual' if t else 'mild  ', '|', ' | '.join(s), flush=True)
