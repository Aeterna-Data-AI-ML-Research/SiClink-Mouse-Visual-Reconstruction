"""EXP256: re-estimate who follows whom from all ten recordings with the bnet2 networks and the improved passes.

A link g -> h is judged only by networks that never trained on a pair with character g. Trials with an uncertain pass count by their certainty.
usage: links7.py net_tag passes_mouse1 passes_mouse2 old_chain out_chain [s5 suffix mouse 1, mouse 2] [scale] [bonus for the old links]"""
import sys
import time
import numpy as np
import torch
from nce import OUT, dev
from passchain import G, P
from bnet2 import FOLD, FOLDS, places
from ctxdec6 import vecs, lse
from gcal import balance

if __name__ == '__main__':
    tag, p1, p2, old, out = sys.argv[1:6]
    s5 = dict(zip(('mice1', 'mice2'), sys.argv[6].split(',') if len(sys.argv) > 6 else ('', '_n2')))
    scale = float(sys.argv[7]) if len(sys.argv) > 7 else .8
    t0 = time.time()
    J = np.load(OUT / f'joint_{old}.npz')
    names = [str(q) for q in J['names']]
    post = J['post'].copy()
    cache = OUT / f'linkev_{tag}_{p1}_{p2}.npy'
    for m, pn in (('mice1', p1), ('mice2', p2)):
        Z = np.load(OUT / f'passes_{pn}_{m}.npz')
        for j in range(1, 5):
            post[names.index(f'{m}_{j}')] = Z[f'post{j}']
    if cache.exists():
        L = torch.as_tensor(np.load(cache))
    else:
        L = torch.zeros(P, G, G)
        E1 = []
        for m, pn in (('mice1', p1), ('mice2', p2)):
            Z = np.load(OUT / f'passes_{pn}_{m}.npz')
            for j in range(1, 6):
                if j < 5:
                    q = Z[f'post{j}']
                    post[names.index(f'{m}_{j}')] = q
                    k, f = q.argmax(1), q.max(1)
                    at, w = (4 * np.arange(G)[:, None] + k).T, f.T
                else:
                    at = places(m, 5, '', s5=s5[m])
                    w, at = ((at >= 0) * .97).astype('f4'), np.maximum(at, 0)
                _, S = vecs(m, j, tag)
                Lr = torch.zeros(P, G, G)
                for f8 in range(FOLDS):
                    a, b = (x.to(dev) for x in S[f8])
                    u, v = balance(a, b)
                    g = np.where(FOLD == f8)[0]
                    for p in range(P):
                        x, y = torch.as_tensor(at[p, g], device=dev), torch.as_tensor(at[p], device=dev)
                        ww = torch.as_tensor(w[p, g], device=dev).float()[:, None] * torch.as_tensor(w[p], device=dev).float()
                        M = (a[x] @ b[y].T + u[x][:, None] + v[y]).clamp(-20, 12)
                        Lr[p, g] = torch.log(1 - ww + ww * M.exp() + 1e-4).cpu()
                L += Lr
                E1.append(Lr[torch.arange(P)[:, None], torch.arange(G), torch.as_tensor(J['j'])][torch.as_tensor(J['p'] > .9)].mean())
                print(f'{m}_{j}: mean evidence for the certain old links {float(E1[-1]):.2f} nats | {time.time()-t0:.0f}s', flush=True)
        np.save(cache, L.numpy())
    bonus = float(sys.argv[8]) if len(sys.argv) > 8 else 0.
    jn, pn_ = np.zeros((P, G), int), np.zeros((P, G))
    for p in range(P):
        S = L[p].to(dev) * scale
        S[torch.arange(G, device=dev), torch.as_tensor(J['j'][p], device=dev)] += bonus * torch.as_tensor(J['p'][p].astype('f4'), device=dev)
        S.fill_diagonal_(-30.)
        S = torch.cat([torch.cat([S, torch.full((G, 1), -4., device=dev)], 1), torch.full((1, G + 1), -4., device=dev)])  # last row and column: start and end of the pass
        S[-1, -1] = -30.
        u, v = torch.zeros(G + 1, device=dev), torch.zeros(G + 1, device=dev)
        for _ in range(200):
            u = -lse(S + v, 1)
            v = -lse(S + u[:, None], 0)
        R = (S + u[:, None] + v).exp()[:G]
        pr, k = R.max(1)
        jn[p], pn_[p] = k.cpu().numpy(), pr.cpu().numpy()
    end = jn == G
    pn_[end], jn[end] = 0, 0
    a, b = J['p'] > .5, pn_ > .5
    print('links with certainty above one half: before', a.sum(1), 'after', b.sum(1), 'of', G - 1, '| above .99:', (J['p'] > .99).sum(1), '->', (pn_ > .99).sum(1))
    print('present in both and equal', (a & b & (jn == J['j'])).sum(1), 'changed', (a & b & (jn != J['j'])).sum(1), 'new', (~a & b).sum(1), 'lost', (a & ~b).sum(1))
    if old != 't1':
        T = np.load(OUT / 'joint_t1.npz')
        t = T['p'] > .9
        for nm, pp, jj in (('before', J['p'], J['j']), ('after', pn_, jn)):
            print(nm, 'against the certain links of the full-data chain t1: equal %.4f, different %.4f, missing %.4f' % tuple(((pp > .5) & (jj == T['j']) & t).sum() / t.sum() if q == 0 else ((pp > .5) & (jj != T['j']) & t).sum() / t.sum() if q == 1 else ((pp <= .5) & t).sum() / t.sum() for q in range(3)))
    for p in range(P):  # one chain?
        nx = np.where(b[p], jn[p], -1)
        pv = np.full(G, -1)
        pv[nx[nx >= 0]] = np.where(nx >= 0)[0]
        st = np.where(pv < 0)[0]
        ln = []
        for g in st:
            n, c = 1, g
            while nx[c] >= 0 and n <= G:
                c, n = nx[c], n + 1
            ln.append(n)
        print(f'pass {p}: {len(st)} pieces, longest {sorted(ln)[::-1][:5]}, in closed loops {G - sum(ln)}')
    np.savez(OUT / f'joint_{out}.npz', p=pn_, j=jn, names=J['names'], post=post)
