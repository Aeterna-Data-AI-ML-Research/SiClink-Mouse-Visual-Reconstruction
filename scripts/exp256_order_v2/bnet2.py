"""EXP256: neighbour networks (bnet.py) trained on all recordings of a mouse, one eighth of the characters left out (fold). Trials to be named never take part.

Difference to bnet.py: the session to be decoded contributes its own known pairs, and the solved Task 2 session is a fifth recording.
Honest scores come from pairs that touch a left-out character.
usage: bnet2.py mouse out_tag [chain=h6 hide=.2 fold=0 s5=FILE or - seed=0 steps=450 self=1]     self=0: session val=j is left out as well (comparison)"""
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from nce import OUT, dev
from bnet import BNet, features, take, score
from passchain import G, P

FOLDS = 8
FOLD = np.random.default_rng(11).permutation(G) % FOLDS


def places(m, j, chain, hide=0., s5='', thr=.8):
    """[pass, character] -> row of the trial in features(m, j), -1 if unknown"""
    if j == 5:
        z = np.load(OUT / f'groups_{m}_5{s5}.npz')
        R, ps = z['R'].astype('f4'), z['passes']
        at = np.full((P, G), -1)
        c = R.argmax(1)
        for g in np.where(R.max(1) > thr)[0]:
            k, f = ps[g].argmax(0), ps[g].max(0)  # best trial of the group for every pass
            for p in range(P):
                if f[p] > thr * R[g].max():
                    at[p, c[g]] = 4 * g + k[p]
        return at
    J = np.load(OUT / f'joint_{chain}.npz')
    post = J['post'][[str(n) for n in J['names']].index(f'{m}_{j}')].copy()
    if hide:
        post[np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[:int(hide * G)], 3] = 0
    k, f = post.argmax(1), post.max(1)
    return np.where(f > thr, 4 * np.arange(G)[:, None] + k, -1).T


def pairs2(m, j, chain, hide=0., s5='', lo=.9):
    J = np.load(OUT / f'joint_{chain}.npz')
    at = places(m, j, chain, hide, s5)
    o = []
    for p in range(P):
        c = np.where(J['p'][p] > lo)[0]
        d = J['j'][p, c]
        x, y = at[p, c], at[p, d]
        ok = (x >= 0) & (y >= 0)
        o.append(np.stack([x[ok], y[ok], np.full(ok.sum(), p), c[ok], d[ok]]))
    return np.concatenate(o, 1)


if __name__ == '__main__':
    m, tag = sys.argv[1:3]
    opt = dict(steps=480, lr=1e-3, low=.1, h=512, q=32, d=96, p=.63, wd=1., chain='h6', hide=.2, fold='0', seed=0, s5='', self=1, val=0, B=1400)
    opt.update(q.split('=') for q in sys.argv[3:])
    steps, lr, val, own = int(opt['steps']), float(opt['lr']), int(opt['val']), int(opt['self'])
    t0 = time.time()
    FT = [features(m, j)[:2] for j in range(1, 5 if opt['s5'] == '-' else 6)]
    for fold_ in str(opt['fold']).split(','):
      opt['fold'] = fold_
      D, V = [], []
      for j in range(1, len(FT) + 1):
        f, U = FT[j - 1]
        pr = pairs2(m, j, opt['chain'], float(opt['hide']), opt['s5'])
        if opt['fold'] == 'none':  # val=4 self=0: networks that never saw session 4; val=0: all sessions
            if own or j != val:
                D.append((f, pr))
            continue
        k = int(opt['fold'])
        out = (FOLD[pr[3]] == k) | (FOLD[pr[4]] == k)
        if not val or j == val:
            V.append((f, pr[:, out]))
        if own or j != val:
            D.append((f, pr[:, ~out]))
      for sd in range(int(opt['seed']), int(opt['seed']) + int(opt.get('n', 1))):
        torch.manual_seed(sd)
        g = np.random.default_rng(sd)
        net = BNet(m, U, D[0][0]['xa'].shape[1] // U, D[0][0]['xb'].shape[1] // U, int(opt['d']), int(opt['h']), float(opt['p']), int(opt['q'])).to(dev)
        old = [q for n, q in net.named_parameters() if n[0] in 'AL']
        new = [q for n, q in net.named_parameters() if n[0] not in 'AL']
        o = torch.optim.AdamW([dict(params=old, lr=lr * float(opt['low'])), dict(params=new, lr=lr)], weight_decay=float(opt['wd']))
        sch = torch.optim.lr_scheduler.OneCycleLR(o, [lr * float(opt['low']), lr], steps, pct_start=.1)
        tl = 0.
        net.train()
        for k in range(steps):
            f, pr = D[k % len(D)]
            q = np.where(pr[2] == g.integers(P))[0]
            q = g.permutation(q)[:int(opt['B'])]
            i, j = torch.as_tensor(pr[0, q], device=dev), torch.as_tensor(pr[1, q], device=dev)
            S = net.a(take(f, i)) @ net.b(take(f, j)).T
            y = torch.arange(len(q), device=dev)
            loss = (F.cross_entropy(S, y) + F.cross_entropy(S.T, y)) / 2
            o.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            o.step()
            sch.step()
            tl = .95 * tl + .05 * (np.log(len(q)) - loss.item())
        s = [round(score(net, *v), 3) for v in V]
        print(f'{m} {tag} fold {fold_} seed {sd}: training pairs {[d[1].shape[1] for d in D]}, unseen characters {[v[1].shape[1] for v in V]}: {s} mean of sessions 1-4 {np.mean(s[:4]) if s else 0:.3f} | training {tl:.2f} | {time.time()-t0:.0f}s', flush=True)
        torch.save(dict(net=net.state_dict(), cfg=(U, D[0][0]['xa'].shape[1] // U, D[0][0]['xb'].shape[1] // U, int(opt['d']), int(opt['h']), float(opt['p']), int(opt['q']))), OUT / f'bnet_{tag}{opt.get("name", "f" + opt["fold"])}s{sd}_{m}.pt')
