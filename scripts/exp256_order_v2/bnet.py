"""EXP256: neighbour score trained on the recovered boundaries (about 13,000 pairs per recording), on top of the inside-trial networks.

score(i, j) = pretrained early net + pretrained late net (fine-tuned slowly) + a new low-rank part that sees the whole previous and the whole next trial.
Batches come from one pass of one recording, so the network cannot win by drift alone.
Check: a session (or a character fold) that took no part in training.

usage: bnet.py mouse out_tag [key=value]
   val=4 / val=none     session left out and scored        fold=0..3 / none   pairs touching this quarter of the characters are left out and scored
   steps=500 lr=3e-4 low=.1 (relative rate of the pretrained part) h=512 q=8 d=128 p=.4 wd=.1 chain=t1 seed=0"""
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from nce import Rec, OUT, dev, z_
from nce5 import load5, fa, fb
from slow import counts
from passchain import G, P

TW = ((0, 25), (25, 50), (50, 100), (100, 150), (150, 200), (200, 250))
FOLD = np.random.default_rng(11).permutation(G) % 4


class Side(nn.Module):
    """low-rank linear part + small network, per-unit terms included"""

    def __init__(s, U, n, d, h, p, q):
        super().__init__()
        s.U = U
        s.lin = nn.Linear(U * n, d, bias=False)
        s.net = nn.Sequential(nn.Dropout(p), nn.Linear(U * n, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, d))
        s.unit = nn.Parameter(torch.randn(U, n, q) * .2)
        s.dr = nn.Dropout(p)
        nn.init.normal_(s.lin.weight, std=.01)

    def forward(s, x):
        return torch.cat([s.lin(s.dr(x)) + s.net(x), torch.einsum('bui,uij->buj', s.dr(x).reshape(len(x), s.U, -1), s.unit).flatten(1)], 1)


class BNet(nn.Module):
    def __init__(s, m, U, na, nb, d=128, h=512, p=.4, q=8):
        super().__init__()
        s.A, s.L = load5('A', m, U), load5('L', m, U)
        s.x, s.y = Side(U, na, d, h, p, q), Side(U, nb, d, h, p, q)
        s.k = nn.Parameter(torch.tensor([-.35, -1.05, -3.5, -3.5]))
        s.d = d

    def a(s, f):
        k = s.k.exp()
        y = s.x(f['xa'])
        return torch.cat([s.A.a(f['fa']) * k[0], s.L.a(f['fa']) * k[1], y[:, :s.d] * k[2], y[:, s.d:] * k[3]], 1)

    def b(s, f):
        return torch.cat([s.A.b(f['fbA']), s.L.b(f['fbL']), s.y(f['xb'])], 1)


def features(m, j, net=None):
    """all trials of a recording in a fixed order: training by character (or Task 2 groups), then Task 3"""
    r = Rec(m, j)
    kind, lab = np.asarray(r.kind), np.asarray(r.label)
    i = np.where(kind == (0 if j < 5 else 3))[0]
    full = np.r_[i[np.argsort(lab[i], kind='stable')], np.where(kind == 2)[0]]
    o = torch.as_tensor(full, device=dev)
    A, L = load5('A', m, r.U), load5('L', m, r.U)
    with torch.no_grad():
        q = o.split(2290)
        n = lambda x: ((x - x.mean(0)) / x.std(0).clamp_min(.05))[o]
        w = torch.stack([n(counts(r, *t)) for t in TW], 2)  # [trial, unit, window]
        f = dict(fa=z_(torch.cat([fa(r, k, 250.) for k in q])), fbA=z_(torch.cat([fb(r, k, 0., A.win) for k in q])), fbL=z_(torch.cat([fb(r, k, float(L.start), L.win) for k in q])))
        u = lambda x: x.reshape(len(x), r.U, -1)
        f['xa'] = torch.cat([w, u(f['fa'])], 2).flatten(1)
        f['xb'] = torch.cat([w, u(f['fbA'])], 2).flatten(1)
    return {k: v.half() for k, v in f.items()}, r.U, full


def pairs(chain, m, j, lo=.9):
    """certain neighbours (previous trial, next trial, pass)"""
    J = np.load(OUT / f'joint_{chain}.npz')
    post = J['post'][[str(n) for n in J['names']].index(f'{m}_{j}')]
    k, f = post.argmax(1), post.max(1)
    at = np.where(f > .8, 4 * np.arange(G)[:, None] + k, -1).T
    o = []
    for p in range(P):
        c = np.where(J['p'][p] > lo)[0]
        x, y = at[p, c], at[p, J['j'][p, c]]
        ok = (x >= 0) & (y >= 0)
        o.append(np.stack([x[ok], y[ok], np.full(ok.sum(), p)]))
    return np.concatenate(o, 1)


take = lambda f, i: {k: v[i].float() for k, v in f.items()}


def score(net, f, pr, scale=1.):
    """nats about the true partner among the trials of the same pass, both directions averaged, after normalisation"""
    net.eval()
    o = []
    with torch.no_grad():
        for p in range(P):
            i, j = (torch.as_tensor(q, device=dev) for q in pr[:2, pr[2] == p])
            A = torch.cat([net.a(take(f, q)) for q in i.split(1024)])
            B = torch.cat([net.b(take(f, q)) for q in j.split(1024)])
            M = A @ B.T * scale
            v = torch.zeros(len(j), device=dev)
            for _ in range(6):
                u = -torch.logsumexp(M + v, 1)
                v = -torch.logsumexp(M + u[:, None], 0)
            k = torch.arange(len(i), device=dev)
            o.append((M + u[:, None] + v)[k, k] + np.log(len(i)))
    net.train()
    return float(torch.cat(o).mean())


if __name__ == '__main__':
    m, tag = sys.argv[1:3]
    opt = dict(steps=500, lr=3e-4, low=.1, h=512, q=8, d=128, p=.4, wd=.1, chain='t1', val='4', fold='none', seed=0, tasks='')
    opt.update(q.split('=') for q in sys.argv[3:])
    steps, lr = int(opt['steps']), float(opt['lr'])
    torch.manual_seed(int(opt['seed']))
    g = np.random.default_rng(int(opt['seed']))
    t0 = time.time()
    D, V = [], []
    for j in range(1, 5):
        f, U, _ = features(m, j)
        pr = pairs(opt['chain'], m, j)
        if str(j) == opt['val']:
            V.append((f, pr))
        elif opt['fold'] != 'none':
            k = int(opt['fold'])
            out = (FOLD[pr[0] // 4] == k) | (FOLD[pr[1] // 4] == k)
            D.append((f, pr[:, ~out]))
            V.append((f, pr[:, out]))
        else:
            D.append((f, pr))
    net = BNet(m, U, f['xa'].shape[1] // U, f['xb'].shape[1] // U, int(opt['d']), int(opt['h']), float(opt['p']), int(opt['q'])).to(dev)
    show = lambda: [round(score(net, *v), 3) for v in V]
    for c in (0., 1.):  # reference: pretrained part alone at two weights of the late net
        with torch.no_grad():
            keep = net.k.clone()
            net.k[2:] = -20.
            net.k[1] = -20. if c == 0 else keep[1]
        ref = [max(round(score(net, *v, s), 3) for s in (.8, 1., 1.25)) for v in V]
        print(f'{m} {tag}: pairs {[d[1].shape[1] for d in D]}, scored on {[v[1].shape[1] for v in V]} unseen; before training, late net {"off" if c == 0 else "on"}: {ref} | {time.time()-t0:.0f}s', flush=True)
        with torch.no_grad():
            net.k.copy_(keep)
    old = [q for n, q in net.named_parameters() if n[0] in 'AL']
    new = [q for n, q in net.named_parameters() if n[0] not in 'AL']
    o = torch.optim.AdamW([dict(params=old, lr=lr * float(opt['low'])), dict(params=new, lr=lr)], weight_decay=float(opt['wd']))
    sch = torch.optim.lr_scheduler.OneCycleLR(o, [lr * float(opt['low']), lr], steps, pct_start=.1)
    log, tl = [], 0.
    net.train()
    for k in range(steps):
        f, pr = D[k % len(D)]
        q = np.where(pr[2] == g.integers(P))[0]
        q = g.permutation(q)[:1400]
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
        if (k + 1) % (steps // 5) == 0:
            log.append((show(), round(tl, 2)))
            print(f'   step {k+1}: unseen {log[-1][0]} | training {tl:.2f} | weights {np.round(net.k.exp().tolist(), 2)} | {time.time()-t0:.0f}s', flush=True)
    torch.save(dict(net=net.state_dict(), cfg=(U, f['xa'].shape[1] // U, f['xb'].shape[1] // U, int(opt['d']), int(opt['h']), float(opt['p']), int(opt['q']))), OUT / f'bnet_{tag}_{m}.pt')
