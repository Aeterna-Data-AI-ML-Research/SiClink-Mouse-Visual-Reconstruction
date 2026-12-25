"""EXP256: continuity score, version 5: specialised on the first `win` ms after the cut (no response to the new character yet).
Trained only inside trials, no labels, no images. Tower networks plus unit-by-unit memory terms.
usage: nce5.py mouse steps tag seed [unit_dims width dropout win dims]"""
import math
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from nce import Rec, Tower, feat, z_, OUT, dev, nats

CA = (.4, 1.2, 2.5, 5, 10, 20, 40, 80)
CB = (.4, 1.2, 2.5, 5, 10, 20, 35)


class Net5(nn.Module):
    def __init__(s, U, q=6, h=1024, p=.3, win=40, d=256, start=0):
        super().__init__()
        s.U, s.q, s.win, s.start = U, q, win, start
        s.A, s.B = Tower(U * len(CA), d, h, p), Tower(U * len(CB), d, h, p)
        s.k = nn.Parameter(torch.tensor(-3.))
        for T in (s.A, s.B):
            nn.init.normal_(T.l.weight, std=.01)
            nn.init.zeros_(T.n[-1].weight)
        if q:
            s.wa = nn.Parameter(torch.randn(U, len(CA), q) * .3)
            s.wb = nn.Parameter(torch.randn(U, len(CB), q) * .3)
            s.ku = nn.Parameter(torch.tensor(-3.))
        s.dr = nn.Dropout(.15)

    def a(s, x):
        y = s.k.exp() * s.A(x)[0]
        return torch.cat([y, s.ku.exp() * torch.einsum('bui,uij->buj', s.dr(x).reshape(len(x), s.U, -1), s.wa).flatten(1)], 1) if s.q else y

    def b(s, x):
        y = s.B(x)[0]
        return torch.cat([y, torch.einsum('bui,uij->buj', s.dr(x).reshape(len(x), s.U, -1), s.wb).flatten(1)], 1) if s.q else y


def fa(r, i, cut):
    return feat(r, i, cut, 'A', CA, 150.)


def fb(r, i, cut, win):
    return feat(r, i, cut, 'B', CB, float(win))


def load5(tag, m, U):
    z = torch.load(OUT / f'nce5_{tag}_{m}.pt', map_location=dev, weights_only=False)
    net = Net5(U, *z['cfg']).to(dev)
    net.load_state_dict(z['net'])
    return net.eval()


def vectors(net, r, cut_a=250., cut_b=0.):
    cut_b += net.start
    ii = torch.arange(r.n, device=dev).split(2054)
    with torch.no_grad():
        x = z_(torch.cat([fa(r, i, cut_a) for i in ii]))
        a = torch.cat([net.a(x[i]) for i in ii])
        x = z_(torch.cat([fb(r, i, cut_b, net.win) for i in ii]))
        return a, torch.cat([net.b(x[i]) for i in ii])


if __name__ == '__main__':
    m, steps, tag, seed = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    o = [6, 1024, .3, 40, 256, 0]
    for n, v in enumerate(sys.argv[5:]):
        o[n] = float(v)
    cfg = (int(o[0]), int(o[1]), o[2], int(o[3]), int(o[4]), int(o[5]))
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    R = [Rec(m, j) for j in range(1, 5)]
    net = Net5(R[0].U, *cfg).to(dev)
    Bn = 2560
    ix = lambda a: torch.as_tensor(a, device=dev)
    te = np.arange(0, R[0].n, 10)
    tr = np.setdiff1d(np.arange(R[0].n), te)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-3, steps, pct_start=.1)
    t0 = time.time()
    y = torch.arange(Bn, device=dev)
    win, st = cfg[3], cfg[5]
    last = 250. - win - st

    def ev():
        net.eval()
        i = ix(te)
        with torch.no_grad():
            o = [nats(net.a(z_(fa(r, i, last))) @ net.b(z_(fb(r, i, last + st, win))).T) for r in R]
        net.train()
        return np.round(o, 2)

    for k in range(steps):
        r = R[k % 4]
        i = ix(g.choice(tr, Bn, replace=False))
        c = float(g.uniform(min(155, last - 10), last))
        S = net.a(z_(fa(r, i, c))) @ net.b(z_(fb(r, i, c + st, win))).T
        loss = (F.cross_entropy(S, y) + F.cross_entropy(S.T, y)) / 2
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        sched.step()
        if (k % (steps // 3) == 0 and k) or k == steps - 1:
            print(m, tag, k, f'held-out nats, {st}-{st+win} ms after the cut, by session {ev()} | training {math.log(Bn)-loss.item():.2f} | {time.time()-t0:.0f}s', flush=True)
            torch.save(dict(net=net.state_dict(), cfg=cfg), OUT / f'nce5_{tag}_{m}.pt')
