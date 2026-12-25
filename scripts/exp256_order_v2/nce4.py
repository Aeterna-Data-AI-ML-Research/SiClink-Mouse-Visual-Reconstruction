"""EXP256: continuity score, version 4: version 3 plus unit-by-unit memory terms (each unit's recent firing against its own next firing).
usage: nce4.py mouse steps tag seed [unit_dims] [width] [dropout] [batch]"""
import math
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from nce import Rec, OUT, dev, nats, CA
from nce2 import C1, C2, tail, head
from nce3 import Net3


class Net4(Net3):
    def __init__(s, U, q=6, h=1024, p=.35, d=256):
        super().__init__(U, d, h, p)
        s.U, s.q = U, q
        if q:
            s.wa = nn.Parameter(torch.randn(U, len(CA), q) * .3)
            s.wb = nn.Parameter(torch.randn(U, len(C1) + len(C2), q) * .3)
            s.ku = nn.Parameter(torch.tensor(-3.))
        s.dr = nn.Dropout(.15)

    def a(s, x):
        y = super().a(x)
        if not s.q:
            return y
        return torch.cat([y, s.ku.exp() * torch.einsum('bui,uij->buj', s.dr(x).reshape(len(x), s.U, -1), s.wa).flatten(1)], 1)

    def b(s, x1, x2):
        y = super().b(x1, x2)
        if not s.q:
            return y
        n = len(x1)
        x2 = torch.zeros(n, s.U * len(C2), device=x1.device) if x2 is None else x2
        x = torch.cat([x1.reshape(n, s.U, -1), x2.reshape(n, s.U, -1)], 2)
        return torch.cat([y, torch.einsum('bui,uij->buj', s.dr(x), s.wb).flatten(1)], 1)


if __name__ == '__main__':
    m, steps, tag, seed = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    opts = [6, 1024, .35, 2560]
    for n, v in enumerate(sys.argv[5:]):
        opts[n] = float(v)
    q, h, p, Bn = int(opts[0]), int(opts[1]), opts[2], int(opts[3])
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    R = [Rec(m, j) for j in range(1, 5)]
    net = Net4(R[0].U, q, h, p).to(dev)
    ix = lambda a: torch.as_tensor(a, device=dev)
    te = np.arange(0, R[0].n, 10)
    tr = np.setdiff1d(np.arange(R[0].n), te)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-3, steps, pct_start=.1)
    t0 = time.time()
    y = torch.arange(Bn, device=dev)
    tn = []

    def ev():
        net.eval()
        i = ix(te)
        with torch.no_grad():
            o = [[nats(net.a(tail(r, i, c)) @ net.b(*head(r, i, c, two)).T) for c, two in ((160., False), (160., True), (210., False))] for r in R]
        net.train()
        return np.round(np.mean(o, 0), 2)

    for k in range(steps):
        r = R[k % 4]
        i = ix(g.choice(tr, Bn, replace=False))
        two = k % 16 >= 4
        c = float(g.uniform(145, 160) if two else g.uniform(160, 210))
        S = net.a(tail(r, i, c)) @ net.b(*head(r, i, c, two)).T
        loss = (F.cross_entropy(S, y) + F.cross_entropy(S.T, y)) / 2
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        sched.step()
        if two:
            tn.append(loss.detach())
        if (k % (steps // 3) == 0 and k) or k == steps - 1:
            print(m, tag, k, f'held-out nats: cut 160 with 40 / 90 ms, cut 210 with 40 ms: {ev()} | training {math.log(Bn)-float(torch.stack(tn[-30:]).mean()):.2f} | {time.time()-t0:.0f}s', flush=True)
            torch.save(dict(net=net.state_dict(), cfg=(q, h, p)), OUT / f'nce4_{tag}_{m}.pt')
