"""EXP256: how well do the neighbour networks work inside the trials of the Task 2 session (never used in their training) compared with the training sessions"""
import numpy as np, torch
from nce import Rec, OUT, dev, z_, nats
from nce5 import load5, fa, fb
for m in ('mice1', 'mice2'):
    for tag in ('A', 'L'):
        o = []
        for j in (1, 2, 3, 4, 5):
            r = Rec(m, j); net = load5(tag, m, r.U); last = 250. - net.win - net.start; i = torch.as_tensor(np.arange(0, r.n, 10)[:1050], device=dev)
            with torch.no_grad(): o.append(round(float(nats(net.a(z_(fa(r, i, last))) @ net.b(z_(fb(r, i, last + net.start, net.win))).T)), 2))
            if tag == 'A': o[-1] = (o[-1], 'spikes/trial', round(float((r.t >= 0).sum() / r.n), 0) if hasattr(r, 't') else None)
        print(m, tag, 'nats inside held-out trials, sessions 1-5:', o, flush=True)
