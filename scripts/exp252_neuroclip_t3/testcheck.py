"""EXP252: label-free check of decoders on the real test trials.

Reference = fusion of e70 + cnn5 + cnn10, which share no training code with NeuroCLIP. For each candidate: how many bits its scores say about the
reference posterior, at its best temperature. The same number on held-out trials is printed next to the true bits, to show it ranks decoders correctly.
  python testcheck.py heldout_name:test_name ...      ('-' if a side does not exist)
"""
import sys
import numpy as np, torch
from nc import N
from fuse4 import M, expert, fit, sink
from final import test_expert
REF = ('e70', 'cnn5', 'cnn10'); ar = torch.arange(N); T = (.2, .3, .4, .5, .6, .7, .8, .9, 1., 1.2, 1.5)


def agree(L, R):
    return max(float((R * torch.log_softmax(t * L, 1)).sum(1).mean()) for t in T) / np.log(2) + np.log2(N)


for m in M:
    E = [torch.stack(x) for x in zip(*[expert(n, m) for n in REF])]; w = fit(E); Rh = [sink(torch.tensordot(w.float(), e, 1)) for e in E]; del E
    Rt = [sink(torch.tensordot(w.float(), torch.stack(x), 1)) for x in zip(*[test_expert(n, m) for n in REF])]
    for a in sys.argv[1:]:
        h, t = a.split(':'); s = f'{m} {a:60s}'
        if h != '-': L = expert(h, m); s += f' held-out agreement {np.mean([agree(l, r) for l, r in zip(L, Rh)]):.3f}, true bits {np.mean([max(float(torch.log_softmax(k * l, 1)[ar, ar].mean()) for k in T) for l in L]) / np.log(2) + np.log2(N):.3f} |'
        if t != '-': L = expert(t, m); s += f' test agreement {np.mean([agree(l, r) for l, r in zip(L, Rt)]):.3f}'
        print(s, flush=True)
