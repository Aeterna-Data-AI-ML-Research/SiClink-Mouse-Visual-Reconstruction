"""EXP256: combined boundary score = fast score (0-40 ms full weight, 40-90 ms half weight) + slow brain state.

usage: combine.py fast_tag out_tag sessions          build the vectors for the solver
       combine.py eval out_tag fit_sessions test     links from fit_sessions, total evidence on an unseen session (fast score only)"""
import sys
import time
import numpy as np
import torch
from nce import Rec, OUT, dev
from links import sink
from tok import G
from bound import parts, pooled, link_probs
from slow import state_pair

W = dict(mice1=(.5, .35), mice2=(.7, .5))  # weights of the 40-90 ms part and of the state


def build(fast, out, m, j):
    p = OUT / f'tw{out}_{m}_{j}.npz'
    if p.exists():
        return
    a, b1, b2, _ = parts(m, j, fast)
    r = Rec(m, j)
    za, zb, _ = state_pair(r, (0, 250), (0, 250))
    be, al = W[m]
    c = lambda x: x.cpu().numpy().astype('f4')
    np.savez(p, a=c(torch.cat([a, al * za], 1)), b=c(torch.cat([b1 + be * b2, zb], 1)), label=r.label, kind=r.kind)


def total(pi, fast, test):
    """evidence that an unseen session gives to these links; more and better links give more"""
    i, j = torch.where(pi > .03)
    q = pi[i, j]
    perm = torch.randperm(G, device=dev)
    out = []
    for m in ('mice1', 'mice2'):
        a, b1, b2, o = parts(m, test, fast)
        E = pooled(a, b1 + W[m][0] * b2, o)
        f = lambda i, j: float(torch.log1p(q * (E[i, j] - 1)).sum())
        out.append(f'{m} {f(i, j):+.0f} (shuffled {f(i, perm[j]):+.0f}, reversed {f(j, i):+.0f})')
    return f'expected right {float(q.sum()):.0f}, p>.5 {int((q>.5).sum())}, p>.9 {int((q>.9).sum())} | evidence from session {test}: ' + ', '.join(out)


if __name__ == '__main__':
    t = time.time()
    if sys.argv[1] == 'eval':
        tag, use, test, fast = sys.argv[2], sys.argv[3].split(','), int(sys.argv[4]), sys.argv[5]
        for g in sys.argv[6].split(','):  # links files to compare
            print(g, total(torch.as_tensor(np.load(OUT / f'gpi_{g}.npy')).to(dev), fast, test), flush=True)
    else:
        fast, out, js = sys.argv[1], sys.argv[2], sys.argv[3].split(',')
        names = [f'mice{m}_{j}' for m in (1, 2) for j in js]
        for n in names:
            build(fast, out, *n.split('_'))
        print(f'vectors {time.time()-t:.0f}s', flush=True)
        pi = link_probs(out, names, int(sys.argv[4]) if len(sys.argv) > 4 else 6)
        np.save(OUT / f"gpi_{out}_{''.join(js)}.npy", pi.cpu().numpy())
        print(f"{out}: expected right {float(pi.sum()):.0f} of ~5880, p>.5 {int((pi>.5).sum())}, p>.9 {int((pi>.9).sum())} | {time.time()-t:.0f}s", flush=True)
