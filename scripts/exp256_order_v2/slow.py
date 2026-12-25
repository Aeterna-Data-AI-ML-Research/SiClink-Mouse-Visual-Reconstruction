"""EXP256: does slow brain state (whole-trial activity, character average removed) link neighbouring trials beyond the fast score?

A linear model of how the first and second half of a trial co-vary gives a state score, applied from trial i to trial j.
Judged with the yardstick of bound.py on a session that the links never used. usage: slow.py score_tag fit_sessions test_session"""
import sys
import numpy as np
import torch
from nce import Rec, OUT, dev
from tok import G
from bound import parts, pooled


def counts(r, w0, w1):
    t, u = r.t, r.u
    ok = ((t >= w0) & (t < w1)).float()
    x = torch.zeros(r.n * r.U, device=dev).index_add_(0, (torch.arange(r.n, device=dev)[:, None] * r.U + u).reshape(-1), torch.nan_to_num(ok).reshape(-1))
    return torch.sqrt(x.reshape(r.n, r.U) + .375)


def groups(r):
    """trials of the same character (training or Task 1); Task 3 trials get no character average"""
    g = np.where(r.kind == 0, r.label, np.where(r.kind == 1, G + r.label, G + 340))
    return torch.as_tensor(g, device=dev)


def residual(x, g):
    n = torch.zeros(G + 341, device=dev).index_add_(0, g, torch.ones(len(g), device=dev))
    s = torch.zeros(G + 341, x.shape[1], device=dev).index_add_(0, g, x)
    n_ = n[g][:, None]
    y = x - x.mean(0) - .8 * (s[g] - x - (n_ - 1) * x.mean(0)) / (n_ - 1) * (n_ / (n_ + 40))  # shrunken average of the other repeats
    return y / (y.std(0) + 1e-3)


def state_pair(r, wa, wb, k=30, lam=.05, fit=((0, 125), (125, 250))):
    """canonical directions between two halves of the same trial; returns vectors for windows wa (trial i) and wb (trial j)"""
    g = groups(r)
    f = lambda w: residual(counts(r, *w), g)
    X, Y = f(fit[0]), f(fit[1])
    n = len(X)

    def white(Z):
        e, v = torch.linalg.eigh((Z.T @ Z / n).cpu())
        return (v @ torch.diag((e + lam) ** -.5) @ v.T).to(dev)
    Wx, Wy = white(X), white(Y)
    U, s, V = torch.linalg.svd(((X @ Wx).T @ (Y @ Wy) / n).cpu())
    s = s[:k].clamp(max=.97).to(dev)
    P, Q = Wx @ U[:, :k].to(dev), Wy @ V[:k].T.to(dev)
    A, B = f(wa), f(wb)
    za, zb = A @ Q, B @ P  # trial i plays the earlier part, trial j the later part; the state is symmetric to first order
    za, zb = za / za.std(0), zb / zb.std(0)
    return za * s / (1 - s**2), zb, s


if __name__ == '__main__':
    tag, use, test = sys.argv[1], sys.argv[2].split(','), int(sys.argv[3])
    pi = torch.as_tensor(np.load(OUT / f"gpi_{tag}_{''.join(use)}.npy")).to(dev)
    i, j = torch.where(pi > .03)
    q = pi[i, j]
    perm = torch.randperm(G, device=dev)
    for m in ('mice1', 'mice2'):
        a, b1, b2, o = parts(m, test, tag)
        r = Rec(m, test)
        ev = lambda A, B: (lambda E: (float(torch.log1p(q * (E[i, j] - 1)).sum() / q.sum()), float(torch.log1p(q * (E[i, perm[j]] - 1)).sum() / q.sum()), float(torch.log1p(q * (E[j, i] - 1)).sum() / q.sum())))(pooled(A, B, o))
        base = b1 + .5 * b2
        print(m, 'fast score alone: %+.3f (shuffled %+.3f, reversed %+.3f)' % ev(a, base), flush=True)
        for nm, wa, wb in (('second half -> first half', (125, 250), (0, 125)), ('whole -> whole', (0, 250), (0, 250))):
            za, zb, s = state_pair(r, wa, wb)
            for al in (.2, .5, .9):
                print(f'   {nm}, state weight {al}: state alone %+.3f (%+.3f, %+.3f)' % ev(al * za, zb), '| with fast %+.3f (%+.3f, %+.3f)' % ev(torch.cat([a, al * za], 1), torch.cat([base, zb], 1)), flush=True)
        print('   strongest state correlations inside a trial', s[:8].cpu().numpy().round(2))
