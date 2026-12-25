"""EXP256: how informative is the score at real boundaries? Links and their probabilities come from other sessions; the session under test is unseen.

For a scale (alpha) and a weight of the 40-90 ms part (beta), the mixture log likelihood  sum log(1 - p + p * E)  over candidate links is the
usable evidence. It peaks at the honest setting. A shuffled control should give nothing.
usage: bound.py score_tag fit_sessions test_session"""
import sys
import numpy as np
import torch
from nce import Rec, feat, z_, OUT, dev, CA
from nce2 import C1, C2
from slots import Solver
from tok import G, C1 as T1N
from real import load


def parts(m, j, tag):
    """end-of-trial vectors, 0-40 ms vectors, 40-90 ms vectors, training trials sorted by character"""
    r = Rec(m, j)
    try:
        from nce4 import Net4
        z = torch.load(OUT / f'nce4_{tag}_{m}.pt', map_location=dev, weights_only=False)
        net = Net4(r.U, *z['cfg']).to(dev)
        net.load_state_dict(z['net'])
    except FileNotFoundError:
        from nce3 import Net3
        net = Net3(r.U).to(dev)
        net.load_state_dict(torch.load(OUT / f'nce3_{tag}_{m}.pt', map_location=dev))
    net.eval()
    ii = torch.arange(r.n, device=dev).split(2054)
    with torch.no_grad():
        f = lambda *w: z_(torch.cat([feat(r, i, *w) for i in ii]))
        x = f(250., 'A', CA, 150.)
        a = torch.cat([net.a(y) for y in x.split(2054)])
        x1, x2 = f(0., 'B', C1, 40.), f(40., 'B', C2, 50.)
        b1 = torch.cat([net.b(x1[i], None) for i in ii])
        b = torch.cat([net.b(x1[i], x2[i]) for i in ii])
    o = np.flatnonzero(r.kind == 0)
    o = torch.as_tensor(o[np.argsort(r.label[o], kind='stable')], device=dev)
    return a, b1, b - b1, o


def pooled(a, b, o):
    """character-pair likelihood ratios (mean over 4 x 4 trials), normalised over all trials of the session"""
    n = len(a)
    v = torch.zeros(n, device=dev)
    for _ in range(6):
        u, acc = [], torch.full((n,), -torch.inf, device=dev)
        for k in range(0, n, 2054):
            M = a[k:k + 2054] @ b.T
            q = torch.arange(len(M), device=dev)
            M[q, q + k] = -1e4
            w = -torch.logsumexp(M + v, 1)
            u.append(w)
            acc = torch.logaddexp(acc, torch.logsumexp(M + w[:, None], 0))
        v = -acc
    u = torch.cat(u)
    out = []
    for k in o.split(4 * 229):
        M = (a[k] @ b[o].T + u[k][:, None] + v[o] + np.log(n)).clamp(-20, 14).exp()
        out.append(M.reshape(-1, 4, G, 4).mean((1, 3)))
    return torch.cat(out)


def link_probs(tag, names, iters=6):
    S = Solver([load(tag, r) for r in names], [(G, 4), (T1N, 20)], extra=2748, ref=names.index('mice1_3') if 'mice1_3' in names else 0)
    for _ in range(iters):
        S.step()
    out = []
    for c in S.chunks:
        if c[0] == 0:
            P = (S.lam[S.rows(c)] + S.lu[S.rows(c)][:, None] + S.lv - np.log(S.L)).exp()[:, :4 * G]
            out.append(P.reshape(-1, 4, G, 4).sum((1, 3)))
    return torch.cat(out).clamp(0, 1)


if __name__ == '__main__':
    tag, use, test = sys.argv[1], sys.argv[2].split(','), int(sys.argv[3])
    p = OUT / f"gpi_{tag}_{''.join(use)}.npy"
    if not p.exists():
        np.save(p, link_probs(tag, [f'mice{m}_{j}' for m in (1, 2) for j in use]).cpu().numpy())
    pi = torch.as_tensor(np.load(p)).to(dev)
    i, j = torch.where(pi > .03)
    q = pi[i, j]
    print(f'{len(i)} candidate links, {float(q.sum()):.0f} expected right')
    perm = torch.randperm(G, device=dev)
    for m in ('mice1', 'mice2'):
        a, b1, b2, o = parts(m, test, tag)
        for beta in (0, .5, 1.):
            row = []
            for alpha in (.4, .55, .7, .85, 1.):
                E = pooled(alpha * a, b1 + beta * b2, o)
                ll = lambda i, j: float(torch.log1p(q * (E[i, j] - 1)).sum()) / float(q.sum())
                row.append(f'{ll(i, j):+.3f} ({ll(i, perm[j]):+.3f})')
            print(m, f'40-90 ms weight {beta}: evidence per right link (shuffled) at scale .4 .55 .7 .85 1:', ' '.join(row), flush=True)
