"""EXP256: strict test of any set of links on a recording that took no part in finding them.

Only the first 40 ms of each trial are used, before the trial's own character can evoke anything, so similar characters cannot fake a link.
Per link probability p the usable evidence is log(1 - p + p E), E = likelihood ratio averaged over the 4 x 4 trial pairs.
Purity = share of links that are right, estimated against links known to be right (trials cut at 210 ms, same 4 x 4 dilution)."""
import numpy as np
import torch
from nce import Rec, OUT, dev, CA, feat, z_
from nce2 import C1 as W1
from tok import G
from bound import parts


class Referee:
    def __init__(s, m='mice1', j=4, tag='v3'):
        a, b1, _, o = parts(m, j, tag)
        n = len(a)
        s.name = f'{m}_{j}'

        def norm(a, b, mask):
            v = torch.zeros(len(b), device=dev)
            for _ in range(6):
                u, acc = [], torch.full((len(b),), -torch.inf, device=dev)
                for k in range(0, len(a), 2054):
                    M = a[k:k + 2054] @ b.T
                    if mask:
                        q = torch.arange(len(M), device=dev)
                        M[q, q + k] = -1e4
                    w = -torch.logsumexp(M + v, 1)
                    u.append(w)
                    acc = torch.logaddexp(acc, torch.logsumexp(M + w[:, None], 0))
                v = -acc
            return torch.cat(u) + np.log(len(b)), v

        def pool(a, b, u, v, o):
            return torch.cat([(a[k] @ b[o].T + u[k][:, None] + v[o]).clamp(-20, 14).exp().reshape(-1, 4, G, 4).mean((1, 3)) for k in o.split(4 * 229)])
        s.E = pool(a, b1, *norm(a, b1, True), o)
        # known links: end and start vectors of the same trial, cut at 210 ms; character h = its true trial plus three others
        from nce3 import Net3
        r = Rec(m, j)
        net = Net3(r.U).to(dev)
        net.load_state_dict(torch.load(OUT / f'nce3_{tag}_{m}.pt', map_location=dev))
        net.eval()
        ii = torch.arange(n, device=dev).split(2054)
        with torch.no_grad():
            x = z_(torch.cat([feat(r, i, 210., 'A', CA, 150.) for i in ii]))
            y = z_(torch.cat([feat(r, i, 210., 'B', W1, 40.) for i in ii]))
            ka, kb = torch.cat([net.a(x[i]) for i in ii]), torch.cat([net.b(y[i], None) for i in ii])
        g = torch.Generator().manual_seed(0)
        p = torch.randperm(G, generator=g).to(dev)
        idx = o.reshape(G, 4)
        col = idx[p].clone()
        col[:, 0] = idx[:, 0]
        u, v = norm(ka, kb, False)
        K = torch.cat([(ka[k] @ kb[col.reshape(-1)].T + u[k][:, None] + v[col.reshape(-1)]).clamp(-20, 14).exp().reshape(-1, 4, G, 4).mean((1, 3)) for k in o.split(4 * 229)])
        s.known = torch.log(K.diagonal() + .02)
        s.rand = torch.log(s.E[torch.arange(G, device=dev), p] + .02)

    def __call__(s, pi, thr=.03):
        """pi: [character, character] link probabilities. Returns total evidence, shuffled control and purity by confidence."""
        i, j = torch.where(pi > thr)
        q = pi[i, j].clamp(max=1)
        perm = torch.randperm(G, device=dev)
        f = lambda i, j: float(torch.log1p(q * (s.E[i, j] - 1)).sum())
        L = torch.log(s.E[i, j] + .02)
        k, r = float(s.known.mean()), float(s.rand.mean())
        out = []
        for lo, hi in ((.8, 9), (.5, .8), (.2, .5), (.05, .2)):
            w = (q >= lo) & (q < hi)
            if int(w.sum()) > 20:
                out.append(f'{lo}-{min(hi, 1)}: {float(q[w].mean()):.2f} claimed, {(float(L[w].mean()) - r) / (k - r):.2f}+-{float(L[w].std()) / int(w.sum())**.5 / (k - r):.2f} right (n={int(w.sum())})')
        return f'REFEREE {s.name}: evidence {f(i, j):+.0f} (reversed {f(j, i):+.0f}, shuffled {f(i, perm[j]):+.0f}) | ' + '; '.join(out)


def to_characters(S):
    """solver links between positions -> links between training characters"""
    out = []
    for c in S.chunks:
        if c[0] == 0:
            k = S.bl[0][1]
            P = (S.lam[S.rows(c)] + S.lu[S.rows(c)][:, None] + S.lv - np.log(S.L)).exp()[:, :k * G]
            out.append(P.reshape(-1, k, G, k).sum((1, 3)))
    return torch.cat(out)
