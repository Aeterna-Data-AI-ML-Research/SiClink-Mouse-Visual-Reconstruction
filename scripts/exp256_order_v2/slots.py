"""EXP256: recover the presentation sequence shared by all recordings, by belief propagation.

Unknowns: (1) which position follows which, one shared chain; (2) for each recording, which trial sits at which position.
Positions come in groups. A known character with k repeats is a group of k positions and k trials (unknown matching inside the group).
Trials of unknown character form one large group whose positions are characters, with decoder scores as prior.
Evidence for a link always leaves out what the link itself contributed (cavity messages), so the solver cannot confirm its own guesses.
"""
import time
import numpy as np
import torch

dev = 'mps'
EPS = 1e-8


def lse(x, d):
    return torch.logsumexp(x, d)


class Solver:
    """recs: list of dict(a, b) towers sorted by group, optional 'em' log-scores for the unknown group [positions, trials].
    blocks: list of (number of groups, group size); the last block may be the unknown group. extra: number of trials left out."""

    def __init__(s, recs, blocks, extra=0, ref=0, C=2060):
        s.R, s.bl, s.ref = recs, blocks, ref
        s.N = sum(n * k for n, k in blocks)
        s.L = s.N + extra
        s.Q0 = extra / s.L
        s.chunks, s.off, p = [], [], 0
        for n, k in blocks:
            s.off.append(p)
            step = max(1, C // k)
            for q in range(0, n, step):
                s.chunks.append((len(s.off) - 1, q, min(q + step, n)))
            p += n * k
        s.F, s.B, s.em = [], [], []
        for x in recs:
            v = torch.zeros(s.N, device=dev)  # normalise: every trial has one successor and one predecessor
            for _ in range(8):
                u, acc = [], torch.full((s.N,), -torch.inf, device=dev)
                for i in torch.arange(s.N, device=dev).split(C):
                    M = x['a'][i] @ x['b'].T
                    M[torch.arange(len(i)), i] = -1e4
                    w = -lse(M + v, 1)
                    u.append(w)
                    acc = torch.logaddexp(acc, lse(M + w[:, None], 0))
                v = -acc
            x['u'], x['v'] = torch.cat(u) + np.log(s.N), v
            em = [torch.zeros(n, k, k, device=dev) for n, k in blocks]
            if x.get('em') is not None:
                em[-1] = x['em'].to(dev)[None]
            s.em.append(em)
            s.F.append([torch.softmax(e, 2) for e in em])
            s.B.append([torch.softmax(e, 2) for e in em])
        for q, (n, k) in enumerate(blocks):  # the reference recording names the positions of known characters
            if recs[ref].get('em') is None or q < len(blocks) - 1:
                s.F[ref][q] = s.B[ref][q] = torch.eye(k, device=dev).expand(n, k, k)
        s.lam = None

    def rows(s, c):
        q, a, b = c
        k = s.bl[q][1]
        return slice(s.off[q] + a * k, s.off[q] + b * k)

    def like(s, x, c):
        i = s.rows(c)
        M = x['a'][i] @ x['b'].T + x['u'][i][:, None] + x['v']
        ii = torch.arange(i.stop - i.start, device=dev)
        M[ii, ii + i.start] = -30
        return M.clamp(-20, 14).exp()

    def left(s, W, c, X):
        q, a, b = c
        k = s.bl[q][1]
        return torch.bmm(W[q][a:b], X.reshape(b - a, k, -1)).reshape((b - a) * k, -1)

    def right(s, X, W):
        out = []
        for (n, k), o, w in zip(s.bl, s.off, W):
            x = X[:, o:o + n * k]
            out.append(x @ w[0].T if n == 1 else torch.einsum('cgj,gsj->cgs', x.reshape(len(x), n, k), w).reshape(len(x), -1))
        return torch.cat(out, 1)

    def step(s, damp=.5, T=1.):
        N = s.N
        lam = torch.zeros(N, N, device=dev)
        for x, F, B in zip(s.R, s.F, s.B):
            for c in s.chunks:
                lam[s.rows(c)] += torch.log(s.right(s.left(F, c, s.like(x, c)), B) + EPS)
        lam *= T
        lam.fill_diagonal_(-40)
        s.lam = lam
        lv = torch.zeros(N, device=dev)
        bg = torch.tensor(float(np.log(s.Q0 + 1e-9)), device=dev)
        for _ in range(12):  # link probabilities: one successor, one predecessor, background = trials left out
            lu = -torch.cat([torch.logaddexp(lse(lam[s.rows(c)] + lv, 1) - np.log(s.L), bg) for c in s.chunks])
            acc = bg.expand(N)
            for c in s.chunks:
                acc = torch.logaddexp(acc, lse(lam[s.rows(c)] + lu[s.rows(c)][:, None], 0) - np.log(s.L))
            lv = -acc
        s.lu, s.lv = lu, lv
        NF, NB = [], []
        for r, (x, F, B) in enumerate(zip(s.R, s.F, s.B)):
            I = [torch.full((n, k, k), s.Q0 + 1e-6, device=dev) for n, k in s.bl]
            O = [y.clone() for y in I]
            for c in s.chunks:
                i = s.rows(c)
                E = s.like(x, c)
                X = s.left(F, c, E)
                M = s.right(X, B)
                P = (lam[i] - T * torch.log(M + EPS) + lu[i][:, None] + lv - np.log(s.L)).exp()
                P = P / P.sum(1, keepdim=True).clamp_min(1.)
                Y = s.right(E, B)
                q, a, b = c
                k = s.bl[q][1]
                O[q][a:b] += torch.bmm(P.reshape(b - a, k, N), Y.reshape(b - a, k, N).transpose(1, 2))
                for q2, ((n, k2), o) in enumerate(zip(s.bl, s.off)):
                    p, y = P[:, o:o + n * k2], X[:, o:o + n * k2]
                    I[q2] += (p.T @ y)[None] if n == 1 else torch.einsum('cga,cgb->gab', p.reshape(len(p), n, k2), y.reshape(len(p), n, k2))
            f, g = [], []
            for q in range(len(s.bl)):
                unknown = s.R[r].get('em') is not None and q == len(s.bl) - 1
                if r == s.ref and not unknown:
                    f.append(F[q])
                    g.append(B[q])
                    continue
                li, lo, e = torch.log(I[q]), torch.log(O[q]), s.em[r][q]
                A = e + li + lo
                beta = torch.zeros_like(A[:, :1])
                for _ in range(20):
                    al = -lse(A + beta, 2)[:, :, None]
                    beta = -lse(A + al, 1)[:, None]
                mix = lambda new, old: torch.softmax((1 - damp) * torch.log_softmax(new, 2) + damp * torch.log(old + 1e-12), 2)
                f.append(mix(e + li + beta, F[q]))
                g.append(mix(e + lo + beta, B[q]))
                if unknown:
                    s.R[r]['post'] = (A + al + beta).exp()[0]  # [character, trial]
                else:
                    s.R[r].setdefault('match', {})[q] = (A + al + beta).exp()
            NF.append(f)
            NB.append(g)
        s.F, s.B = NF, NB

    def links(s):
        """best successor of every position and its probability"""
        p, j = [], []
        for c in s.chunks:
            x = (s.lam[s.rows(c)] + s.lu[s.rows(c)][:, None] + s.lv - np.log(s.L)).exp()
            a, b = x.max(1)
            p.append(a)
            j.append(b)
        return torch.cat(p), torch.cat(j)


def simulate(nats, emn, shape, iters, seed=0, show=(0, 1, 2, 4, 7, 11, 15, 19, 24, 29)):
    """data with a known order: nats = information per link in each recording, emn = decoder information on unknown trials"""
    g = torch.Generator().manual_seed(seed)
    n1, k1, n2, k2, nu, extra = shape
    N = n1 * k1 + n2 * k2 + nu
    L = N + extra
    d = 32
    seq = torch.randperm(L, generator=g)
    nxt = torch.empty(L, dtype=torch.long)
    nxt[seq] = seq.roll(-1)
    recs, truth = [], []
    for m in nats:
        rho2 = 1 - np.exp(-2 * m / d)
        e = torch.randn(L, d, generator=g)
        st = torch.empty(L, d)
        st[nxt] = rho2**.5 * e + (1 - rho2)**.5 * torch.randn(L, d, generator=g)  # e, st are indexed by position
        q, o = [], 0
        for n, k in ((n1, k1), (n2, k2)):
            q.append((torch.rand(n, k, generator=g).argsort(1) + torch.arange(n)[:, None] * k).reshape(-1) + o)
            o += n * k
        q = torch.cat(q + [torch.randperm(nu, generator=g) + o])  # trial t of this recording sits at position q[t]
        x = dict(a=(rho2**.5 / (1 - rho2) * e[q]).to(dev), b=st[q].to(dev))
        if nu:
            z = torch.randn(nu, nu, generator=g) * (2 * emn)**.5
            z[q[-nu:] - o, torch.arange(nu)] += 2 * emn
            x['em'] = z
        recs.append(x)
        truth.append(q)
    S = Solver(recs, [(n1, k1), (n2, k2)] + ([(1, nu)] if nu else []), extra, ref=int(np.argmax(nats)))
    q0 = truth[S.ref].to(dev)
    if nu:
        q0 = torch.cat([q0[:-nu], torch.arange(N - nu, N, device=dev)])  # unknown group: positions are characters
    inv = torch.full((L,), -1, device=dev)
    inv[q0] = torch.arange(N, device=dev)
    tn = inv[nxt.to(dev)[q0]]
    t = time.time()
    for it in range(iters):
        S.step()
        if it in show:
            p, j = S.links()
            ok = j == tn
            named = [float((R['post'].argmax(0).cpu() == tr[-nu:] - o).float().mean()) if nu else 0 for R, tr in zip(S.R, truth)]
            print(f'it {it+1:2d} {time.time()-t:4.0f}s links right {float(ok.float().mean()):.3f} of {float((tn>=0).float().mean()):.3f} possible | '
                  f'claimed p>.9: {float((p>.9).float().mean()):.3f}, of these right {float(ok[p>.9].float().mean()):.3f} | unknown trials named right {np.round(named, 2)}', flush=True)


if __name__ == '__main__':
    import sys
    simulate([float(x) for x in sys.argv[1].split(',')], float(sys.argv[2]), [int(x) for x in sys.argv[3].split(',')], int(sys.argv[4]))
