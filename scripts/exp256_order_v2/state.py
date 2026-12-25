"""EXP256: sequence solver with slow brain state.

State lasts many trials, so the trials around a position (in the same recording) predict the state of the trial at that position. Two uses:
  matching: trial i fits position s if its state agrees with the state of the neighbours of s in that recording;
  links:    s -> s' is likely if the states before s agree with the states after s', summed over recordings.
For recording r the neighbours always come from links judged by the OTHER recordings, so agreement in r is an honest test of those links.
usage: state.py fast_tag iters out_name [recordings]"""
import sys
import time
import numpy as np
import torch
from nce import Rec, OUT
from slots import Solver, dev, EPS, lse
from slow import counts, groups, residual
from tok import G, C1

KS = 10


def state_vectors(m, j, order, lam=.05):
    """whole-trial brain state, made Gaussian, one row per trial in solver order"""
    r = Rec(m, j)
    g = groups(r)
    X, Y = (residual(counts(r, *w), g) for w in ((0, 125), (125, 250)))
    n = len(X)

    def white(Z):
        e, v = torch.linalg.eigh((Z.T @ Z / n).cpu())
        return (v @ torch.diag((e + lam) ** -.5) @ v.T).to(dev)
    Wx, Wy = white(X), white(Y)
    U, s, V = torch.linalg.svd(((X @ Wx).T @ (Y @ Wy) / n).cpu())
    z = X @ Wx @ U[:, :KS].to(dev) + Y @ Wy @ V[:KS].T.to(dev)
    rank = z.argsort(0).argsort(0).float()
    z = torch.erfinv((2 * rank + 1) / n - 1) * 2**.5
    return z[torch.as_tensor(order, device=dev)], s[:KS]


class StateSolver(Solver):
    def __init__(s, recs, blocks, extra=0, ref=0, C=2060, gamma=.85, wm=.7, wl=.7):
        super().__init__(recs, blocks, extra, ref, C)
        s.g, s.wm, s.wl = gamma, wm, wl
        s.prior = [[e.clone() for e in em] for em in s.em]
        z0 = lambda k: torch.zeros(s.N, k, device=dev)
        for r, x in enumerate(recs):
            x['f'], x['bk'], x['wf'], x['wb'] = z0(KS), z0(KS), z0(1), z0(1)
            x['cl'] = torch.zeros(KS, device=dev)  # state correlation across a link, honest estimate
            x['cm'] = torch.zeros(KS, device=dev)  # state correlation between a trial and its surroundings
            x['A'] = [torch.softmax(e, 2) for e in s.em[r]]
            if r == ref:
                for q, (n, k) in enumerate(blocks):
                    if x.get('em') is None or q < len(blocks) - 1:
                        x['A'][q] = torch.eye(k, device=dev).expand(n, k, k)

    def mean_state(s, x):
        return torch.cat([torch.bmm(A, x['z'][o:o + n * k].reshape(n, k, KS)).reshape(-1, KS) for A, (n, k), o in zip(x['A'], s.bl, s.off)])

    def uv(s, x):
        xb = s.mean_state(x)
        u, v = xb + s.g * x['bk'], xb + s.g * x['f']  # state up to s, state from s' on
        w = lambda y, m: y / (1 + s.g * m)
        u, v = w(u, x['wb']), w(v, x['wf'])
        return xb, u / u.std(0).clamp_min(1e-3), v / v.std(0).clamp_min(1e-3)

    def link_state(s, x, u, v, i):
        c = x['cl']
        d = 1 - c**2
        return s.wl * ((u[i] * (c / d)) @ v.T - .5 * ((u[i]**2) @ (c**2 / d))[:, None] - .5 * ((v**2) @ (c**2 / d)) - .5 * torch.log(d).sum())

    def step(s, damp=.5):
        N = s.N
        lam = torch.zeros(N, N, device=dev)
        UV = [s.uv(x) for x in s.R]
        for x, F, B, (xb, u, v) in zip(s.R, s.F, s.B, UV):
            for c in s.chunks:
                i = s.rows(c)
                lam[i] += torch.log(s.right(s.left(F, c, s.like(x, c)), B) + EPS)
                if float(x['cl'].abs().sum()) > 0:
                    lam[i] += s.link_state(x, u, v, i)
        lam.fill_diagonal_(-40)
        s.lam = lam
        bg = torch.tensor(float(np.log(s.Q0 + 1e-9)), device=dev)
        lv = torch.zeros(N, device=dev)
        for _ in range(12):
            lu = -torch.cat([torch.logaddexp(lse(lam[s.rows(c)] + lv, 1) - np.log(s.L), bg) for c in s.chunks])
            acc = bg.expand(N)
            for c in s.chunks:
                acc = torch.logaddexp(acc, lse(lam[s.rows(c)] + lu[s.rows(c)][:, None], 0) - np.log(s.L))
            lv = -acc
        s.lu, s.lv = lu, lv
        NF, NB = [], []
        s.honest = []
        for r, (x, F, B, (xb, u, v)) in enumerate(zip(s.R, s.F, s.B, UV)):
            I = [torch.full((n, k, k), s.Q0 + 1e-6, device=dev) for n, k in s.bl]
            O = [y.clone() for y in I]
            f, bk, wf, wb = (torch.zeros_like(x[k]) for k in ('f', 'bk', 'wf', 'wb'))
            num, mass = torch.zeros(KS, device=dev), 0.
            for c in s.chunks:
                i = s.rows(c)
                E = s.like(x, c)
                X = s.left(F, c, E)
                M = s.right(X, B)
                own = torch.log(M + EPS)
                if float(x['cl'].abs().sum()) > 0:
                    own = own + s.link_state(x, u, v, i)
                P = (lam[i] - own + lu[i][:, None] + lv - np.log(s.L)).exp()  # links as judged by the other recordings
                P = P / P.sum(1, keepdim=True).clamp_min(1.)
                Y = s.right(E, B)
                q, a, b = c
                k = s.bl[q][1]
                O[q][a:b] += torch.bmm(P.reshape(b - a, k, N), Y.reshape(b - a, k, N).transpose(1, 2))
                for q2, ((n, k2), o) in enumerate(zip(s.bl, s.off)):
                    p, y = P[:, o:o + n * k2], X[:, o:o + n * k2]
                    I[q2] += (p.T @ y)[None] if n == 1 else torch.einsum('cga,cgb->gab', p.reshape(len(p), n, k2), y.reshape(len(p), n, k2))
                num += (u[i] * (P @ v)).sum(0)
                mass += float(P.sum())
                f[i] = P @ (xb + s.g * x['f'])
                wf[i] = P @ (1 + s.g * x['wf'])
                bk += P.T @ (xb[i] + s.g * x['bk'][i])
                wb += P.T @ (1 + s.g * x['wb'][i])
            x['f'], x['bk'], x['wf'], x['wb'] = f, bk, wf, wb
            new = (num / mass).clamp(0, .97)
            x['cl'] = .5 * x['cl'] + .5 * new
            y = (f + bk) / (wf + wb + .5)  # state expected at each position from its surroundings
            y = y / y.std(0).clamp_min(1e-4)
            known = slice(0, s.off[-1] if x.get('em') is not None else N)
            c_ = torch.stack([(y[known, k] * xb[known, k]).mean() for k in range(KS)]).clamp(0, .95)
            x['cm'] = .5 * x['cm'] + .5 * c_
            if r == s.ref:
                s.honest = (y * x['z']).mean(0)
            cm = x['cm']
            d = 1 - cm**2
            fF, gB = [], []
            for q, ((n, k), o) in enumerate(zip(s.bl, s.off)):
                unknown = x.get('em') is not None and q == len(s.bl) - 1
                if r == s.ref and not unknown:
                    fF.append(F[q])
                    gB.append(B[q])
                    continue
                yy, zz = y[o:o + n * k].reshape(n, k, KS), x['z'][o:o + n * k].reshape(n, k, KS)
                e = s.prior[r][q] + s.wm * (torch.bmm(yy * (cm / d), zz.transpose(1, 2)) - .5 * ((zz**2) @ (cm**2 / d))[:, None])
                li, lo = torch.log(I[q]), torch.log(O[q])
                A = e + li + lo
                beta = torch.zeros_like(A[:, :1])
                for _ in range(20):
                    al = -lse(A + beta, 2)[:, :, None]
                    beta = -lse(A + al, 1)[:, None]
                mix = lambda new, old: torch.softmax((1 - damp) * torch.log_softmax(new, 2) + damp * torch.log(old + 1e-12), 2)
                fF.append(mix(e + li + beta, F[q]))
                gB.append(mix(e + lo + beta, B[q]))
                x['A'][q] = (1 - damp) * (A + al + beta).exp() + damp * x['A'][q]
                if unknown:
                    x['post'] = (A + al + beta).exp()[0]
            NF.append(fF)
            NB.append(gB)
        s.F, s.B = NF, NB

    def report(s, t0, it):
        p, j = s.links()
        back = int(((j[j] == torch.arange(s.N, device=dev)) & (p > .5)).sum())
        cert = np.mean([float((x['A'][0]**2).sum() / (s.bl[0][0] * s.bl[0][1])) for i, x in enumerate(s.R) if i != s.ref])
        print(f'it {it:2d} {time.time()-t0:4.0f}s links p>.5 {int((p>.5).sum())} p>.9 {int((p>.9).sum())} p>.99 {int((p>.99).sum())} | sum of best {float(p.sum()):.0f} | loops {back} | trial-to-position certainty {cert:.2f} | '
              f'state predicted by links of the other recordings, r = {s.honest[:5].cpu().numpy().round(2)}', flush=True)
        return p, j


if __name__ == '__main__':
    from real import load
    tag, iters, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    names = sys.argv[4].split(',') if len(sys.argv) > 4 else [f'mice{m}_{j}' for m in (1, 2) for j in range(1, 5)]
    t = time.time()
    recs = []
    for n in names:
        x = load(tag, n)
        m, j = n.split('_')
        x['z'] = torch.as_tensor(np.load(OUT / f'tw{tag}_{n}.npz')['z'][x['order']][:, :KS]).to(dev)
        recs.append(x)
    S = StateSolver(recs, [(G, 4), (C1, 20)], extra=2748, ref=names.index('mice1_3'))
    for it in range(1, iters + 1):
        S.step(damp=.4)
        p, j = S.report(t, it)
        if it % 5 == 0 or it == iters:
            np.savez(OUT / f'st_{out}.npz', p=p.cpu().numpy(), j=j.cpu().numpy(), order=S.R[S.ref]['order'], names=names, A4=np.stack([x['A'][0].cpu().numpy() for x in S.R]), A20=np.stack([x['A'][1].cpu().numpy() for x in S.R]))
