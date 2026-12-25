"""EXP256: joint recovery of character -> next character links from all recordings (training trials only).

pi[g,h] = P(h directly follows g once). In each recording a link uses one of 4 x 4 trial pairs, unknown which. Every trial has one successor
and one predecessor; those that are test trials are background. usage: em.py tag iters rec,rec,... [held,held,...]
"""
import sys, time; import numpy as np, torch
from links import towers, sink, G; from nce import OUT, dev
Q0 = 1 - 10992 / 20540; ROW = 4 * (1 - Q0); ALL = [f'mice{m}_{j}' for m in (1, 2) for j in range(1, 5)]


def cache(r, tag='', net=None):
    p = OUT / f'tw{tag}_{r}.npz'
    if not p.exists():
        m, j = r.split('_'); q, a, b = towers(m, int(j), net); u, v = sink(a, b); np.savez(p, a=a.cpu().numpy().astype('f4'), b=b.cpu().numpy().astype('f4'), u=u.cpu().numpy(), v=v.cpu().numpy(), label=q.label, kind=q.kind)
    return p


class R4:
    """training trials of one recording, sorted by character"""
    def __init__(s, r, T=1., tag=''):
        z = np.load(cache(r, tag)); o = np.flatnonzero(z['kind'] == 0); o = o[np.argsort(z['label'][o], kind='stable')]; s.n = len(z['a']); a, b = (torch.as_tensor(z[k]).to(dev) for k in 'ab')
        u, v = (torch.as_tensor(z[k]).to(dev) for k in 'uv') if T == 1 else sink(a, b, T); o = torch.as_tensor(o).to(dev); s.a, s.b, s.u, s.v = T * a[o], b[o], u[o], v[o]
    def E(s, k):      # likelihood ratio against chance, for characters k
        i = torch.arange(4 * k[0], 4 * (k[-1] + 1), device=dev); L = s.a[i] @ s.b.T + s.u[i, None] + s.v + np.log(s.n); L[torch.arange(len(i)), i] = -20; return L.clamp(-15, 12).exp()


def evidence(r, pi, its=2, B=229):
    """log evidence of one recording for each link, given what the current pi says about competing links"""
    N = 4 * G; b = torch.ones(N, device=dev); S = torch.empty(G, G, device=dev); blocks = [range(g, min(g + B, G)) for g in range(0, G, B)]
    for it in range(its + 1):
        nb = torch.full((N,), Q0, device=dev)
        for k in blocks:
            E = r.E(k); w = E * pi[k[0]:k[-1] + 1].repeat_interleave(4, 0).repeat_interleave(4, 1) / 16 / b; aa = Q0 + w.sum(1, keepdim=True)
            f = w * b / aa; nb += f.sum(0)
            if it == its: S[k[0]:k[-1] + 1] = torch.log((E / (aa - w).clamp_min(.05) / (b - f).clamp_min(.05)).reshape(len(k), 4, G, 4).mean((1, 3)) + 1e-6)
        if it < its: b = nb
    return S


def norm(lo):
    lo = lo.clone().fill_diagonal_(-60); u = torch.zeros(G, 1, device=dev); v = torch.zeros(1, G, device=dev)
    for _ in range(25):
        p = torch.sigmoid(lo + u + v); u += .7 * torch.log(ROW / p.sum(1, keepdim=True)); p = torch.sigmoid(lo + u + v); v += .7 * torch.log(ROW / p.sum(0, keepdim=True))
    return torch.sigmoid(lo + u + v)


def run(R, n, base=np.log(ROW / G), log=print, damp=.0):
    pi = torch.full((G, G), ROW / G, device=dev); S0 = 0
    for it in range(n):
        S = sum(evidence(r, pi) for r in R); S = S if it == 0 else (1 - damp) * S + damp * S0; S0 = S; pi = norm(base + S)
        if log and (it % 3 == 2 or it == n - 1): log(f'  it {it+1}: links p>.5 {int((pi>.5).sum())}  p>.9 {int((pi>.9).sum())}  p>.99 {int((pi>.99).sum())} of ~{int(G*ROW)}; expected correct at p>.5 {float(pi[pi>.5].sum()):.0f}', flush=True)
    return pi, S0


if __name__ == '__main__':
    tag, n = sys.argv[1], int(sys.argv[2]); use = ALL if sys.argv[3] == 'all' else sys.argv[3].split(','); held = sys.argv[4].split(',') if len(sys.argv) > 4 else []; t = time.time()
    pi, S = run([R4(r) for r in use], n); np.save(OUT / f'pi_{tag}.npy', pi.cpu().numpy()); print(tag, use, f'{time.time()-t:.0f}s')
    if held:
        D = sum(evidence(R4(r), torch.full((G, G), ROW / G, device=dev)) for r in held); D.fill_diagonal_(0); g = torch.randperm(G, device=dev); print('held-out evidence (nats) from', held)
        for lo, hi in ((.99, 2), (.9, .99), (.5, .9), (.2, .5), (.05, .2)):
            i, j = torch.where((pi >= lo) & (pi < hi)); q = lambda x: f'{float(x.mean()):+.2f}'; rank = float((D[i] < D[i, j][:, None]).float().mean()) if len(i) else 0
            print(f'  p {lo:.2f}-{min(hi,1):.2f} n={len(i):5d} true direction {q(D[i,j])} | reversed {q(D[j,i])} | random partner {q(D[i,g[j]])} | percentile {100*rank:.1f}')
