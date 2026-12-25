"""EXP256: link recovery over all trials with a known character: training (2,748 x 4) and Task 1 (340 x 20, our own labels).

usage: tok.py score_tag out_tag iters use_sessions [held_sessions]
"""
import sys, time; import numpy as np, torch
from nce import OUT, dev
G, C1, K, L = 2748, 340, 3088, 20540; SELF = OUT.parent / 'exp254_t1_cross_session'


def tokens(m, j, label, kind):
    """character id of every trial: training label, or 2748 + Task 1 character, or -1 for Task 3"""
    q = np.load(SELF / f'self_{m}.npz')['labels'][j - 1]; t = np.full(len(label), -1); t[kind == 0] = label[kind == 0]; t[kind == 1] = G + q[label[kind == 1]]; return t


class RT:
    def __init__(s, r, tag):
        m, j = r.split('_'); z = np.load(OUT / f'tw{tag}_{r}.npz'); t = tokens(m, int(j), z['label'], z['kind']); o = np.argsort(np.where(t < 0, 9999, t), kind='stable')[:(t >= 0).sum()]; s.o = o; s.tk = torch.as_tensor(t[o]).to(dev); i = torch.as_tensor(o).to(dev)
        s.a, s.b, s.u, s.v = (torch.as_tensor(z[k]).to(dev)[i] for k in 'abuv'); s.N = len(o); s.start = np.searchsorted(t[o], np.arange(K + 1))
    def E(s, lo, hi):      # likelihood ratios for the trials of characters lo..hi-1
        i = torch.arange(int(s.start[lo]), int(s.start[hi]), device=dev); M = s.a[i] @ s.b.T + s.u[i, None] + s.v + np.log(L); M[torch.arange(len(i)), i] = -20; return i, M.clamp(-15, 12).exp()


size = torch.tensor([4.] * G + [20.] * C1, device=dev); Q0 = 1 - float(size.sum()) / L; BASE = torch.log(size[:, None] * size[None] / L)
BL = [(g, min(g + 206, G)) for g in range(0, G, 206)] + [(g, min(g + 40, K)) for g in range(G, K, 40)]


def evidence(r, pi, its=2):
    b = torch.ones(r.N, device=dev); S = torch.empty(K, K, device=dev); pn = pi / size[:, None] / size[None]
    for it in range(its + 1):
        nb = torch.full((r.N,), Q0, device=dev)
        for lo, hi in BL:
            i, E = r.E(lo, hi); w = E * pn[r.tk[i]][:, r.tk] / b; aa = Q0 + w.sum(1, keepdim=True); f = w * b / aa; nb += f.sum(0)
            if it == its:
                X = E / (aa - w).clamp_min(.05) / (b - f).clamp_min(.05); X = torch.zeros(len(i), K, device=dev).index_add_(1, r.tk, X); S[lo:hi] = torch.zeros(hi - lo, K, device=dev).index_add_(0, r.tk[i] - lo, X) / size[lo:hi, None] / size
        if it < its: b = nb
    return torch.log(S + 1e-6)


def norm(lo):
    lo = lo.clone().fill_diagonal_(-60); t = size * (1 - Q0); u = torch.zeros(K, 1, device=dev); v = torch.zeros(1, K, device=dev)
    for _ in range(25): u += .7 * torch.log(t[:, None] / torch.sigmoid(lo + u + v).sum(1, keepdim=True)); v += .7 * torch.log(t[None] / torch.sigmoid(lo + u + v).sum(0, keepdim=True))
    return torch.sigmoid(lo + u + v)


def show(pi, it):
    o = []
    for nm, a, b in (('train>train', slice(0, G), slice(0, G)), ('T1 involved', None, None)):
        x = pi[a, b] if a else torch.cat([pi[G:].reshape(-1), pi[:G, G:].reshape(-1)]); o.append(f'{nm} p>.5 {int((x>.5).sum())} p>.9 {int((x>.9).sum())} p>.99 {int((x>.99).sum())}')
    print(f'  it {it}: ' + ' | '.join(o) + f' | expected correct at p>.5 {float(pi[pi>.5].sum()):.0f} of ~{int(17792**2/L)}', flush=True)


def held(pi, D, name):
    g = torch.randperm(G, device=dev); print(name)
    for nm, sel in (('train>train', lambda i, j: (i < G) & (j < G)), ('T1 involved', lambda i, j: (i >= G) | (j >= G))):
        for lo, hi in ((.99, 2), (.9, .99), (.5, .9), (.2, .5)):
            i, j = torch.where((pi >= lo) & (pi < hi)); ok = sel(i, j); i, j = i[ok], j[ok]
            if len(i): print(f'  {nm} p {lo:.2f}-{min(hi,1):.2f} n={len(i):5d} true direction {float(D[i,j].mean()):+.2f} | reversed {float(D[j,i].mean()):+.2f} | percentile {100*float((D[i] < D[i,j][:,None]).float().mean()):.1f}', flush=True)


if __name__ == '__main__':
    from round import make
    tag, out, n, use, hd = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(','), sys.argv[5].split(',') if len(sys.argv) > 5 else []; rec = lambda js: [f'mice{m}_{j}' for m in (1, 2) for j in js]; t = time.time(); make(tag, rec(use + hd)); R = [RT(r, tag) for r in rec(use)]; pi = BASE.exp()
    for it in range(1, n + 1):
        S = sum(evidence(r, pi) for r in R); pi = norm(BASE + S)
        if it in (1, 3, n): show(pi, it)
    np.save(OUT / f'tpi_{out}.npy', pi.cpu().numpy()); print(f'{time.time()-t:.0f}s')
    if hd: del R; held(pi, sum(evidence(RT(r, tag), BASE.exp()) for r in rec(hd)).fill_diagonal_(0), f'held-out sessions {hd}')
