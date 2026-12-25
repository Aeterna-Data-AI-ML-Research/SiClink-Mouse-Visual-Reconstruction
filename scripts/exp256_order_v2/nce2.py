"""EXP256: continuity score, version 2. Longer window (90 ms), character images as extra input, and training on recovered boundaries.

usage: nce2.py mouse steps out_tag [pi_file sessions_for_boundaries]   e.g. nce2.py mice1 1500 v2b pi_no4.npy 1,2,3
Score(i, j) = a_i . (b1_j + b2_j): a_i = end of trial i + image of its character, b1_j = first 40 ms of trial j,
b2_j = 40-90 ms of trial j minus what character j itself should evoke.
"""
import sys, time, math; import numpy as np, torch; from pathlib import Path
from torch import nn; from torch.nn import functional as F
from scipy.ndimage import gaussian_filter
from nce import Rec, Tower, feat, z_, OUT, dev, nats, CA
ROOT = Path(__file__).resolve().parents[3] / 'Untitled/data/official_dataset'; G = 2748
C1 = (.4, 1.2, 2.5, 5, 10, 20); C2 = (4, 12, 24, 40)


def glyph_feats():
    g = (np.load(ROOT / 'train/pictures.npz')['images'] >= 128).astype('f4'); x = np.concatenate([gaussian_filter(g, (0, s, s))[:, 2::4, 2::4].reshape(G, -1) for s in (1.5, 3)], 1); x = (x - x.mean(0)) / (x.std() + 1e-6); u, s, _ = np.linalg.svd(x, full_matrices=False)
    x = u[:, :160] * s[:160]; x = x / x.std(0) * np.sqrt(s[:160] / s[0]); return torch.as_tensor(np.r_[x, np.zeros((1, 160))].astype('f4')).to(dev)      # last row = unknown character


class Net2(nn.Module):
    def __init__(s, U, d=256):
        super().__init__(); s.A, s.B1, s.B2 = Tower(U * len(CA), d), Tower(U * len(C1), d), Tower(U * len(C2), d); s.k = nn.Parameter(torch.tensor(-3.)); mk = lambda: nn.Sequential(nn.Linear(160, 384), nn.GELU(), nn.Dropout(.2), nn.Linear(384, d)); s.gA, s.gB = mk(), mk(); s.cal = nn.Parameter(torch.zeros(2)); s.sh = nn.Parameter(torch.zeros(3, d))
        for T in (s.A, s.B1, s.B2): nn.init.normal_(T.l.weight, std=.01); nn.init.zeros_(T.n[-1].weight)
        for T in (s.gA, s.gB): nn.init.zeros_(T[-1].weight); nn.init.zeros_(T[-1].bias)
    def a(s, x, g): return s.k.exp() * (s.A(x)[0] + s.gA(g))
    def b(s, x1, x2, g, bound):      # g: image of character j, used only at real boundaries; bound: 0 inside trials, 1 at boundaries
        y = s.B1(x1)[0]
        if x2 is not None: y = y + s.B2(x2)[0] * (s.cal[1].exp() if bound else 1) + (s.gB(g) if bound else 0)
        return y * (s.cal[0].exp() if bound else 1)


def tail(r, i, cut): return z_(feat(r, i, cut, 'A', CA, 150.))
def head(r, i, cut, two=True): return z_(feat(r, i, cut, 'B', C1, 40.)), (z_(feat(r, i, cut + 40, 'B', C2, 50.)) if two else None)


def towers2(m, j, net, gf, C=2054):
    r = Rec(m, j); gi = torch.as_tensor(np.where(r.kind == 0, r.label, G), device=dev); net.eval()
    with torch.no_grad():
        ii = torch.arange(r.n, device=dev).split(C); A = z_(torch.cat([feat(r, i, 250., 'A', CA, 150.) for i in ii])); a = torch.cat([net.a(A[i], gf[gi[i]]) for i in ii]); del A
        B1 = z_(torch.cat([feat(r, i, 0., 'B', C1, 40.) for i in ii])); B2 = z_(torch.cat([feat(r, i, 40., 'B', C2, 50.) for i in ii])); b = torch.cat([net.b(B1[i], B2[i], gf[gi[i]], 1) for i in ii])
    return r, a, b


def pairs(R, j, pi, thr=.8):
    """confident trial pairs of one session: the link is likely and one of its 4 x 4 trial pairs stands out"""
    from em import R4; q = R4(f'{R}_{j}', tag=PTAG); z = np.load(OUT / f'tw{PTAG}_{R}_{j}.npz'); o = np.flatnonzero(z['kind'] == 0); o = o[np.argsort(z['label'][o], kind='stable')]; out = []
    P = torch.as_tensor(pi).to(dev)
    for k in range(0, G, 229):
        g, h = torch.where(P[k:k + 229] > .5); E = q.E(range(k, min(k + 229, G))).reshape(-1, 4, G, 4)[g, :, h, :].reshape(len(g), 16); w = E / (E.sum(1, keepdim=True) + 16 * (1 / P[k:k + 229][g, h] - 1)[:, None]); s, c = w.max(1); ok = s > thr
        out.append(torch.stack([(4 * (g + k) + c // 4)[ok].float(), (4 * h + c % 4)[ok].float(), s[ok]]).cpu().numpy())
    x = np.concatenate(out, 1); return o[x[0].astype(int)], o[x[1].astype(int)], x[2]


if __name__ == '__main__':
    m, steps, tag = sys.argv[1], int(sys.argv[2]), sys.argv[3]; PTAG = sys.argv[6] if len(sys.argv) > 6 else ''; torch.manual_seed(1); g = np.random.default_rng(1); R = [Rec(m, j) for j in range(1, 5)]; gf = glyph_feats(); net = Net2(R[0].U).to(dev); Bn = 2048; ix = lambda a: torch.as_tensor(a, device=dev)
    GI = [ix(np.where(r.kind == 0, r.label, G)) for r in R]; te = np.arange(0, R[0].n, 10); tr = np.setdiff1d(np.arange(R[0].n), te); prs = {}
    if len(sys.argv) > 4:
        pi = np.load(OUT / sys.argv[4]); prs = {int(j) - 1: pairs(m, int(j), pi) for j in sys.argv[5].split(',')}; print(m, 'boundary pairs per session', {j + 1: len(p[0]) for j, p in prs.items()}, flush=True)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-3, steps, pct_start=.1); t0 = time.time()
    def ce(S, n): y = torch.arange(n, device=dev); return (F.cross_entropy(S[:n], y) + F.cross_entropy(S.T[:n], y)) / 2
    def ev():
        net.eval(); i = ix(te)
        with torch.no_grad(): o = [[nats(net.a(tail(r, i, c), gf[GI[k][i]]) @ net.b(*head(r, i, c, two), None, 0).T) for c, two in ((160., False), (160., True), (210., False))] for k, r in enumerate(R)]
        net.train(); return np.round(np.mean(o, 0), 2)
    for k in range(steps):
        q = k % 4; r = R[q]
        if q in prs and k % 8 >= 4 and k > steps // 5:      # real boundaries: known pairs plus random trials as distractors
            p = prs[q]; n = min(700, len(p[0])); c = g.choice(len(p[0]), n, replace=False); i, j = (np.r_[p[a][c], g.choice(r.n, 1000, replace=False)] for a in (0, 1)); i, j = ix(i), ix(j)
            S = net.a(tail(r, i, 250.), gf[GI[q][i]]) @ net.b(*head(r, j, 0.), gf[GI[q][j]], 1).T; S = S.masked_fill((i[:, None] == j[None]), -1e4); loss = ce(S, n)
        else:
            i = ix(g.choice(tr, Bn, replace=False)); two = k % 3 > 0; c = float(g.uniform(140, 160) if two else g.uniform(160, 210)); S = net.a(tail(r, i, c), gf[GI[q][i]]) @ net.b(*head(r, i, c, two), None, 0).T; loss = ce(S, Bn)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sched.step()
        if k % (steps // 4) == 0 or k == steps - 1: print(m, tag, k, f'held-out nats: cut 160 with 40 ms / 90 ms, cut 210 with 40 ms: {ev()} | scale {net.cal.exp().tolist()} | {time.time()-t0:.0f}s', flush=True)
    torch.save(net.state_dict(), OUT / f'nce2_{tag}_{m}.pt')
