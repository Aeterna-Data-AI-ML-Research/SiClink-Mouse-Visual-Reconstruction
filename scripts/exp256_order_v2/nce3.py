"""EXP256: continuity score, version 3. 90 ms window, trained only inside trials, no labels and no images, so it cannot memorise links.
usage: nce3.py mouse steps tag seed"""
import sys, time, math; import numpy as np, torch
from torch import nn; from torch.nn import functional as F
from nce import Rec, Tower, feat, z_, OUT, dev, nats, CA; from nce2 import C1, C2, tail, head


class Net3(nn.Module):
    def __init__(s, U, d=256, h=1024, p=.35):
        super().__init__(); s.A, s.B1, s.B2 = Tower(U * len(CA), d, h, p), Tower(U * len(C1), d, h, p), Tower(U * len(C2), d, h, p); s.k = nn.Parameter(torch.tensor(-3.))
        for T in (s.A, s.B1, s.B2): nn.init.normal_(T.l.weight, std=.01); nn.init.zeros_(T.n[-1].weight)
    def a(s, x): return s.k.exp() * s.A(x)[0]
    def b(s, x1, x2): return s.B1(x1)[0] + (s.B2(x2)[0] if x2 is not None else 0)


def make3(tag, recs):
    from links import sink
    for q in recs:
        p = OUT / f'tw{tag}_{q}.npz'; m, j = q.split('_')
        if p.exists(): continue
        r = Rec(m, int(j)); net = Net3(r.U).to(dev); net.load_state_dict(torch.load(OUT / f'nce3_{tag}_{m}.pt', map_location=dev)); net.eval(); ii = torch.arange(r.n, device=dev).split(2054)
        with torch.no_grad():
            f = lambda *w: z_(torch.cat([feat(r, i, *w) for i in ii])); x = f(250., 'A', CA, 150.); a = torch.cat([net.a(y) for y in x.split(2054)]); del x; x1, x2 = f(0., 'B', C1, 40.), f(40., 'B', C2, 50.); b = torch.cat([net.b(x1[i], x2[i]) for i in ii]); u, v = sink(a, b)
        np.savez(p, a=a.cpu().numpy(), b=b.cpu().numpy(), u=u.cpu().numpy(), v=v.cpu().numpy(), label=r.label, kind=r.kind)


if __name__ == '__main__':
    m, steps, tag, seed = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]); torch.manual_seed(seed); g = np.random.default_rng(seed); R = [Rec(m, j) for j in range(1, 5)]; net = Net3(R[0].U).to(dev); Bn = 2560; ix = lambda a: torch.as_tensor(a, device=dev); te = np.arange(0, R[0].n, 10); tr = np.setdiff1d(np.arange(R[0].n), te)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.1); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-3, steps, pct_start=.1); t0 = time.time(); y = torch.arange(Bn, device=dev)
    def ev():
        net.eval(); i = ix(te)
        with torch.no_grad(): o = [[nats(net.a(tail(r, i, c)) @ net.b(*head(r, i, c, two)).T) for c, two in ((160., False), (160., True), (210., False))] for r in R]
        net.train(); return np.round(np.mean(o, 0), 2)
    for k in range(steps):
        r = R[k % 4]; i = ix(g.choice(tr, Bn, replace=False)); two = k % 16 >= 4; c = float(g.uniform(145, 160) if two else g.uniform(160, 210)); S = net.a(tail(r, i, c)) @ net.b(*head(r, i, c, two)).T; loss = (F.cross_entropy(S, y) + F.cross_entropy(S.T, y)) / 2
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sched.step()
        if k % (steps // 4) == 0 or k == steps - 1: print(m, tag, k, f'held-out nats: cut 160 with 40 / 90 ms, cut 210 with 40 ms: {ev()} | {time.time()-t0:.0f}s', flush=True); torch.save(net.state_dict(), OUT / f'nce3_{tag}_{m}.part.pt')
    torch.save(net.state_dict(), OUT / f'nce3_{tag}_{m}.pt')
