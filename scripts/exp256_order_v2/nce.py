"""EXP256: learned continuity score. Does activity B start where activity A ended?

Trained inside trials (contrastive): a trial is cut at a random moment, A = the 150 ms before the cut, B = the 40 ms after it, and
the network must pick the matching B among all trials of the same session. Across a real boundary the first 40 ms of a trial still
follow the previous character, so the same score applies there. Uses no labels. Held-out trials: every tenth.
"""
import sys, time, math; from pathlib import Path; import numpy as np, torch
from torch import nn; from torch.nn import functional as F
OUT = Path(__file__).resolve().parents[2] / 'runs/exp256_order_v2'; dev = 'mps'; MS = 30.
CA = (.4, 1.2, 2.5, 5, 10, 20, 40, 80); CB = (.4, 1.2, 2.5, 5, 10, 20)


class Rec:
    def __init__(s, m, j, cap=99.8):
        z = np.load(OUT / f'ev_{m}_{j}.npz'); E = int(np.percentile((z['t'] >= 0).sum(1), cap)); s.U = int(z['units']); s.n = len(z['t'])
        t = z['t'][:, :E].astype('f4'); t[t < 0] = np.nan; s.t = torch.as_tensor(t / MS).to(dev).half(); s.u = torch.as_tensor(z['u'][:, :E].astype('i4')).to(dev); s.label, s.kind = z['label'], z['kind']
        s.t = torch.as_tensor(t / MS).to(dev)      # float32: exact sample times


def bumps(tau, C, end):
    """raised cosines on a log axis; zero outside (0, end)"""
    x = torch.log(tau.clamp_min(1e-3) + .3); c = torch.log(torch.tensor(C, device=tau.device) + .3); w = (c[1:] - c[:-1]).mean()
    p = .5 + .5 * torch.cos(((x[..., None] - c) / w).clamp(-1, 1) * math.pi); p[..., -1] = torch.where(x > c[-1], 1., p[..., -1]); p[..., 0] = torch.where(x < c[0], 1., p[..., 0])
    return p * ((tau >= 0) & (tau < end))[..., None]


def feat(r, i, cut, side, C, end):
    t, u = r.t[i], r.u[i]; tau = (cut - t) if side == 'A' else (t - cut); tau = torch.nan_to_num(tau, nan=-1.)
    p = bumps(tau, C, end); b = len(i); x = torch.zeros(b * r.U, len(C), device=dev)
    x.index_add_(0, (torch.arange(b, device=dev)[:, None] * r.U + u).reshape(-1), p.reshape(-1, len(C))); x = torch.sqrt(x + .1).reshape(b, -1)
    return x


def z_(x): return (x - x.mean(0)) / (x.std(0) + .05)


class Tower(nn.Module):
    def __init__(s, i, d=256, h=768, p=.3):
        super().__init__(); s.l = nn.Linear(i, d); s.n = nn.Sequential(nn.Dropout(p), nn.Linear(i, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, d)); s.d = nn.Dropout(p); s.b = nn.Linear(i, 1)
    def forward(s, x): return s.l(s.d(x)) + s.n(x), s.b(x)[:, 0]


class Net(nn.Module):
    def __init__(s, U, d=256):
        super().__init__(); s.A, s.B = Tower(U * len(CA), d), Tower(U * len(CB), d); s.k = nn.Parameter(torch.tensor(-3.))
        for T in (s.A, s.B): nn.init.normal_(T.l.weight, std=.01); nn.init.zeros_(T.n[-1].weight)
    def forward(s, a, b): (x, p), (y, q) = s.A(a), s.B(b); return s.k.exp() * x @ y.T + p[:, None] * 0 + q[None] * 0


def nats(S):
    n = len(S); return float(((torch.log_softmax(S, 1).diagonal() + torch.log_softmax(S, 0).diagonal()) / 2).mean() + math.log(n))


if __name__ == '__main__':
    m, steps = sys.argv[1], int(sys.argv[2]); torch.manual_seed(0); g = np.random.default_rng(0); R = [Rec(m, j) for j in range(1, 5)]; net = Net(R[0].U).to(dev); B = 2048
    te = np.arange(0, R[0].n, 10); tr = np.setdiff1d(np.arange(R[0].n), te); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-3, steps, pct_start=.1); t0 = time.time()
    ix = lambda a: torch.as_tensor(a, device=dev)
    def ev():
        net.eval()
        with torch.no_grad(): o = [nats(net(z_(feat(r, ix(te), 210., 'A', CA, 150.)), z_(feat(r, ix(te), 210., 'B', CB, 40.)))) for r in R]
        net.train(); return np.round(o, 2)
    for k in range(steps):
        r = R[k % 4]; i = ix(g.choice(tr, B, replace=False)); c = float(g.uniform(155, 210)); S = net(z_(feat(r, i, c, 'A', CA, 150.)), z_(feat(r, i, c, 'B', CB, 40.)))
        y = torch.arange(B, device=dev); loss = (F.cross_entropy(S, y) + F.cross_entropy(S.T, y)) / 2; opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sched.step()
        if k % (steps // 6) == 0 or k == steps - 1: print(m, k, f'train nats {math.log(B)-loss.item():.2f} | held-out nats by session {ev()} | {time.time()-t0:.0f}s', flush=True)
    torch.save(net.state_dict(), OUT / f'nce_{m}.pt')
