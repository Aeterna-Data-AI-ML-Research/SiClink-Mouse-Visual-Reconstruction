"""EXP256: contrastive matching of trials to positions. Starts from the ridge/Gaussian solution, learns what a Gaussian misses.
Left tower: everything known about a position (neighbour trials, the character's usual response). Right tower: the trial itself."""
import numpy as np, torch
from torch import nn; from torch.nn import functional as F
from nce import dev
class Match(nn.Module):
    def __init__(s, Dc, Dt, Wc, d=256, h=768, p=.4, scale=.4):
        super().__init__(); s.c, s.t = nn.Linear(Dc, d), nn.Linear(Dt, d); u, e, v = torch.linalg.svd(Wc.cpu(), full_matrices=False); r = min(d, len(e))
        with torch.no_grad():
            for l in (s.c, s.t): l.weight.zero_(); l.bias.zero_()
            s.c.weight[:r] = (u[:, :r] * e[:r]).T * scale; s.t.weight[:r, :v.shape[1]] = v[:r]
        mk = lambda D: nn.Sequential(nn.Dropout(p), nn.Linear(D, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, d)); s.cm, s.tm = mk(Dc), mk(Dt); nn.init.zeros_(s.cm[-1].weight); nn.init.normal_(s.tm[-1].weight, std=.01); s.b = nn.Sequential(nn.Dropout(p), nn.Linear(Dc, 64), nn.GELU(), nn.Linear(64, 1)); s.k = nn.Parameter(torch.tensor(-.5 * scale)); s.dr = nn.Dropout(.2); s.register_buffer('Wc', Wc.clone())
    def pos(s, c): return s.c(s.dr(c)) + s.cm(c), s.k * ((c @ s.Wc)**2).sum(1) + s.b(c)[:, 0]
    def trial(s, t): return s.t(s.dr(t)) + s.tm(t)
def nats(S): n = len(S); k = torch.arange(n, device=S.device); return float((torch.log_softmax(S, 1)[k, k] + np.log(S.shape[1])).mean())
def train(XX, TT, rec, FF, f, Wc, steps=600, lr=4e-4, log=print, seed=0, **kw):
    """XX positions, TT trials (same rows match), rec: recording of each row, FF fold; fold f stays unseen"""
    torch.manual_seed(seed); g = np.random.default_rng(seed); net = Match(XX.shape[1], TT.shape[1], Wc, **kw).to(dev); opt = torch.optim.AdamW([dict(params=[p for n, p in net.named_parameters() if n in ('c.weight', 't.weight')], lr=lr * .25, weight_decay=.02), dict(params=[p for n, p in net.named_parameters() if n not in ('c.weight', 't.weight')], lr=lr, weight_decay=.1)]); sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr * .25, lr], total_steps=steps, pct_start=.1)
    R = rec.cpu().numpy(); ff = FF.cpu().numpy(); tr = [np.where((R == r) & (ff != f))[0] for r in range(4)]; te = [np.where((R == r) & (ff == f))[0][:2500] for r in range(4)]
    def ev():
        net.eval(); o = []
        with torch.no_grad():
            for q in te: q = torch.as_tensor(q, device=dev); c, b = net.pos(XX[q].float()); o.append(nats(net.trial(TT[q].float()) @ c.T + b))
        net.train(); return round(float(np.mean(o)), 3)
    H = [ev()]; y = None
    for k in range(steps):
        q = torch.as_tensor(g.choice(tr[k % 4], 2200, replace=False), device=dev); c, b = net.pos(XX[q].float()); S = net.trial(TT[q].float()) @ c.T + b; y = torch.arange(len(q), device=dev); loss = (F.cross_entropy(S, y) + F.cross_entropy(S.T, y)) / 2; opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sched.step()
        if (k + 1) % (steps // 4) == 0: H.append(ev())
    log(f'   matching network fold {f}: nats on unseen characters, start (Gaussian) {H[0]} -> {H[1:]} | training {np.log(2200) - loss.item():.2f}', flush=True); net.eval(); return net, H[-1]
