"""EXP261: the drawing with the best EXPECTED score for a belief over known images (the loop of mbr.py, EXP260, as a module). No true image is used."""
import torch
from torch.nn import functional as F
from ocfdiff import PAD, SH, fields, filt, unit


L_ = 64 + 2 * PAD


class Best(torch.autograd.Function):
    """agreement at the best small shift; backward pass written out (the Gaussian filter is its own transpose)"""

    @staticmethod
    def forward(ctx, f, e, h, b, win, best):
        ctx.save_for_backward(f, e, h, b, win, best)
        return best

    @staticmethod
    def backward(ctx, g):
        f, e, h, b, win, best = ctx.saved_tensors
        g = torch.where(best > 1, 0., g)
        gf = torch.zeros_like(f)
        for w in range(9):
            yy, x = divmod(w, 3)
            bw = b[..., yy:yy + L_, x:x + L_]
            d = (e * bw).clamp_min(1e-12)
            m = (win == w) * g * 2 * (best * d).sqrt() / d               # d best / d c, c = sqrt(best * d)
            gf += torch.einsum('qkyx,qkcyx->qcyx', filt(m, 2), h[..., yy:yy + L_, x:x + L_])
        ge = -(g * best / e).sum(1, keepdim=True)
        return gf, ge, None, None, None, None


def targets(q, y):
    """samples y [b, k, 64, 64], each moved to its best place for the drawing q [b, 64, 64], and their fields: list over the scales of (h [b, k, 4, L + 2, L + 2], energy)"""
    with torch.no_grad():
        n_, k_ = y.shape[:2]
        z = F.pad(y.reshape(-1, 64, 64), (PAD + 3,) * 4)
        u, v = unit(F.pad(q, (PAD,) * 4)), unit(z[:, 1:-1, 1:-1]).view(n_, k_, L_ + 4, L_ + 4)
        k = torch.stack([(u[:, None] - v[..., 2 - yy:2 - yy + L_, 2 - x:2 - x + L_]).abs().sum((-2, -1)) for yy, x in SH], -1).view(n_ * k_, -1).argmin(1)
        o = torch.tensor(SH, device=q.device)[k]
        r = torch.arange(L_ + 2, device=q.device)[None] + 2
        z = z[torch.arange(len(z), device=q.device)[:, None, None], (r - o[:, :1])[:, :, None], (r - o[:, 1:])[:, None]]
        out = []
        for s in (1, 2, 4):
            h = fields(z, s).view(n_, k_, 4, L_ + 2, L_ + 2)
            out.append((h, filt(h.square().sum(2), 2).clamp_min(0)))
    return out


def targets_full(q, y, part=256):
    """as targets(), with the whole alignment of the official scorer: turned, shifted and bent towards the drawing (fullalign.py)"""
    import fullalign
    with torch.no_grad():
        n = max(1, part // len(q))
        z = torch.cat([fullalign.place(q, y[:, a:a + n])[0] for a in range(0, y.shape[1], n)], 1)
        f = [fields(F.pad(z.reshape(-1, 80, 80), ((L_ + 2 - 80) // 2,) * 4), s).view(*y.shape[:2], 4, L_ + 2, L_ + 2) for s in (1, 2, 4)]
        return [(h, filt(h.square().sum(2), 2).clamp_min(0)) for h in f]


def score(q, tg, i=None):
    """differentiable OCF of the drawings q [b, 64, 64] against their samples, [b, k]; i [b, n]: only these samples. The best of the 9 small shifts is found without a gradient (class Best)"""
    a1, num, den = F.pad(q, (PAD,) * 4), 0., 0.
    j = torch.arange(len(q), device=q.device)[:, None]
    for s, (h, b) in zip((1, 2, 4), tg):
        if i is not None:
            h, b = h[j, i], b[j, i]
        f = fields(a1, s)
        e = filt(f.square().sum(1), 2).clamp_min(1e-12)[:, None]
        with torch.no_grad():
            top = None
            for w_ in range(9):
                yy, x = divmod(w_, 3)
                c = filt(torch.einsum('qcyx,qkcyx->qkyx', f.detach(), h[..., yy:yy + L_, x:x + L_]), 2).clamp_min(0)
                g_ = c.square() / (e.detach() * b[..., yy:yy + L_, x:x + L_]).clamp_min(1e-12)
                if top is None:
                    top, win = g_, torch.zeros_like(g_, dtype=torch.int8)
                else:
                    t = g_ > top
                    top, win = torch.where(t, g_, top), torch.where(t, w_, win)
        ag = Best.apply(f, e, h, b, win, top)
        bb = b[..., 1:-1, 1:-1]
        sh = torch.minimum(e.expand_as(bb), bb) * ag.clamp_max(1)
        num, den = num + sh.sum((-2, -1)), den + (e + bb - sh).sum((-2, -1))
    return 100 * num / den.clamp_min(1e-12)


def improve(pr, bi, s0, steps=60, n=16, lr=.4, batch=24, say=None, full=0, fresh=20, anchor=0):
    """pr [b, images] belief, bi [images, 64, 64] 0/1, s0 [b, 64, 64] start -> drawings 0..1. Every fresh steps 64 new samples per row; each step uses n of them; full=1: alignment of the official scorer"""
    out = []
    for a in range(0, len(s0), batch):
        z = torch.logit(s0[a:a + batch].clamp(.03, .97)).clone().requires_grad_(True)
        opt = torch.optim.Adam([z], lr=lr)
        for i in range(steps):
            if i % fresh == 0:
                k = torch.multinomial(pr[a:a + batch], 64, replacement=True)
                y, q = bi[k].float().view(*k.shape, 64, 64), torch.sigmoid(z.detach())
                c = round(anchor * 64) if full else 0                    # these samples are only shifted: they hold the drawing in place (see mbr.py)
                tg = targets(q, y) if not full else targets_full(q, y) if not c else [tuple(torch.cat(x, 1) for x in zip(u, v)) for u, v in zip(targets(q, y[:, :c]), targets_full(q, y[:, c:]))]
            o = score(torch.sigmoid(z), tg, torch.rand(len(z), 64, device=z.device).argsort(1)[:, :n]).mean(1)
            opt.zero_grad(set_to_none=True)
            (-o.sum()).backward()
            opt.step()
            for h in opt.param_groups:
                h['lr'] = lr * (1 - i / steps) + .02
        out.append(torch.sigmoid(z).detach())
        if say:
            say(a + len(z))
    return torch.cat(out)
