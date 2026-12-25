"""EXP260: Task 3 drawings with the best EXPECTED score. Where the decode is not sure which character it was, the drawing is adjusted by gradient ascent on the mean score against the likely characters
(differentiable form of the OCF: shifts, no rotation or warp; reported scores use the official scorer). Uses only the beliefs of the decode and the training images.
rehearsal: drawmix.py mouse decode [thr=.9] [K=16] [steps=30] [some=480] [temp=1] [mix=0]       hidden trials below thr, a random sample of them, by certainty
mix=1: starts from the average of the likely characters instead of the best single one (an exact match is a sharp peak, small steps never leave it)
real data: drawmix.py mouse decode real=OUT [thr=.9] ...                              writes draw_{OUT}_{mouse}.npz: rec, row (0..2747), images u1 of all trials below thr"""
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(H / 'exp252_neuroclip_t3'), str(H / 'exp256_order_v2'), str(H / 'exp260_task4')]


def main():
    os.chdir(H / 'exp256_order_v2')
    import torch
    from torch.nn import functional as F
    from imgs import OUT, X2, G, hidden
    from ocf_table import pix
    from score_actions import cpu_images
    from ocfdiff import PAD, SH, fields, filt, unit
    m, name = sys.argv[1:3]
    arg = dict(a.split('=') for a in sys.argv[3:])
    thr, K, steps, some, temp, real = float(arg.get('thr', .9)), int(arg.get('K', 16)), int(arg.get('steps', 30)), int(arg.get('some', 480)), float(arg.get('temp', 1)), arg.get('real', '')
    mix = int(arg.get('mix', 0))
    dev, t0 = 'cuda' if torch.cuda.is_available() else 'mps', time.time()
    U = np.load(X2 / 'table2.npy').astype('f4')
    img = (np.asarray(pix) > .5).astype('f4').reshape(G, 64, 64) if np.asarray(pix).max() <= 1 else (np.asarray(pix) >= 128).astype('f4').reshape(G, 64, 64)
    Q, rec, row, T = [], [], [], []
    for j in range(1, 5):
        q = np.load(OUT / f'ctx_{name}_{m}_{j}.npy').astype('f4')
        q = q[:G] if real else q[G:]
        Q.append(q / q.sum(1, keepdims=True))
        rec.append(np.full(len(q), j))
        row.append(np.arange(len(q)))
        if not real:
            T.append(hidden(m, j))
    Q, rec, row = np.concatenate(Q), np.concatenate(rec), np.concatenate(row)
    top = Q.max(1)
    pick = np.flatnonzero(top < thr)
    print(f'{m} {name}: {len(pick)} of {len(Q)} trials below {thr}', flush=True)
    if not real:
        T = np.concatenate(T)
        pick = np.sort(np.random.default_rng(0).choice(pick, min(some, len(pick)), replace=False))
    q = Q[pick]
    first = np.where(top[pick] > .5, q.argmax(1), (q @ U.T).argmax(1))                     # the present rule: one character
    q = q**(1 / temp)
    k = np.argsort(-q, 1)[:, :K]
    p = np.take_along_axis(q, k, 1)
    p = torch.as_tensor(p / p.sum(1, keepdims=True), device=dev)
    tI = torch.as_tensor(img, device=dev)
    k = torch.as_tensor(k, device=dev)

    def targets(q_, y):
        """samples y [b * K] moved to the best place for q_, their fields for all small shifts: nothing here needs a gradient"""
        B, L = len(y), 64 + 2 * PAD
        z = F.pad(y, (PAD + 3,) * 4)
        u, v = unit(F.pad(q_, (PAD,) * 4)).repeat_interleave(K, 0), unit(z[:, 1:-1, 1:-1])
        s = torch.stack([(u - v[:, 2 - yy:2 - yy + L, 2 - x:2 - x + L]).abs().sum((-2, -1)) for yy, x in SH], -1).argmin(1)
        o = torch.tensor(SH, device=dev)[s]
        r = torch.arange(L + 2, device=dev)[None] + 2
        z = z[torch.arange(B, device=dev)[:, None, None], (r - o[:, :1])[:, :, None], (r - o[:, 1:])[:, None]]
        out = []
        for s in (1, 2, 4):
            h = fields(z, s)
            out.append((h, filt(h.square().sum(1), 2).clamp_min(0)))
        return out

    def score(q_, tg):
        """expected-score parts [b, K]"""
        a, L, num, den = F.pad(q_, (PAD,) * 4), 64 + 2 * PAD, 0., 0.
        for s, (h, b) in zip((1, 2, 4), tg):
            f = fields(a, s)
            e = filt(f.square().sum(1), 2).clamp_min(1e-12)
            f, e = f.repeat_interleave(K, 0), e.repeat_interleave(K, 0)
            c = torch.stack([(f * h[..., yy:yy + L, x:x + L]).sum(1) for yy in range(3) for x in range(3)], 1)
            d = torch.stack([b[..., yy:yy + L, x:x + L] for yy in range(3) for x in range(3)], 1)
            c = filt(c, 2).clamp_min(0)
            ag = (c.square() / (e[:, None] * d).clamp_min(1e-12)).amax(1).clamp_max(1)
            bb = b[:, 1:-1, 1:-1]
            sh = torch.minimum(e, bb) * ag
            num, den = num + sh.sum((-2, -1)), den + (e + bb - sh).sum((-2, -1))
        return (100 * num / den.clamp_min(1e-12)).view(len(q_), K)
    res, claim = [], []
    for a in range(0, len(pick), 24):
        s0 = tI[torch.as_tensor(first[a:a + 24], device=dev)]
        y, w = tI[k[a:a + 24]].view(-1, 64, 64), p[a:a + 24]
        s1 = (tI[k[a:a + 24]] * w[:, :, None, None]).sum(1) if mix else s0
        s1 = (s1 / s1.amax((1, 2), keepdim=True).clamp_min(.2)).clamp(0, 1)
        z = torch.logit(s1 * .94 + .03).requires_grad_(True)
        opt = torch.optim.Adam([z], lr=.15)
        with torch.no_grad():
            e0 = (score(s0, targets(s0, y)) * w).sum(1)
        for i in range(steps):
            if i % 10 == 0:
                with torch.no_grad():
                    tg = targets(torch.sigmoid(z), y)
            o = (score(torch.sigmoid(z), tg) * w).sum(1)
            opt.zero_grad(set_to_none=True)
            (-o.sum()).backward()
            opt.step()
            for g in opt.param_groups:
                g['lr'] = .15 * (1 - i / steps) + .02
        with torch.no_grad():
            x = torch.sigmoid(z)
            e1 = (score(x, targets(x, y)) * w).sum(1)
            x = torch.where((e1 > e0)[:, None, None], x, s0)                             # never worse than the single character by its own estimate
        res.append((x * 255).round().byte().cpu().numpy())
        claim.append(torch.stack([e0, torch.maximum(e0, e1)], 1).cpu().numpy())
        if a % 480 == 0:
            print(f'{a + len(s0)} drawings | {time.time() - t0:.0f}s', flush=True)
    res, claim = np.concatenate(res), np.concatenate(claim)
    if real:
        np.savez_compressed(OUT / f'draw_{real}_{m}.npz', rec=rec[pick], row=row[pick], images=res, first=first, claim=claim)
        print(f'saved draw_{real}_{m}.npz, claimed {claim.mean(0).round(2)} | {time.time() - t0:.0f}s')
        return
    t = T[pick]
    jobs = [((res[i::16] / 255.).astype('f4'), img[t[i::16]]) for i in range(16)] + [(img[first[i::16]], img[t[i::16]]) for i in range(16)]
    with mp.get_context('spawn').Pool(5) as pool:
        o = pool.map(cpu_images, jobs, chunksize=1)
    new, old = np.zeros(len(t)), np.zeros(len(t))
    for i in range(16):
        new[i::16], old[i::16] = o[i], o[16 + i]
    share = (top < thr).mean()
    for lo, hi in ((0, .1), (.1, .2), (.2, .35), (.35, .5), (.5, .7), (.7, thr), (0, thr)):
        s = (top[pick] >= lo) & (top[pick] < hi)
        if s.sum() > 4:
            d = (new - old)[s]
            print(f'{m} {name} {" ".join(sys.argv[3:])} certainty {lo:.2f}-{hi:.2f}, {s.sum()} trials: one character {old[s].mean():.2f}, best expected drawing {new[s].mean():.2f} ({d.mean():+.2f} +- {d.std() / len(d)**.5:.2f}); '
                  f'claimed {claim[s, 0].mean():.1f} -> {claim[s, 1].mean():.1f}', flush=True)
    print(f'for all hidden trials of {m}: {share * (new - old).mean():+.2f} | {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
