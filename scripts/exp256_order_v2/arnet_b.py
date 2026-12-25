"""Copy of arnet.py for scoring again with better passes and better-known neighbours (load=1 from=TAG prom=DECODE fill=THRESHOLD).
EXP258: a trial is scored by how well its spikes are predicted from the gap it is put in.

A recurrent network predicts the spike counts of every unit in steps of 10 ms, from: the trial itself up to that moment, the two trials before the gap, the trial after it,
slow activity on both sides, the usual response to the gap's character and to the character before it. Poisson likelihood. It learns from trials whose place is known.
Trials with a hidden label (and Task 3 trials) are never used in training, in the character means or as neighbours.

The score of a trial is comparable between gaps without further normalisation, because the trial is the same and only the conditions change.

usage: arnet.py mouse decode chain tag [hide=.2] [epochs=10] [h=320] [seed=0] [top=64]
  writes arnet_{tag}_{mouse}.npz: log likelihood of the hidden (or, with hide=0, Task 3) trials for their likeliest characters under the decode `decode`
  gaps=NAME scores the gaps listed in gaps_NAME_* (ctxdec7.py gaps=1) instead, and writes argap_{tag}_{mouse}.npz; load=1 takes the trained network of this tag
  ft=STEPS from=TAG neg=NAME: starts from network TAG and learns to tell the right gap from the most convincing wrong ones (ctxdec7.py neg=1)
  s5=SUFFIX: file with the solved Task 2 session (default: the one of the rehearsal)
  rev=1: time runs backwards. The network starts from the two trials after the gap and ends at the trial before it
  fill=.5: unknown trials that ctxdec7 placed with at least this probability serve as neighbours too (never in the slow averages or the character means)"""
import math
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from nce import OUT, dev
from passchain import G, P
from groups2 import walks, NS
from bnet2 import places

B, S5 = 25, {'mice1': '', 'mice2': '_n2'}
RANGES = ((2, 4), (5, 12), (13, 40))


class Rec5:
    def __init__(s, m, j, post, hide, W, rev=False, s5=None):
        e = np.load(OUT / f'ev_{m}_{j}.npz')
        t, u, lab, kind, s.U = e['t'], e['u'], e['label'], e['kind'], int(e['units'])
        i = np.where(kind == (0 if j < 5 else 3))[0]
        s.full = np.r_[i[np.argsort(lab[i], kind='stable')], np.where(kind == 2)[0]]
        t, u = t[s.full], u[s.full]
        n = len(t)
        r, c = np.where(t >= 0)
        k = (r.astype(np.int64) * B + np.minimum(t[r, c] // 300, B - 1)) * s.U + u[r, c]
        s.X = torch.as_tensor(np.bincount(k, minlength=n * B * s.U).reshape(n, B, s.U).astype('u1'), device=dev)
        if rev:
            s.X = s.X.flip(1)
        s.hid = np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[:int(hide * G)]) if j < 5 else np.zeros(0, int)
        if j == 5:
            at = places(m, 5, '', s5=S5[m] if s5 is None else s5).reshape(-1)
        else:
            post = post.copy()
            post[s.hid, 3] = 0
            f, k = post.max(1), post.argmax(1)
            at = np.where(f > .6, 4 * np.arange(G)[:, None] + k, -1).T.reshape(-1)
            s.open_ = (1 - post.sum(1)).clip(0, 1)       # [character, pass]
        s.at = torch.as_tensor(at, device=dev)
        x = s.X.float().sqrt()
        s.mu, s.sd = x.mean(0), x.std((0, 1)).clamp_min(.05)   # mean by bin and unit
        s.Z = ((x - s.mu) / s.sd).clamp(-4, 6).half()
        rate = s.X.float().mean(0)
        s.base = torch.log(.97 * rate + .03 * rate.mean(0) + 1e-3)
        tot = s.X.float().sum(1).sqrt()
        tot = ((tot - tot.mean(0)) / tot.std(0).clamp_min(.05))
        ok = (s.at >= 0).float()
        v = tot[s.at.clamp_min(0)] * ok[:, None]
        o = []
        for d in (0, 1):
            for lo, hi in RANGES:
                a, w = torch.zeros(NS, s.U, device=dev), torch.zeros(NS, device=dev)
                for q in range(lo, hi + 1):
                    k = W[d][q]
                    g = (k >= 0)
                    a += v[k.clamp_min(0)] * g[:, None]
                    w += ok[k.clamp_min(0)] * g
                o.append(a / (w[:, None] + 1))
        s.slow = torch.cat(o, 1).half()


class AR(nn.Module):
    def __init__(s, U, h=320, e=96, p=.25):
        super().__init__()
        s.U, s.h = U, h
        s.iL, s.iR, s.iX = (nn.Linear(U, e) for _ in range(3))
        s.iT, s.iP = nn.Linear(U, e), nn.Linear(U, e)
        s.gL, s.gR = nn.GRU(e, h, batch_first=True), nn.GRU(e, h // 2, batch_first=True)
        s.slow = nn.Sequential(nn.Dropout(p), nn.Linear(6 * U + 3, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, 128))
        s.h0 = nn.Linear(h + 128 + h // 2, h)
        s.bin = nn.Parameter(torch.randn(B, 16) * .1)
        s.gX = nn.GRU(3 * e + 16 + 128, h, batch_first=True)
        s.out = nn.Linear(h, U)
        s.rt = nn.Linear(h // 2, 64)
        s.late = nn.Sequential(nn.Linear(h + 64 + 128 + 16, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, U))
        s.skT, s.skP = nn.Parameter(torch.full((U,), .3)), nn.Parameter(torch.full((U,), .1))
        s.lin = nn.Linear(6 * U, U, bias=False)
        nn.init.zeros_(s.out.weight), nn.init.zeros_(s.out.bias), nn.init.zeros_(s.late[-1].weight), nn.init.zeros_(s.late[-1].bias), nn.init.zeros_(s.lin.weight)
        s.dr = nn.Dropout(p)

    def gap(s, L, R, slow, T, Q, fl):
        """everything that depends on the gap only. L [b, 2B, U], R [b, B, U], T, Q [b, B, U], fl [b, 3] which neighbours are there"""
        hL = s.gL(s.dr(s.iL(L)))[1][0] * fl[:, :1]
        hR = s.gR(s.dr(s.iR(R.flip(1))))[1][0] * fl[:, 2:]
        c = s.slow(torch.cat([slow, fl], 1))
        return dict(h0=torch.tanh(s.h0(torch.cat([hL, c, hR], 1))), c=c, r=s.rt(hR), t=s.iT(T), q=s.iP(Q), sk=T * s.skT + Q * s.skP + s.lin(slow)[:, None], last=L[:, -1])

    def forward(s, g, X, last=None):
        """log rate relative to the unit's usual rate in that bin; X [b, B, U] the trial itself"""
        b = len(X)
        x = torch.cat([(g['last'] if last is None else last)[:, None], X[:, :-1]], 1)
        e = lambda v: v[:, None].expand(-1, B, -1)
        n = s.bin[None].expand(b, -1, -1)
        h = s.gX(torch.cat([s.dr(s.iX(x)), g['t'], g['q'], n, e(g['c'])], 2), g['h0'][None].contiguous())[0]
        return (s.out(h) + s.late(torch.cat([h, e(g['r']), e(g['c']), n], 2)) + g['sk']).clamp(-5, 4)


def main():
    m, name, chain, tag = sys.argv[1:5]
    opt = dict(hide=.2, epochs=10, h=320, seed=0, top=64, lr=2e-3, bs=512, p=.25, gaps='', load=0, fill=0, wd=.02, e=96, ft=0, rev=0, s5=None, neg='', k=24, ftbs=96, ftlr=3e-4, gen=.02, prom='')
    opt['from'] = ''
    opt['from'] = ''
    opt.update(q.split('=') for q in sys.argv[5:])
    torch.manual_seed(int(opt['seed']))
    t0 = time.time()
    say = lambda *a: print(*a, f'| {time.time()-t0:.0f}s', flush=True)
    J = np.load(OUT / f'joint_{chain}.npz')
    nx = torch.as_tensor(np.where(J['p'] > .5, J['j'], -1), device=dev)
    pv = torch.full_like(nx, -1)
    for p in range(P):
        g = torch.where(nx[p] >= 0)[0]
        pv[p, nx[p, g]] = g
    W = walks(nx, pv, 40)
    ps = np.load(OUT / f'passes_{name}_{m}.npz')
    X = [Rec5(m, j, ps[f'post{j}'] if j < 5 else None, float(opt['hide']), W, int(opt['rev']), opt['s5']) for j in range(1, 6)]
    Wn = (W[1], W[0]) if int(opt['rev']) else W  # who comes first for the network
    U = X[0].U
    for x, j in zip(X, range(1, 6)):
        x.nb = x.at.clone()
        if float(opt['fill']) and j < 5:
            z = np.load(OUT / f"gaps_{opt['prom'] or opt['gaps']}_{m}_{j}.npz")
            pool = np.r_[4 * G + np.arange(G), 4 * x.hid + 3]
            r, c = np.where(z['p'] >= float(opt['fill']))
            q = np.argsort(-z['p'][r, c], kind='stable')      # the likeliest trial of a gap
            r, c = r[q], c[q]
            g_, i_ = np.unique(z['gap'][r, c].astype(int), return_index=True)
            at_, t_ = torch.as_tensor(g_, device=dev), torch.as_tensor(pool[r[i_]], device=dev)
            ok = x.at[at_] < 0
            x.nb[at_[ok]] = t_[ok]
    # sums for the character means and for what follows a character
    TS, TN = torch.zeros(G, B, U, device=dev), torch.zeros(G, device=dev)
    for x in X:
        k = torch.where(x.at >= 0)[0]
        TS.index_add_(0, k % G, x.Z[x.at[k]].float())
        TN.index_add_(0, k % G, torch.ones(len(k), device=dev))
    mean = TS / TN.clamp_min(1)[:, None, None]
    QS, QN = torch.zeros(G, B, U, device=dev), torch.zeros(G, device=dev)
    for x in X:
        k = torch.where((x.at >= 0) & (W[0][1] >= 0))[0]
        for q in k.split(4096):
            QS.index_add_(0, W[0][1][q] % G, x.Z[x.at[q]].float() - mean[q % G])
        QN.index_add_(0, W[0][1][k] % G, torch.ones(len(k), device=dev))
    ker = torch.exp(-.5 * (torch.arange(-3, 4, device=dev) / 1.) ** 2)
    ker = (ker / ker.sum())[None, None]

    def smooth(T):
        b = T.shape[0]
        return F.conv1d(F.pad(T.transpose(1, 2).reshape(b * U, 1, B), (3, 3), mode='replicate'), ker).reshape(b, U, B).transpose(1, 2)

    def conditions(x, pos, own=None, nb=True):
        """inputs of the gap; own: rows of the judged trials when they are part of the means"""
        L1, L2, R1 = Wn[0][1][pos], Wn[0][2][pos], Wn[1][1][pos]
        C1 = W[0][1][pos]  # the character shown before, whatever the direction
        who = x.nb if nb else x.at
        row = lambda q: torch.where(q >= 0, who[q.clamp_min(0)], torch.full_like(q, -1))
        r1, r2, r3 = row(L1), row(L2), row(R1)
        fl = torch.stack([r1 >= 0, r2 >= 0, r3 >= 0], 1).float()
        z = lambda r: x.Z[r.clamp_min(0)].float() * (r >= 0)[:, None, None]
        g, pc = pos % G, C1.clamp_min(0) % G
        T, n, Q, nq = TS[g], TN[g], QS[pc], QN[pc]
        if own is not None:
            zo = x.Z[own].float()
            T, n = T - zo, n - 1
            Q, nq = Q - (zo - mean[g]) * (C1 >= 0)[:, None, None], nq - (C1 >= 0).float()
        T = smooth(T / (n + 3)[:, None, None])
        Q = smooth(Q / (nq + 8).clamp_min(1)[:, None, None]) * (C1 >= 0)[:, None, None]
        return torch.cat([z(r2), z(r1)], 1), z(r3), x.slow[pos].float(), T, Q, fl

    net = AR(U, int(opt['h']), int(opt['e']), p=float(opt['p'])).to(dev)
    say(m, 'units', U, 'parameters', sum(q.numel() for q in net.parameters()), 'known trials', [int((x.at >= 0).sum()) for x in X], 'neighbours filled in', [int((x.nb != x.at).sum()) for x in X])
    data = torch.cat([torch.stack([torch.full((int((x.at >= 0).sum()),), i, device=dev), torch.where(x.at >= 0)[0]]) for i, x in enumerate(X)], 1)
    rng = torch.Generator().manual_seed(1)
    pm = torch.randperm(data.shape[1], generator=rng)
    val, tr = data[:, pm[:1500].to(dev)], data[:, pm[1500:].to(dev)]

    def nll(q, train):
        """Poisson loss per trial, relative to the unit's usual rate in that bin (negative: better than that)"""
        tot, cnt = 0., 0
        for i, x in enumerate(X):
            pos = q[1, q[0] == i]
            if not len(pos):
                continue
            own = x.at[pos]
            L, R, sl, T, Q, fl = conditions(x, pos, own)
            if train:
                keep = (torch.rand(len(pos), 3, device=dev) > torch.tensor([.12, .12, .15], device=dev)).float()
                keep[:, 1] *= keep[:, 0]
                fl = fl * keep
                L = torch.cat([L[:, :B] * fl[:, 1, None, None], L[:, B:] * fl[:, 0, None, None]], 1)
                R = R * fl[:, 2, None, None]
            y = x.X[own].float()
            o = net(net.gap(L, R, sl, T, Q, fl), x.Z[own].float())
            base = x.base.exp()
            tot = tot + (base * (o.exp() - 1) - y * o).sum()
            cnt += len(pos)
        return tot / cnt
    steps = 0 if int(opt['load']) or int(opt['ft']) else int(opt['epochs']) * (tr.shape[1] // int(opt['bs']))
    o = torch.optim.AdamW(net.parameters(), lr=float(opt['lr']), weight_decay=float(opt['wd']))
    sch = torch.optim.lr_scheduler.OneCycleLR(o, float(opt['lr']), total_steps=max(steps, 10) + 1, pct_start=.15)
    run = []
    for st in range(steps):
        if st % (tr.shape[1] // int(opt['bs'])) == 0:
            tr = tr[:, torch.randperm(tr.shape[1], generator=rng).to(dev)]
        k = st % (tr.shape[1] // int(opt['bs']))
        l = nll(tr[:, k * int(opt['bs']):(k + 1) * int(opt['bs'])], True)
        o.zero_grad()
        (l / 100).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        o.step()
        sch.step()
        run.append(l.detach())
        if st in (5, 60) or (st + 1) % max(1, steps // 6) == 0:
            net.eval()
            with torch.no_grad():
                v = torch.stack([nll(q, False) for q in val.split(500, 1)]).mean()
            net.train()
            say(f'step {st+1}/{steps}: gain over the usual rates, nats per trial: training {-float(torch.stack(run[-50:]).mean()):.2f}, unseen trials {-float(v):.2f}')
    net.eval()
    if int(opt['ft']):
        net.load_state_dict(torch.load(OUT / f"arnet_{opt['from']}_{m}.pt", map_location=dev))
        NG = [{a: torch.as_tensor(b, device=dev) for a, b in np.load(OUT / f"neg_{opt['neg']}_{m}_{j}.npz").items()} for j in range(1, 5)]
        held = [torch.as_tensor(np.random.default_rng(5).permutation(len(q['t']))[:300], device=dev) for q in NG]
        rest = [torch.as_tensor(np.random.default_rng(5).permutation(len(q['t']))[300:], device=dev) for q in NG]
        ab = nn.Parameter(torch.tensor([1., math.log(.15)], device=dev))
        nt, k_, bs = int(opt['ft']), int(opt['k']), int(opt['ftbs'])
        o = torch.optim.AdamW([dict(params=net.parameters()), dict(params=[ab], lr=3e-3, weight_decay=0.)], lr=float(opt['ftlr']), weight_decay=float(opt['wd']))
        sch = torch.optim.lr_scheduler.OneCycleLR(o, [float(opt['ftlr']), 3e-3], total_steps=nt + 1, pct_start=.1)

        def choose(i, q, train):
            """loss of picking the right gap; also how often it is picked, with and without the network"""
            x, z = X[i], NG[i]
            t, true = z['t'][q].long(), z['pos'][q].long()
            c = torch.rand(len(q), 96, device=dev).argsort(1)[:, :k_] if train else torch.arange(k_, device=dev).expand(len(q), -1)
            ng = z['neg'][q].long().gather(1, c)
            old = torch.cat([z['strue'][q][:, None], z['sneg'][q].gather(1, c)], 1)
            A, B_ = conditions(x, true, t), conditions(x, ng.reshape(-1))
            L, R, sl, Tm, Q, fl = (torch.cat([a, b]) for a, b in zip(A, B_))
            if train:
                keep = (torch.rand(len(q), 3, device=dev) > .1).float()  # the same neighbour is dropped for all gaps of a trial
                keep = torch.cat([keep, keep.repeat_interleave(k_, 0)])
                fl = fl * keep
                L = torch.cat([L[:, :B] * fl[:, 1, None, None], L[:, B:] * fl[:, 0, None, None]], 1)
                R = R * fl[:, 2, None, None]
            tt = torch.cat([t, t.repeat_interleave(k_)])
            r = net(net.gap(L, R, sl, Tm, Q, fl), x.Z[tt].float())
            ll = (x.X[tt].float() * r - x.base.exp() * (r.exp() - 1)).sum((1, 2))
            lt, ln = ll[:len(q)], ll[len(q):].reshape(len(q), k_)
            s_ = ab[0] * old + ab[1].exp() * torch.cat([lt[:, None], ln], 1)
            return -torch.log_softmax(s_, 1)[:, 0].mean() - float(opt['gen']) / 10 * lt.mean(), (s_.argmax(1) == 0).float().mean(), (old.argmax(1) == 0).float().mean()

        def check():
            net.eval()
            with torch.no_grad():
                v = torch.stack([torch.stack(choose(i, q, False)) for i in range(4) for q in held[i].split(100)]).mean(0)
            net.train()
            return f'unseen known trials: loss {float(v[0]):.3f}, right gap first {float(v[1]):.3f} (decoder alone {float(v[2]):.3f}), network weight {float(ab[1].exp()):.3f}'
        say('start;', check())
        for st in range(nt):
            i = st % 4
            l = choose(i, rest[i][torch.randint(len(rest[i]), (bs,), device=dev)], True)[0]
            o.zero_grad()
            l.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            o.step()
            sch.step()
            if (st + 1) % max(1, nt // 6) == 0:
                say(f'step {st+1}/{nt};', check())
        net.eval()
        torch.save(net.state_dict(), OUT / f'arnet_{tag}_{m}.pt')
    elif int(opt['load']):
        net.load_state_dict(torch.load(OUT / f"arnet_{opt['from'] or tag}_{m}.pt", map_location=dev))
        with torch.no_grad():
            say(f'loaded; unseen trials {-float(torch.stack([nll(q, False) for q in val.split(500, 1)]).mean()):.2f} nats per trial')
    else:
        torch.save(net.state_dict(), OUT / f'arnet_{tag}_{m}.pt')
    if opt['gaps']:
        out = {}
        with torch.no_grad():
            for x, j in zip(X[:4], range(1, 5)):
                z = np.load(OUT / f"gaps_{opt['gaps']}_{m}_{j}.npz")
                gap = z['gap'].astype(int)          # [trial, 160], Task 3 trials first, then the hidden ones
                rows = torch.as_tensor(np.r_[4 * G + np.arange(G), 4 * x.hid + 3].astype(int), device=dev)
                ug, inv = np.unique(gap, return_inverse=True)
                inv = torch.as_tensor(inv.reshape(gap.shape), device=dev)
                ug_ = torch.as_tensor(ug, device=dev)
                # second half: the same gaps without filled neighbours, for a trial that is itself the filled neighbour
                GP = [{a: b.half() for a, b in net.gap(*conditions(x, q, nb=nb)).items()} for nb in ((True, False) if float(opt['fill']) else (True,)) for q in ug_.split(1024)]
                GP = {a: torch.cat([g[a] for g in GP]) for a in GP[0]}
                sit = torch.stack([torch.where(q >= 0, x.nb[q.clamp_min(0)], torch.full_like(q, -1)) for q in (Wn[0][1][ug_], Wn[0][2][ug_], Wn[1][1][ug_])], 1)
                base, LL = x.base.exp(), []
                for k in torch.arange(gap.size, device=dev).split(6000):
                    t = rows[k // gap.shape[1]]
                    g = inv.reshape(-1)[k]
                    if float(opt['fill']):
                        g = g + len(ug) * (sit[g] == t[:, None]).any(1)
                    o_ = net({a: b[g].float() for a, b in GP.items()}, x.Z[t].float())
                    # by time block: 0-50, 50-120, 120-250 ms
                    l = (x.X[t].float() * o_ - base * (o_.exp() - 1)).sum(2)
                    LL.append(torch.stack([l[:, :5].sum(1), l[:, 5:12].sum(1), l[:, 12:].sum(1)][::-1 if int(opt['rev']) else 1], 1).cpu())
                out[f'll{j}'] = torch.cat(LL).reshape(*gap.shape, 3).numpy()
                say(f'  recording {j}: {len(ug)} gaps, {gap.size} pairs scored')
        np.savez(OUT / f'argap_{tag}_{m}.npz', **out)
        return

    # ---- score: trials against the open gaps of their likeliest characters ----
    out = {}
    top = int(opt['top'])
    with torch.no_grad():
        for x, j in zip(X[:4], range(1, 5)):
            R = np.load(OUT / f'ctx_{name}_{m}_{j}.npy', mmap_mode='r')
            R = np.asarray(R[G:] if len(x.hid) else R, 'f4')
            rows = 4 * x.hid + 3 if len(x.hid) else 4 * G + np.arange(G)
            c = np.argsort(-R, 1, kind='stable')[:, :top]                                 # [trial, top] characters
            two = np.argsort(-x.open_, 1, kind='stable')[:, :2]                            # the two likeliest open passes of every character
            po = np.take_along_axis(x.open_, two, 1)
            gaps = torch.as_tensor((two * G + np.arange(G)[:, None]), device=dev)          # [character, 2]
            ug, inv = np.unique(c, return_inverse=True)
            inv = torch.as_tensor(inv.reshape(c.shape), device=dev)
            GP = []
            for q in gaps[torch.as_tensor(ug, device=dev)].reshape(-1).split(1024):
                GP.append({a: b.half() for a, b in net.gap(*conditions(x, q)).items()})
            GP = {a: torch.cat([g[a] for g in GP]) for a in GP[0]}
            LL = np.zeros(c.shape + (2,), 'f4')
            base = x.base.exp()
            tt = torch.as_tensor(rows, device=dev)
            idx = torch.stack(torch.meshgrid(torch.arange(len(rows)), torch.arange(top), torch.arange(2), indexing='ij'), -1).reshape(-1, 3)
            for q in idx.split(6000):
                q_ = q.to(dev)
                g = 2 * inv[q_[:, 0], q_[:, 1]] + q_[:, 2]
                t = tt[q_[:, 0]]
                o_ = net({a: b[g].float() for a, b in GP.items()}, x.Z[t].float())
                LL[q[:, 0], q[:, 1], q[:, 2]] = -(base * (o_.exp() - 1) - x.X[t].float() * o_).sum((1, 2)).cpu().numpy()
            out |= {f'll{j}': LL, f'c{j}': c.astype('i2'), f'po{j}': po[c].astype('f4'), f'old{j}': np.take_along_axis(R / R.sum(1, keepdims=True), c, 1)}
            if len(x.hid):
                a = np.log(po[c] + 1e-3)
                s_ = [np.logaddexp.reduce(LL * w + a, 2) for w in (.3, .5, .7, 1.)]
                hit = c == x.hid[:, None]
                on = hit.any(1)
                say(f'  recording {j}: true character among the top {top}: {on.mean():.3f}; best by the network alone (scales .3 .5 .7 1):', [round(float(np.mean(hit[np.arange(len(c)), q.argmax(1)])), 3) for q in s_],
                    'old decoder', round(float(hit[:, 0].mean()), 3))
    np.savez(OUT / f'arnet_{tag}_{m}.npz', **out)
    say('saved')


if __name__ == '__main__':
    main()
