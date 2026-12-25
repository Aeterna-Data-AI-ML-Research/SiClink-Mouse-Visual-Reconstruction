"""Written by exp259_overnight/make_arnet4.py: arnet2.py + img=1 (response predicted from the image as a second input).

  mice=mice2,mice1   one network for both mice. Only the first and last layers belong to a mouse
  shape=1            the network also sees the shape of the character of the gap and of the one before it (blurred pixels, principal components; no neural data in it)
  promote=.9 prom=NAME   second round: unknown trials that the decode NAME placed with at least this probability count as known: more training trials, better character means.
                     Their own scores are written as NaN, so the older networks decide about them. They never enter the slow averages
  query=J qfile=SUFFIX qthr=.8   recording J is Task 2 (or a rehearsal of it): groups_{mouse}_{J}{SUFFIX}.npz says which character a group is. Groups below qthr are unknown and get scored
As before: rev=1 time runs backwards; ft=STEPS from=TAG neg=NAME second stage on the most convincing wrong gaps; fill=.5 unknown trials as neighbours.

usage: arnet2.py mouse[,mouse] decode chain tag gaps=NAME [key=value ...]      writes arnet4_{tag}_{mouse}.pt and argap_{tag}_{mouse}.npz (or argt2_{tag}_{mouse}_{J}.npz)"""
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
from arnet import S5, RANGES
B = int(dict(q.split('=') for q in sys.argv[5:]).get('bins', 25))          # 250 ms in 25 or 50 steps
assert B in (25, 50)
FT = B // 25

SHAPE = 128


class Rec6:
    """one recording: spike counts in steps of 10 ms, who sits where, slow averages around every place"""

    def __init__(s, m, j, full, at, W, rev, extra=None, fill=None):
        e = np.load(OUT / f'ev_{m}_{j}.npz')
        t, u, s.U, s.j = e['t'][full], e['u'][full], int(e['units']), j
        n = len(t)
        r, c = np.where(t >= 0)
        k = (r.astype(np.int64) * B + np.minimum(t[r, c] // (7500 // B), B - 1)) * s.U + u[r, c]
        s.X = torch.as_tensor(np.bincount(k, minlength=n * B * s.U).reshape(n, B, s.U).astype('u1'), device=dev)
        if rev:
            s.X = s.X.flip(1)
        s.at0 = torch.as_tensor(at, device=dev)
        s.at = s.at0.clone()
        s.promoted = torch.zeros(n, dtype=torch.bool, device=dev)
        for src, dst in ((extra, 'at'), (fill, 'nb')):  # promoted trials, then neighbours
            if dst == 'nb':
                s.nb = s.at.clone()
            if src is not None:
                g, r_ = (torch.as_tensor(q, device=dev) for q in src)
                ok = s.at[g] < 0
                getattr(s, dst)[g[ok]] = r_[ok]
                if dst == 'at':
                    s.promoted[r_[ok]] = True
        x = s.X.float().sqrt()
        mu, sd = x.mean(0), x.std((0, 1)).clamp_min(.05)
        s.Z = ((x - mu) / sd).clamp(-4, 6).half()
        rate = s.X.float().mean(0)
        s.base = torch.log(.97 * rate + .03 * rate.mean(0) + 1e-3)
        tot = s.X.float().sum(1).sqrt()
        tot = ((tot - tot.mean(0)) / tot.std(0).clamp_min(.05))
        ok = (s.at0 >= 0).float()
        v = tot[s.at0.clamp_min(0)] * ok[:, None]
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


def shapes():
    """[character, SHAPE]: principal components of the blurred training characters"""
    sys.path.insert(0, '../exp252_neuroclip_t3')
    from ocf_table import pix
    x = torch.as_tensor((np.asarray(pix) > .5).astype('f4')).reshape(G, 1, 64, 64)
    x = F.avg_pool2d(F.avg_pool2d(x, 5, 1, 2), 4).flatten(1)
    x = x - x.mean(0)
    _, sv, v = torch.linalg.svd(x.double(), full_matrices=False)
    y = (x.double() @ v[:SHAPE].T).float()
    return (y / y.std(0).clamp_min(1e-6) * (sv[:SHAPE] / sv[0]).float()**.5).to(dev)


class Mouse:
    def __init__(s, m, name, chain, opt, V):
        s.m, s.V = m, V
        J = np.load(OUT / f'joint_{chain}.npz')
        nx = torch.as_tensor(np.where(J['p'] > .5, J['j'], -1), device=dev)
        pv = torch.full_like(nx, -1)
        for p in range(P):
            g = torch.where(nx[p] >= 0)[0]
            pv[p, nx[p, g]] = g
        s.W = W = walks(nx, pv, 40)
        rev = int(opt['rev'])
        s.Wn = (W[1], W[0]) if rev else W
        ps = np.load(OUT / f'passes_{name}_{m}.npz')
        s.X, s.hid, query = [], {}, int(opt['query'])
        for j in range(1, 6):
            e = np.load(OUT / f'ev_{m}_{j}.npz')
            lab, kind = e['label'], e['kind']
            if j == query:
                z = np.load(OUT / f"groups_{m}_{j}{opt['qfile']}.npz")
                full = z['trials'].astype(int)
                s.true = None
                if j < 5:
                    s.true = z['true'].astype(int)
                    full = full.reshape(G, 4)[s.true].reshape(-1)
                R, pas = z['R'].astype('f4'), z['passes']
                R = R / R.sum(1, keepdims=True)
                at = np.full((P, G), -1)
                for g in np.where(R.max(1) >= float(opt['qthr']))[0]:
                    k, f = pas[g].argmax(0), pas[g].max(0)
                    for p in range(P):
                        if f[p] > .8 * R[g].max():
                            at[p, R[g].argmax()] = 4 * g + k[p]
                s.X.append(Rec6(m, j, full, at.reshape(-1), W, rev))
                s.R = R
                continue
            if j == 5:
                if query:
                    continue  # the solved Task 2 session has seen the labels of the rehearsal's query
                i = np.where(kind == 3)[0]
                s5 = S5[m] if opt['s5'] is None else opt['s5']
                s.X.append(Rec6(m, 5, i[np.argsort(lab[i], kind='stable')], places(m, 5, '', s5=s5).reshape(-1), W, rev))
                continue
            i = np.where(kind == 0)[0]
            full = np.r_[i[np.argsort(lab[i], kind='stable')], np.where(kind == 2)[0]]
            s.hid[j] = np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[:int(float(opt['hide']) * G)])
            post = ps[f'post{j}'].copy()
            post[s.hid[j], 3] = 0
            f, k = post.max(1), post.argmax(1)
            at = np.where(f > .6, 4 * np.arange(G)[:, None] + k, -1).T.reshape(-1)
            pool = np.r_[4 * G + np.arange(G), 4 * s.hid[j] + 3].astype(int)

            def placed(file, thr):
                if not file or not float(thr):
                    return None
                z = np.load(OUT / f'gaps_{file}_{m}_{j}.npz')
                r, c = np.where(z['p'] >= float(thr))
                q = np.argsort(-z['p'][r, c], kind='stable')      # a low threshold can name several trials for one gap: keep the likeliest
                r, c = r[q], c[q]
                g_, i_ = np.unique(z['gap'][r, c].astype(int), return_index=True)
                return g_, pool[r[i_]]
            s.X.append(Rec6(m, j, full, at, W, rev, placed(opt['prom'], opt['promote']), placed(opt['prom'] or opt['gaps'], opt['fill'])))
        s.U = U = s.X[0].U
        s.TS, s.TN = torch.zeros(G, B, U, device=dev), torch.zeros(G, device=dev)
        for x in s.X:
            k = torch.where(x.at >= 0)[0]
            s.TS.index_add_(0, k % G, x.Z[x.at[k]].float())
            s.TN.index_add_(0, k % G, torch.ones(len(k), device=dev))
        s.mean = s.TS / s.TN.clamp_min(1)[:, None, None]
        s.QS, s.QN = torch.zeros(G, B, U, device=dev), torch.zeros(G, device=dev)
        for x in s.X:
            k = torch.where((x.at >= 0) & (W[0][1] >= 0))[0]
            for q in k.split(4096):
                s.QS.index_add_(0, W[0][1][q] % G, x.Z[x.at[q]].float() - s.mean[q % G])
            s.QN.index_add_(0, W[0][1][k] % G, torch.ones(len(k), device=dev))
        ker = torch.exp(-.5 * (torch.arange(-3 * FT, 3 * FT + 1, device=dev).float() / FT)**2)
        s.ker = (ker / ker.sum())[None, None]
        s.cross = int(opt['cross'])
        s.I = s.predicted() if int(opt['img']) else None

    def predicted(s):
        """[character, B, unit] the usual response as the image alone predicts it, times two"""
        z = np.load(OUT / f't2_ad_{s.m}.npz')
        st = lambda A: (A - A.mean(0)) / A.std() / A.shape[1]**.5
        e_ = z['V'].shape[1] // int(z['nz'])            # one block per image model. Only blocks 1 and 2 (sd1_t1, sd0) never saw repeat 3; the others (full_*) did and must not be used
        F_ = np.c_[st(z['V'][:, e_:3 * e_].astype('f8')), st(z['k'].astype('f8'))]
        if s.cross:
            cp = np.load(OUT.parent / 'exp259_overnight/crosspred.npz')
            F_ = np.c_[F_, st(cp[f'{s.m}_0'].astype('f8')), st(cp[f'{s.m}_1'].astype('f8'))]
        Y = s.mean.flatten(1).cpu().numpy().astype('f8')
        Y -= Y.mean(0)
        fold = np.random.default_rng(3).permutation(G) % 8
        A, C = F_.T @ F_, F_.T @ Y
        t, best = np.trace(A) / len(A), None
        for lam in (1., 3., 10., 30.):
            Q = np.zeros_like(Y)
            for f in range(8):
                q = fold == f
                Q[q] = F_[q] @ np.linalg.solve(A - F_[q].T @ F_[q] + lam * t * np.eye(len(A)), C - F_[q].T @ Y[q])
            e = ((Y - Q)**2).mean()
            if best is None or e < best[0]:
                best = e, lam, Q
        print(f'{s.m}: response predicted from the image, ridge {best[1]}, explains {1 - best[0] / (Y**2).mean():.4f} of the spread of the averages', flush=True)
        return s.smooth(torch.as_tensor(2 * best[2].astype('f4'), device=dev).view(G, B, s.U))

    def smooth(s, T):
        b = T.shape[0]
        return F.conv1d(F.pad(T.transpose(1, 2).reshape(b * s.U, 1, B), (3 * FT, 3 * FT), mode='replicate'), s.ker).reshape(b, s.U, B).transpose(1, 2)

    def conditions(s, x, pos, own=None, nb=True, occ=None):
        """inputs of the gaps pos; own: rows of the judged trials when they are part of the means"""
        L1, L2, R1, C1 = s.Wn[0][1][pos], s.Wn[0][2][pos], s.Wn[1][1][pos], s.W[0][1][pos]
        who = x.nb if nb else x.at0
        r1, r2, r3 = (torch.where(q >= 0, who[q.clamp_min(0)], torch.full_like(q, -1)) for q in (L1, L2, R1))
        fl = torch.stack([r1 >= 0, r2 >= 0, r3 >= 0], 1).float()
        z = lambda r: x.Z[r.clamp_min(0)].float() * (r >= 0)[:, None, None]
        g, pc, has = pos % G, C1.clamp_min(0) % G, (C1 >= 0)
        T, n, Q, nq = s.TS[g], s.TN[g], s.QS[pc], s.QN[pc]
        if own is not None:
            zo = x.Z[own].float()
            T, n = T - zo, n - 1
            if occ is None:
                Q, nq = Q - (zo - s.mean[g]) * has[:, None, None], nq - has.float()
            else:                       # known=1: the trial that sits at this place now leaves the late response of the previous character, whoever is judged
                on = (occ >= 0) & has
                Q, nq = Q - (x.Z[occ.clamp_min(0)].float() - s.mean[g]) * on[:, None, None], nq - on.float()
        T = s.smooth(T / (n + 3)[:, None, None])
        Q = s.smooth(Q / (nq + 8).clamp_min(1)[:, None, None]) * has[:, None, None]
        if s.I is not None:
            T, Q = torch.cat([T, s.I[g]], 2), torch.cat([Q, s.I[pc] * has[:, None, None]], 2)
        return torch.cat([z(r2), z(r1)], 1), z(r3), x.slow[pos].float(), T, Q, fl, s.V[g], s.V[pc] * has[:, None]


def drop(c, keep):
    """leave out neighbours; keep [b, 3]: previous, the one before it, next"""
    L, R, sl, T, Q, fl, vg, vp = c
    keep = keep.clone()
    keep[:, 1] *= keep[:, 0]
    fl = fl * keep
    return torch.cat([L[:, :B] * fl[:, 1, None, None], L[:, B:] * fl[:, 0, None, None]], 1), R * fl[:, 2, None, None], sl, T, Q, fl, vg, vp


class Front(nn.Module):
    """layers that belong to one mouse"""

    def __init__(s, U, h, e, p, dv, img=0):
        super().__init__()
        s.iL, s.iR, s.iX, s.iT, s.iP = (nn.Linear(q * U, e) for q in (1, 1, 1, 1 + img, 1 + img))
        s.slow = nn.Sequential(nn.Dropout(p), nn.Linear(6 * U + 3, h), nn.GELU(), nn.Dropout(p))
        s.out, s.late, s.lin = nn.Linear(h, U), nn.Linear(h, U), nn.Linear(6 * U, U, bias=False)
        s.skT, s.skP = nn.Parameter(torch.full(((1 + img) * U,), .3)), nn.Parameter(torch.full(((1 + img) * U,), .1))
        s.v = nn.Sequential(nn.Dropout(p), nn.Linear(2 * SHAPE, 128, bias=False)) if dv else None
        for q in (s.out, s.late):
            nn.init.zeros_(q.weight), nn.init.zeros_(q.bias)
        nn.init.zeros_(s.lin.weight)


class Trunk(nn.Module):
    """layers shared by the mice"""

    def __init__(s, h, e, p):
        super().__init__()
        s.gL, s.gR = nn.GRU(e, h, batch_first=True), nn.GRU(e, h // 2, batch_first=True)
        s.c = nn.Linear(h, 128)
        s.h0 = nn.Linear(h + 128 + h // 2, h)
        s.bin = nn.Parameter(torch.randn(B, 16) * .1)
        s.gX = nn.GRU(3 * e + 16 + 128, h, batch_first=True)
        s.rt = nn.Linear(h // 2, 64)
        s.late = nn.Sequential(nn.Linear(h + 64 + 128 + 16, h), nn.GELU(), nn.Dropout(p))
        s.dr = nn.Dropout(p)


class AR2(nn.Module):
    def __init__(s, front, trunk):
        super().__init__()
        s.f, s.t = front, trunk

    def gap(s, L, R, slow, T, Q, fl, vg, vp):
        f, t = s.f, s.t
        hL = t.gL(t.dr(f.iL(L)))[1][0] * fl[:, :1]
        hR = t.gR(t.dr(f.iR(R.flip(1))))[1][0] * fl[:, 2:]
        c = t.c(f.slow(torch.cat([slow, fl], 1)))
        if f.v is not None:
            c = c + f.v(torch.cat([vg, vp], 1))
        return dict(h0=torch.tanh(t.h0(torch.cat([hL, c, hR], 1))), c=c, r=t.rt(hR), t=f.iT(T), q=f.iP(Q), sk=(T * f.skT + Q * f.skP).view(len(T), B, -1, L.shape[2]).sum(2) + f.lin(slow)[:, None], last=L[:, -1])

    def forward(s, g, X):
        """log rate relative to the unit's usual rate in that bin; X [b, B, U] the trial itself"""
        f, t, b = s.f, s.t, len(X)
        e = lambda v: v[:, None].expand(-1, B, -1)
        n = t.bin[None].expand(b, -1, -1)
        x = t.dr(f.iX(torch.cat([g['last'][:, None], X[:, :-1]], 1)))
        h = t.gX(torch.cat([x, g['t'], g['q'], n, e(g['c'])], 2), g['h0'][None].contiguous())[0]
        return (f.out(h) + f.late(t.late(torch.cat([h, e(g['r']), e(g['c']), n], 2))) + g['sk']).clamp(-5, 4)


def fit(x, rows, o):
    """log likelihood of the trials by bin"""
    return (x.X[rows].float() * o - x.base.exp() * (o.exp() - 1)).sum(2)


def main():
    mice, name, chain, tag = sys.argv[1].split(','), *sys.argv[2:5]
    opt = dict(hide=.2, epochs=8, h=320, seed=0, lr=2e-3, bs=512, p=.25, gaps='', fill=.5, wd=.02, e=96, ft=0, rev=0, s5=None, neg='', k=24, ftbs=96, ftlr=3e-4, gen=.02, shape=0, promote=0, prom='',
               query=0, qfile='', qthr=.8, top=40, load=0, img=0, half='', only3=0, known=0, bins=25, cross=0)
    coin = lambda i, n: torch.as_tensor(np.random.default_rng(100 + i).random(n) < .5, device=dev)          # which half a trial of recording i belongs to
    opt['from'] = ''
    opt.update(q.split('=') for q in sys.argv[5:])
    assert all('=' in q for q in sys.argv[5:])
    torch.manual_seed(int(opt['seed']))
    t0 = time.time()
    say = lambda *a: print(*a, f'| {time.time()-t0:.0f}s', flush=True)
    V = shapes() if int(opt['shape']) else torch.zeros(G, SHAPE, device=dev)
    M = [Mouse(m, name, chain, opt, V) for m in mice]
    h, e, p = int(opt['h']), int(opt['e']), float(opt['p'])
    trunk = Trunk(h, e, p)
    nets = [AR2(Front(q.U, h, e, p, int(opt['shape']), int(opt['img'])), trunk).to(dev) for q in M]
    bs = int(opt['bs'])
    for q in M:
        say(q.m, 'known trials', [int((x.at >= 0).sum()) for x in q.X], 'of them promoted', [int(x.promoted.sum()) for x in q.X], 'neighbours filled in', [int((x.nb != x.at).sum()) for x in q.X])
    params = {id(q): q for n in nets for q in n.parameters()}.values()
    say('parameters', sum(q.numel() for q in params))
    split = []
    for q in M:
        d = torch.cat([torch.stack([torch.full((int((x.at >= 0).sum()),), i, device=dev), torch.where(x.at >= 0)[0]]) for i, x in enumerate(q.X)], 1)
        pm = torch.randperm(d.shape[1], generator=torch.Generator().manual_seed(1)).to(dev)
        a_, b_ = d[:, pm[:1500]], d[:, pm[1500:]]
        if opt['half'] != '':
            side = torch.zeros(b_.shape[1], dtype=torch.bool, device=dev)
            for i, x in enumerate(q.X):
                k = torch.where(b_[0] == i)[0]
                side[k] = coin(i, len(x.X))[x.at[b_[1, k]]]
            b_ = b_[:, side == bool(int(opt['half']))]
        split.append([a_, b_])

    def loss(a, q, train):
        """Poisson loss per trial, relative to the unit's usual rate in that bin"""
        o, mo, net = 0., M[a], nets[a]
        for i, x in enumerate(mo.X):
            pos = q[1, q[0] == i]
            if len(pos):
                own = x.at[pos]
                c = mo.conditions(x, pos, own)
                if train:
                    c = drop(c, (torch.rand(len(pos), 3, device=dev) > torch.tensor([.12, .12, .15], device=dev)).float())
                o = o - fit(x, own, net(net.gap(*c), x.Z[own].float())).sum()
        return o / q.shape[1]

    def unseen():
        for n in nets:
            n.eval()
        with torch.no_grad():
            v = [-float(torch.stack([loss(a, q, False) for q in split[a][0].split(500, 1)]).mean()) for a in range(len(M))]
        for n in nets:
            n.train()
        return np.round(v, 2)

    if int(opt['load']) or int(opt['ft']):
        for q, n in zip(M, nets):
            n.load_state_dict(torch.load(OUT / f"{'arnet5' if FT > 1 or int(opt['cross']) else 'arnet4'}_{opt['from'] or tag}_{q.m}.pt", map_location=dev))
    else:
        per = [int(float(opt['epochs']) * (s_[1].shape[1] // bs)) for s_ in split]
        plan = np.random.default_rng(int(opt['seed'])).permutation(np.concatenate([np.full(n, a) for a, n in enumerate(per)]))
        o = torch.optim.AdamW(params, lr=float(opt['lr']), weight_decay=float(opt['wd']))
        sch = torch.optim.lr_scheduler.OneCycleLR(o, float(opt['lr']), total_steps=len(plan) + 1, pct_start=.15)
        at, order, run = [0] * len(M), [None] * len(M), [[] for _ in M]
        for st, a in enumerate(plan):
            tr = split[a][1]
            k = at[a] % (tr.shape[1] // bs)
            if k == 0:
                order[a] = torch.randperm(tr.shape[1]).to(dev)
            l = loss(a, tr[:, order[a][k * bs:(k + 1) * bs]], True)
            at[a] += 1
            o.zero_grad()
            (l / 100).backward()
            nn.utils.clip_grad_norm_(params, 1.)
            o.step()
            sch.step()
            run[a].append(l.detach())
            if st in (5, 60) or (st + 1) % max(1, len(plan) // 6) == 0:
                say(f'step {st+1}/{len(plan)}: gain over the usual rates, nats per trial, by mouse: training {[round(-float(torch.stack(r[-50:]).mean()), 2) if r else 0 for r in run]}, unseen trials {unseen()}')
                if not np.isfinite(unseen()).all():
                    raise SystemExit('training diverged')

    if int(opt['ft']):
        assert len(M) == 1, 'the second stage is trained for one mouse at a time'
        mo, net = M[0], nets[0]
        NG = [{a: torch.as_tensor(b, device=dev) for a, b in np.load(OUT / f"neg_{opt['neg']}_{mo.m}_{j}.npz").items()} for j in range(1, 5)]
        pm = [torch.as_tensor(np.random.default_rng(5).permutation(len(q['t'])), device=dev) for q in NG]
        ab = nn.Parameter(torch.tensor([1., math.log(.15)], device=dev))
        nt, k_, fb = int(opt['ft']), int(opt['k']), int(opt['ftbs'])
        o = torch.optim.AdamW([dict(params=net.parameters()), dict(params=[ab], lr=3e-3, weight_decay=0.)], lr=float(opt['ftlr']), weight_decay=float(opt['wd']))
        sch = torch.optim.lr_scheduler.OneCycleLR(o, [float(opt['ftlr']), 3e-3], total_steps=nt + 1, pct_start=.1)

        def choose(i, q, train):
            x, z = mo.X[i], NG[i]
            t, true = z['t'][q].long(), z['pos'][q].long()
            c = torch.rand(len(q), 96, device=dev).argsort(1)[:, :k_] if train else torch.arange(k_, device=dev).expand(len(q), -1)
            ng = z['neg'][q].long().gather(1, c)
            old = torch.cat([z['strue'][q][:, None], z['sneg'][q].gather(1, c)], 1)
            cd = [torch.cat([a, b]) for a, b in zip(mo.conditions(x, true, t), mo.conditions(x, ng.reshape(-1)))]
            if train:
                keep = (torch.rand(len(q), 3, device=dev) > .1).float()  # the same neighbour is dropped for all gaps of a trial
                cd = drop(cd, torch.cat([keep, keep.repeat_interleave(k_, 0)]))
            tt = torch.cat([t, t.repeat_interleave(k_)])
            ll = fit(x, tt, net(net.gap(*cd), x.Z[tt].float())).sum(1)
            lt = ll[:len(q)]
            s_ = ab[0] * old + ab[1].exp() * torch.cat([lt[:, None], ll[len(q):].reshape(len(q), k_)], 1)
            return -torch.log_softmax(s_, 1)[:, 0].mean() - float(opt['gen']) / 10 * lt.mean(), (s_.argmax(1) == 0).float().mean(), (old.argmax(1) == 0).float().mean()

        def check():
            net.eval()
            with torch.no_grad():
                v = torch.stack([torch.stack(choose(i, q, False)) for i in range(4) for q in pm[i][:300].split(100)]).mean(0)
            net.train()
            return f'unseen known trials: loss {float(v[0]):.3f}, right gap first {float(v[1]):.3f} (decoder alone {float(v[2]):.3f}), network weight {float(ab[1].exp()):.3f}'
        # the judged trial is a known one at its own place in these files, so it must still sit there
        for i in range(4):
            keep = mo.X[i].at[NG[i]['pos'].long()] == NG[i]['t'].long()
            assert float(keep.float().mean()) > .9, 'the hard examples belong to another decode'
            if opt['half'] != '':
                keep = keep & (coin(i, len(mo.X[i].X))[NG[i]['t'].long()] != bool(int(opt['half'])))
            if int(opt['only3']):  # practise on repeat 3 only: the image models have not seen it, just as they have not seen the unknown trials
                keep = keep & (NG[i]['t'].long() < 4 * G) & (NG[i]['t'].long() % 4 == 3)
            pm[i] = pm[i][keep[pm[i]]]
        say('start;', check())
        for st in range(nt):
            i = st % 4
            l = choose(i, pm[i][300 + torch.randint(len(pm[i]) - 300, (fb,), device=dev)], True)[0]
            o.zero_grad()
            l.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            o.step()
            sch.step()
            if (st + 1) % max(1, nt // 6) == 0:
                say(f'step {st+1}/{nt};', check())
    for q, n in zip(M, nets):
        n.eval()
        if not int(opt['load']):
            torch.save(n.state_dict(), OUT / f'arnet5_{tag}_{q.m}.pt')

    for mo, net in zip(M, nets):
        out = {}
        with torch.no_grad():
            if int(opt['query']):
                x = [x for x in mo.X if x.j == int(opt['query'])][0]
                taken = set((torch.where(x.at >= 0)[0] % G).tolist())
                grp = np.where(mo.R.max(1) < float(opt['qthr']))[0]
                R = mo.R[grp].copy()
                R[:, sorted(taken)] = 0  # these characters already have their group
                cand = np.argsort(-R, 1, kind='stable')[:, :int(opt['top'])]
                ug, inv = np.unique(cand, return_inverse=True)
                inv = torch.as_tensor(inv.reshape(cand.shape), device=dev)
                gp = torch.as_tensor((ug[:, None] + G * np.arange(P)).reshape(-1), device=dev)
                GP = [net.gap(*mo.conditions(x, q)) for q in gp.split(1024)]
                GP = {a: torch.cat([g[a] for g in GP]).half() for a in GP[0]}
                n_ = (len(grp), cand.shape[1], 4, P)
                LL = []
                for k in torch.arange(int(np.prod(n_)), device=dev).split(6000):
                    a, c, t, p_ = k // (n_[1] * 4 * P), k // (4 * P) % n_[1], k // P % 4, k % P
                    rows = 4 * torch.as_tensor(grp, device=dev)[a] + t
                    g = inv[a, c] * P + p_
                    LL.append(fit(x, rows, net({q: b[g].float() for q, b in GP.items()}, x.Z[rows].float())).sum(1).cpu())
                np.savez(OUT / f"argt2_{tag}_{mo.m}_{opt['query']}.npz", ll=torch.cat(LL).reshape(n_).numpy(), grp=grp, cand=cand, old=np.take_along_axis(R, cand, 1), true=-1 if mo.true is None else mo.true[grp])
                say(f'{mo.m}_{x.j}: {len(grp)} unknown groups against {len(ug)} free characters')
                continue
            if int(opt['known']):       # every known trial at all five places of its character: ll [character, repeat, pass]
                for x in mo.X[:4]:
                    t = torch.as_tensor(np.setdiff1d(np.arange(4 * G), 4 * mo.hid[x.j] + 3), device=dev)
                    t = t[:, None].expand(-1, P).reshape(-1)
                    pos = (t // 4) + G * torch.arange(P, device=dev).repeat(len(t) // P)
                    LL = torch.cat([fit(x, a, net(net.gap(*mo.conditions(x, b, a, occ=x.at[b])), x.Z[a].float())).sum(1).cpu() for a, b in zip(t.split(2000), pos.split(2000))])
                    A = np.full((4 * G, P), np.nan, 'f4')
                    A[t.cpu().numpy(), (pos // G).cpu().numpy()] = LL.numpy()
                    out[f'll{x.j}'], out[f'at{x.j}'] = A.reshape(G, 4, P), x.at.cpu().numpy()
                pm = split[0][0]
                for i, x in enumerate(mo.X[:4]):
                    u = np.zeros(4 * G, bool)
                    k = x.at[pm[1, pm[0] == i]].cpu().numpy()
                    u[k[k < 4 * G]] = True
                    out[f'unseen{x.j}'] = u.reshape(G, 4)
                np.savez(OUT / f'known_{tag}_{mo.m}.npz', **out)
                say(mo.m, 'known trials scored')
                continue
            for x in mo.X[:4]:
                j = x.j
                gap = np.load(OUT / f"gaps_{opt['gaps']}_{mo.m}_{j}.npz")['gap'].astype(int)      # [trial, 160], Task 3 trials first, then the hidden ones
                rows = torch.as_tensor(np.r_[4 * G + np.arange(G), 4 * mo.hid[j] + 3].astype(int), device=dev)
                assert len(rows) == len(gap)
                ug, inv = np.unique(gap, return_inverse=True)
                inv, ug_ = torch.as_tensor(inv.reshape(gap.shape), device=dev), torch.as_tensor(ug, device=dev)
                # second half: the same gaps without filled neighbours, for a trial that is itself the filled neighbour
                GP = [{a: b.half() for a, b in net.gap(*mo.conditions(x, q, nb=nb)).items()} for nb in (True, False) for q in ug_.split(1024)]
                GP = {a: torch.cat([g[a] for g in GP]) for a in GP[0]}
                sit = torch.stack([torch.where(q >= 0, x.nb[q.clamp_min(0)], torch.full_like(q, -1)) for q in (mo.Wn[0][1][ug_], mo.Wn[0][2][ug_], mo.Wn[1][1][ug_])], 1)
                LL = []
                for k in torch.arange(gap.size, device=dev).split(6000):
                    t, g = rows[k // gap.shape[1]], inv.reshape(-1)[k]
                    g = g + len(ug) * (sit[g] == t[:, None]).any(1)
                    LL.append(fit(x, t, net({a: b[g].float() for a, b in GP.items()}, x.Z[t].float())).sum(1).cpu())
                LL = torch.cat(LL).reshape(gap.shape).numpy()
                LL[x.promoted[rows].cpu().numpy()] = np.nan
                out[f'll{j}'] = np.repeat(LL[:, :, None] / 3, 3, 2)  # the fusion scripts add up three time blocks
        if not int(opt['query']):
            np.savez(OUT / f'argap_{tag}_{mo.m}.npz', **out)
            say(mo.m, 'scored')


if __name__ == '__main__':
    main()
