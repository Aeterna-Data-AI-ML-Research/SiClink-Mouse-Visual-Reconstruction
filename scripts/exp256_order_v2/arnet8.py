"""EXP262: arnet7.py with additions (networks are still saved as arnet7_*.pt).
  hist=8             every unit's own spikes of the last 8 bins act on its rate (bursts, refractoriness), one weight per unit and lag
  coup=3             the spikes of all units in the last 3 bins act on every unit's rate, linear
  diag=1             hidden trials at their true place against trials the network invents itself (Poisson, bin by bin): what is left over, by bin, by unit, by trial
EXP262: arnet6.py with one addition. The order is the same in all recordings of a mouse, so a place (character, pass) always has the same neighbours; what is left of a response there repeats in the other recordings (exp262_new/sameplace.py).
  place=1            the network reads the average rest (response minus the usual response to the character) at the same place in the OTHER recordings
  place=2            and the average rest at the three places before and after it in the other recordings
  place=3            control: as 1, but at another place of the same character
  place=4            control: as 2, with the places before and after another place of the same character
EXP261: arnet5.py with four additions. Networks are saved as arnet7_*.pt.
  bins=100           2.5 ms steps
  rec=1              the network knows which of the five recordings a trial is from (own small corrections of rates, gains and context)
  udrop=.1           whole units are left out of the inputs while it learns
  seq=16             the known trials of the 16 places before and after are read one by one (counts of each unit in two halves of the trial), besides the three slow averages
  own=1              the response predicted from the image has a part for every recording (exp261_t3/session.py), learned from what the recording has besides the common map
  res=1              the usual response to the character (predicted from the image) is taken away from the trials before and after, so that what is left shows state and carry-over
  kind=tf            a transformer over the activity of the previous trial and the trial itself, with a look at the next trial, instead of recurrent layers

From here on as arnet5.py: arnet2.py + img=1 (response predicted from the image as a second input).

  mice=mice2,mice1   one network for both mice. Only the first and last layers belong to a mouse
  shape=1            the network also sees the shape of the character of the gap and of the one before it (blurred pixels, principal components; no neural data in it)
  promote=.9 prom=NAME   second round: unknown trials that the decode NAME placed with at least this probability count as known: more training trials, better character means.
                     Their own scores are written as NaN, so the older networks decide about them. They never enter the slow averages
  query=J qfile=SUFFIX qthr=.8   recording J is Task 2 (or a rehearsal of it): groups_{mouse}_{J}{SUFFIX}.npz says which character a group is. Groups below qthr are unknown and get scored
As before: rev=1 time runs backwards; ft=STEPS from=TAG neg=NAME second stage on the most convincing wrong gaps; fill=.5 unknown trials as neighbours.

usage: arnet6.py mouse[,mouse] decode chain tag gaps=NAME [key=value ...]      writes arnet4_{tag}_{mouse}.pt and argap_{tag}_{mouse}.npz (or argt2_{tag}_{mouse}_{J}.npz)"""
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
assert B in (25, 50, 100)
FT = B // 25
PART = 6000 if dev == 'mps' else 12000 // FT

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
        h2 = s.X.float().view(n, 2, B // 2, s.U).sum(2).sqrt().flatten(1) if B % 2 == 0 else torch.cat([s.X[:, :B // 2].float().sum(1), s.X[:, B // 2:].float().sum(1)], 1).sqrt()
        s.half2 = ((h2 - h2.mean(0)) / h2.std(0).clamp_min(.05)).clamp(-4, 5).half()
        s.Wq = W

    def around(s, pos, K, rev):
        """[place, 2 K, 2 U + 1]: known trials before (nearest last) and after (nearest first); last column: is there one"""
        W = s.Wq
        k = torch.stack([W[int(rev)][q][pos] for q in range(K, 0, -1)] + [W[1 - int(rev)][q][pos] for q in range(1, K + 1)], 1)
        t = torch.where(k >= 0, s.at0[k.clamp_min(0)], torch.full_like(k, -1))
        on = (t >= 0).float()[..., None]
        return torch.cat([s.half2[t.clamp_min(0)].float() * on, on], 2)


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
        s.cross, s.K, s.rev, s.own = int(opt['cross']), int(opt['seq']), rev, int(opt['own'])
        s.res, s.place = int(opt['res']), int(opt['place'])
        for i, x in enumerate(s.X):
            x.nr = i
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
        out = s.smooth(torch.as_tensor(2 * best[2].astype('f4'), device=dev).view(G, B, s.U))
        if not s.own:
            return out
        d_ = 'cuda' if dev == 'cuda' else 'cpu'
        F_ = F_ - F_.mean(0)
        K_, base = torch.as_tensor(F_ @ F_.T, device=d_), torch.as_tensor(best[2], device=d_)
        t = float(K_.diagonal().mean())
        E_ = []
        for f in range(8):
            a, b = (torch.as_tensor(np.flatnonzero(q), device=d_) for q in (fold != f, fold == f))
            l, q = torch.linalg.eigh(K_[a][:, a])
            E_.append((a, b, l, q, K_[b][:, a] @ q))
        o = []
        for x in s.X:
            k = torch.where(x.at >= 0)[0]
            S, n = torch.zeros(G, B, s.U, device=dev), torch.zeros(G, device=dev)
            S.index_add_(0, k % G, x.Z[x.at[k]].float())
            n.index_add_(0, k % G, torch.ones(len(k), device=dev))
            y = (S / n.clamp_min(1)[:, None, None]).flatten(1).to(d_).double()
            ok = (n > 0).to(d_)
            y = torch.where(ok[:, None], y - y[ok].mean(0) - base, 0.)
            lam = [float(q) * t for q in (3., 10., 30., 100., 300.)]
            res = torch.zeros(len(lam), G, y.shape[1], device=d_, dtype=torch.float32)
            for a, b, l, q, v in E_:
                p_ = q.T @ y[a]
                for i, z_ in enumerate(lam):
                    res[i, b] = ((v / (l + z_)) @ p_).float()
            err = torch.stack([((y - q.double())[ok]**2).mean() for q in res])
            i = int(err.argmin())
            print(f'{s.m}_{x.j}: own part, ridge {lam[i] / t:.0f} x, explains {float(1 - err[i] / (y[ok]**2).mean()):.5f} of what is left', flush=True)
            o.append(out + s.smooth(2 * res[i].to(dev).view(G, B, s.U)))
        return torch.stack(o)

    def smooth(s, T):
        b = T.shape[0]
        return F.conv1d(F.pad(T.transpose(1, 2).reshape(b * s.U, 1, B), (3 * FT, 3 * FT), mode='replicate'), s.ker).reshape(b, s.U, B).transpose(1, 2)

    def conditions(s, x, pos, own=None, nb=True, occ=None):
        """inputs of the gaps pos; own: rows of the judged trials when they are part of the means"""
        L1, L2, R1, C1 = s.Wn[0][1][pos], s.Wn[0][2][pos], s.Wn[1][1][pos], s.W[0][1][pos]
        who = x.nb if nb else x.at0
        r1, r2, r3 = (torch.where(q >= 0, who[q.clamp_min(0)], torch.full_like(q, -1)) for q in (L1, L2, R1))
        fl = torch.stack([r1 >= 0, r2 >= 0, r3 >= 0], 1).float()
        if s.res:
            I_ = s.I[x.nr] if s.own else s.I
            zr = lambda r, p: (x.Z[r.clamp_min(0)].float() - .5 * I_[p.clamp_min(0) % G]) * (r >= 0)[:, None, None]
        else:
            zr = lambda r, p: x.Z[r.clamp_min(0)].float() * (r >= 0)[:, None, None]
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
        if s.place:
            base, here = T / n.clamp_min(1)[:, None, None], pos if s.place < 3 else (pos + G) % (P * G)
            E, m_ = torch.zeros_like(T), torch.zeros_like(n)
            F_, f_ = torch.zeros_like(T), torch.zeros_like(n)
            for q in s.X:
                if q is x:
                    continue
                k = q.at0[here]
                E += (q.Z[k.clamp_min(0)].float() - base) * (k >= 0)[:, None, None]
                m_ += (k >= 0).float()
                if s.place in (2, 4):
                    for w_ in (s.W[0][1], s.W[0][2], s.W[0][3], s.W[1][1], s.W[1][2], s.W[1][3]):
                        a_ = w_[here]
                        k = torch.where(a_ >= 0, q.at0[a_.clamp_min(0)], a_)
                        F_ += (q.Z[k.clamp_min(0)].float() - s.mean[a_.clamp_min(0) % G]) * (k >= 0)[:, None, None]
                        f_ += (k >= 0).float()
            E, F_ = 2 * s.smooth(E / (m_ + 3)[:, None, None]), 3 * s.smooth(F_ / (f_ + 8)[:, None, None])
        T = s.smooth(T / (n + 3)[:, None, None])
        Q = s.smooth(Q / (nq + 8).clamp_min(1)[:, None, None]) * has[:, None, None]
        if s.I is not None:
            I = s.I[x.nr] if s.own else s.I
            T, Q = torch.cat([T, I[g]], 2), torch.cat([Q, I[pc] * has[:, None, None]], 2)
        if s.place:
            T, Q = torch.cat([T, E], 2), torch.cat([Q, F_], 2)
        return torch.cat([zr(r2, L2), zr(r1, L1)], 1), zr(r3, R1), x.slow[pos].float(), T, Q, fl, s.V[g], s.V[pc] * has[:, None], torch.full_like(pos, x.j - 1), x.around(pos, s.K, s.rev) if s.K else pos


def drop(c, keep):
    """leave out neighbours; keep [b, 3]: previous, the one before it, next"""
    L, R, sl, T, Q, fl, vg, vp, rc, sq = c
    if sq.dim() == 3:
        sq = sq * (torch.rand(*sq.shape[:2], 1, device=dev) > .1)
    keep = keep.clone()
    keep[:, 1] *= keep[:, 0]
    fl = fl * keep
    return torch.cat([L[:, :B] * fl[:, 1, None, None], L[:, B:] * fl[:, 0, None, None]], 1), R * fl[:, 2, None, None], sl, T, Q, fl, vg, vp, rc, sq


class Front(nn.Module):
    """layers that belong to one mouse"""

    def __init__(s, U, h, e, p, dv, img=0, K=0):
        super().__init__()
        s.iL, s.iR, s.iX, s.iT, s.iP = (nn.Linear(q * U, e) for q in (1, 1, 1, 1 + img, 1 + img))
        s.slow = nn.Sequential(nn.Dropout(p), nn.Linear(6 * U + 3, h), nn.GELU(), nn.Dropout(p))
        s.out, s.late, s.lin = nn.Linear(h, U), nn.Linear(h, U), nn.Linear(6 * U, U, bias=False)
        s.skT, s.skP = nn.Parameter(torch.full(((1 + img) * U,), .3)), nn.Parameter(torch.full(((1 + img) * U,), .1))
        s.v = nn.Sequential(nn.Dropout(p), nn.Linear(2 * SHAPE, 128, bias=False)) if dv else None
        for q in (s.out, s.late):
            nn.init.zeros_(q.weight), nn.init.zeros_(q.bias)
        nn.init.zeros_(s.lin.weight)
        s.rb, s.rg, s.rc = nn.Parameter(torch.zeros(5, 5, U)), nn.Parameter(torch.zeros(5, 2 * (1 + img) * U)), nn.Parameter(torch.zeros(5, 128))
        s.K = K
        if K:
            s.qi, s.qp = nn.Linear(2 * U + 1, 96), nn.Parameter(torch.randn(2 * K, 96) * .02)
            s.qg = nn.GRU(96, 96, batch_first=True, bidirectional=False)
            s.qh = nn.GRU(96, 96, batch_first=True, bidirectional=False)
            s.qo, s.ql, s.qd = nn.Linear(192, 128), nn.Linear(192, U), nn.Dropout(p)
            nn.init.zeros_(s.ql.weight), nn.init.zeros_(s.ql.bias)

    def places(s, q):
        """state of the animal and the network at a place, from the trials around it"""
        y = s.qd(F.gelu(s.qi(s.qd(q)) + s.qp))
        y = s.qd(torch.cat([s.qg(y[:, :s.K])[1][0], s.qh(y[:, s.K:].flip(1))[1][0]], 1))
        return s.qo(y), s.ql(y)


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


class Block(nn.Module):
    def __init__(s, d, k, p):
        super().__init__()
        s.a, s.b, s.q, s.o, s.k = nn.LayerNorm(d), nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d), k
        s.m = nn.Sequential(nn.Linear(d, 3 * d), nn.GELU(), nn.Dropout(p), nn.Linear(3 * d, d))
        s.dr = nn.Dropout(p)

    def forward(s, x, bias, past=None):
        n, l, d = x.shape
        q, k, v = s.q(s.a(x)).view(n, l, 3, s.k, -1).permute(2, 0, 3, 1, 4)
        if past is not None:
            k, v = torch.cat([past[0], k], 2), torch.cat([past[1], v], 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        x = x + s.dr(s.o(y.transpose(1, 2).reshape(n, l, d)))
        return x + s.dr(s.m(s.b(x))), (k, v)


class TF(nn.Module):
    """tokens: one for the slow activity, the next trial in 10 ms steps (first 160 ms), the previous trial (last 150 ms), then the trial itself. Attention bias falls with the distance in time (own slope per head)"""

    def __init__(s, h, e, p, layers=3, d=192, k=6):
        super().__init__()
        s.c = nn.Linear(h, 128)
        s.S, s.nR, s.nL, s.d = B // 25, 16, 15 * (B // 25), d
        s.wc, s.wR, s.wL, s.wX, s.wt = nn.Linear(128, d), nn.Linear(e, d), nn.Linear(e, d), nn.Linear(e, d), nn.Linear(2 * e + 128, d)
        s.eR, s.eX = nn.Parameter(torch.randn(16, d) * .02), nn.Parameter(torch.randn(B, d) * .02)
        s.kind_ = nn.Parameter(torch.randn(4, d) * .02)
        s.b = nn.ModuleList([Block(d, k, p) for _ in range(layers)])
        s.slope = nn.Parameter(torch.linspace(-3., 1., k))
        s.far = nn.Parameter(torch.zeros(k, 2))
        s.n, s.up, s.dr = nn.LayerNorm(d), nn.Linear(d, h), nn.Dropout(p)

    def bias(s, rows):
        """[1, head, row, column]; rows: 'ctx' or 'x'"""
        n0 = 1 + s.nR
        tm = torch.cat([torch.arange(-s.nL, 0), torch.arange(B)]).to(s.slope.device).float() / s.S       # in units of 10 ms
        D = (tm[:, None] - tm[None])
        A = -F.softplus(s.slope)[:, None, None] * D.clamp_min(0) / 3
        A = A.masked_fill(D < 0, float('-inf'))
        l = len(tm)
        M = torch.zeros(len(s.slope), n0 + l, n0 + l, device=tm.device)
        M[:, n0:, n0:] = A
        M[:, :n0, n0:] = float('-inf')
        M[:, n0:, 0] = s.far[:, 0, None]
        M[:, n0:, 1:n0] = s.far[:, 1, None, None]
        c = n0 + s.nL
        return M[:, :c, :c] if rows == 'ctx' else M[:, c:]

    def gap(s, f, L, R, T, Q, fl, c):
        r = R.view(len(R), 25, s.S, -1).mean(2)[:, :16]
        tk = torch.cat([(s.wc(c) + s.kind_[0])[:, None], s.dr(s.wR(f.iR(r))) * fl[:, 2, None, None] + s.eR + s.kind_[1], s.dr(s.wL(f.iL(L[:, -s.nL:]))) * fl[:, 0, None, None] + s.kind_[2]], 1)
        b, o = s.bias('ctx')[None].expand(len(R), -1, -1, -1), {}
        for i, m in enumerate(s.b):
            tk, (k, v) = m(tk, b[0])
            o[f'k{i}'], o[f'v{i}'] = k, v
        return o | dict(t=f.iT(T), q=f.iP(Q), last=L[:, -1])

    def forward(s, f, g, X):
        x = s.dr(s.wX(f.iX(torch.cat([g['last'][:, None], X[:, :-1]], 1)))) + s.wt(torch.cat([g['t'], g['q'], g['c'][:, None].expand(-1, B, -1)], 2)) + s.eX + s.kind_[3]
        b = s.bias('x')
        for i, m in enumerate(s.b):
            x, _ = m(x, b, (g[f'k{i}'].to(x.dtype), g[f'v{i}'].to(x.dtype)))
        return f.out(s.dr(F.gelu(s.up(s.n(x)))))


class AR2(nn.Module):
    def __init__(s, front, trunk, kind='gru', rec=0, hist=0, coup=0):
        super().__init__()
        s.f, s.t, s.kind, s.rec, s.hist, s.coup = front, trunk, kind, rec, hist, coup
        U = front.out.out_features
        if hist:
            s.hs = nn.Parameter(torch.zeros(hist, U))
        if coup:
            s.cp = nn.Linear(coup * U, U, bias=False)
            nn.init.zeros_(s.cp.weight)

    def gap(s, L, R, slow, T, Q, fl, vg, vp, rc, sq):
        f, t = s.f, s.t
        own, k = 0., f.skT.shape[0]
        if s.rec:
            own = F.interpolate(f.rb[rc].transpose(1, 2), size=B, mode='linear', align_corners=True).transpose(1, 2)
            T, Q = T * f.rg[rc, None, :k].exp(), Q * f.rg[rc, None, k:].exp()
        cq = 0.
        if f.K:
            cq, lq = f.places(sq)
            own = own + lq[:, None]
        if s.kind == 'tf':
            c = cq + t.c(f.slow(torch.cat([slow, fl], 1)))
            if s.rec:
                c = c + f.rc[rc]
            return t.gap(f, L, R, T, Q, fl, c) | dict(c=c, sk=(T * f.skT + Q * f.skP).view(len(T), B, -1, L.shape[2]).sum(2) + f.lin(slow)[:, None] + own)
        hL = t.gL(t.dr(f.iL(L)))[1][0] * fl[:, :1]
        hR = t.gR(t.dr(f.iR(R.flip(1))))[1][0] * fl[:, 2:]
        c = cq + t.c(f.slow(torch.cat([slow, fl], 1)))
        if s.rec:
            c = c + f.rc[rc]
        if f.v is not None:
            c = c + f.v(torch.cat([vg, vp], 1))
        return dict(h0=torch.tanh(t.h0(torch.cat([hL, c, hR], 1))), c=c, r=t.rt(hR), t=f.iT(T), q=f.iP(Q), sk=(T * f.skT + Q * f.skP).view(len(T), B, -1, L.shape[2]).sum(2) + f.lin(slow)[:, None] + own, last=L[:, -1], past=L[:, -max(s.hist, s.coup, 1):])

    def forward(s, g, X):
        """log rate relative to the unit's usual rate in that bin; X [b, B, U] the trial itself"""
        f, t, b = s.f, s.t, len(X)
        if s.kind == 'tf':
            return (t(f, g, X) + g['sk']).clamp(-5, 4)
        e = lambda v: v[:, None].expand(-1, B, -1)
        n = t.bin[None].expand(b, -1, -1)
        x = t.dr(f.iX(torch.cat([g['last'][:, None], X[:, :-1]], 1)))
        h = t.gX(torch.cat([x, g['t'], g['q'], n, e(g['c'])], 2), g['h0'][None].contiguous())[0]
        o = f.out(h) + f.late(t.late(torch.cat([h, e(g['r']), e(g['c']), n], 2))) + g['sk']
        if s.hist or s.coup:
            k_ = g['past'].shape[1]
            H_ = torch.cat([g['past'].to(X.dtype), X], 1)
            if s.hist:
                o = o + sum(s.hs[k - 1] * H_[:, k_ - k:k_ - k + B] for k in range(1, s.hist + 1))
            if s.coup:
                o = o + s.cp(torch.cat([H_[:, k_ - k:k_ - k + B] for k in range(1, s.coup + 1)], 2))
        return o.clamp(-5, 4)


LIK = dict(q.split('=') for q in sys.argv[5:]).get('lik', 'p')
CAP = float(dict(q.split('=') for q in sys.argv[5:]).get('cap', 0))
MASK = {int(a.split(':')[0]): [int(i) for i in a.split(':')[1].split('+')] for a in dict(q.split('=') for q in sys.argv[5:]).get('mask', '').split(',') if a}


def fit(x, rows, o):
    """log likelihood of the trials by bin.
    lik=p    Poisson, every unit and bin on its own
    lik=b10  all units of a bin share a gain that nobody knows: WHICH units fired counts fully (multinomial), HOW MANY spikes the bin has counts like a negative binomial with dispersion 10 (b0: not at all)
    lik=t10  the same with one gain for the whole trial"""
    N = x.X[rows].float()
    if CAP:
        N = N.clamp(max=CAP)                                # cap=2: a unit counts at most 2 spikes per bin (bursts of sparse units and artefacts)
    w = None
    if x.j in MASK:                                         # mask=4:23+56: these units of recording 4 do not count
        w = torch.ones(N.shape[2], device=N.device)
        w[MASK[x.j]] = 0
        N = N * w
    if LIK == 'p':
        v = N * o - x.base.exp() * (o.exp() - 1)
        return (v if w is None else v * w).sum(2)
    l, r = o + x.base, float(LIK[1:])
    if w is not None:
        l = l.masked_fill(w == 0, -30.)
    if LIK[0] == 'b':
        L_, n = torch.logsumexp(l, 2), N.sum(2)
        out = (N * l).sum(2) - n * L_
    else:
        L_, n = torch.logsumexp(l.flatten(1), 1), N.sum((1, 2))
        out = (N * l).sum(2) - N.sum(2) * L_[:, None]
    if r:
        m_ = torch.logaddexp(L_, torch.full_like(L_, math.log(r)))
        c = torch.lgamma(n + r) - torch.lgamma(n + 1) + r * (math.log(r) - m_) + n * (L_ - m_)
        out = out + (c if LIK[0] == 'b' else c[:, None] / B)
    return out


def diagnose(mo, net, x, name, seed):
    """1 = as a Poisson model with the network's rates expects. Squared rest over expected spikes: by bin and unit; all units of a bin together (above the first: units fluctuate together within a bin);
    a unit over the whole trial; all units over the whole trial; then the same unit 1, 2, 3, 5 bins apart (0 expected)"""
    h_ = mo.hid[x.j][::2]
    po_ = np.load(OUT / f'passes_{name}_{mo.m}.npz')[f'post{x.j}'][h_, 3]
    op_ = (x.at[:P * G].view(P, G)[:, torch.as_tensor(h_, device=dev)] < 0).T.cpu().numpy()
    tp = torch.as_tensor(np.where(op_, po_, -1).argmax(1) * G + h_, device=dev)
    rows = torch.as_tensor(4 * h_ + 3, device=dev)
    g_ = net.gap(*mo.conditions(x, tp))
    r_ = x.X.float().sqrt()
    mu_, sd_ = r_.mean(0), r_.std((0, 1)).clamp_min(.05)
    del r_
    torch.manual_seed(seed)
    Z_, N_ = torch.zeros(len(h_), B, mo.U, device=dev), torch.zeros(len(h_), B, mo.U, device=dev)
    for b_ in range(B):
        N_[:, b_] = torch.poisson((net(g_, Z_)[:, b_] + x.base[b_]).exp())
        Z_[:, b_] = ((N_[:, b_].sqrt() - mu_[b_]) / sd_).clamp(-4, 6)
    for what, N, Z in (('real', x.X[rows].float(), x.Z[rows].float()), ('invented', N_, Z_)):
        o_ = net(g_, Z)
        lam = (o_ + x.base).exp()
        d, t = (N - lam).double(), float(lam.sum())
        ac = [float((d[:, k:] * d[:, :-k]).sum() / (lam[:, k:] * lam[:, :-k]).sqrt().sum()) for k in (1, 2, 3, 5)]
        ll = float((N * o_ - x.base.exp() * (o_.exp() - 1)).sum((1, 2)).mean())
        print(f'{mo.m}_{x.j} {what:8s}: spikes {float(N.sum()) / len(N):.0f}, expected {t / len(N):.0f} | bin and unit {float((d**2).sum()) / t:.3f} | all units of a bin {float((d.sum(2)**2).sum()) / t:.3f} | unit over the trial {float((d.sum(1)**2).sum()) / t:.3f} | '
              f'all over the trial {float((d.sum((1, 2))**2).sum()) / t:.3f} | same unit 1, 2, 3, 5 bins apart {np.round(ac, 3).tolist()} | fit {ll:.1f} nats', flush=True)
        # in which directions across the units is the rest too large? eigenvalues of the covariance of the rest (1 = Poisson), per bin and summed over the trial; cos = likeness of the first direction to a gain common to all units
        for how, e_, w_ in (('bin', (d / lam.clamp_min(1e-3).sqrt()).flatten(0, 1), lam.mean((0, 1)).sqrt()), ('trial', d.sum(1) / lam.sum(1).clamp_min(1e-3).sqrt(), lam.sum(1).mean(0).sqrt())):
            ev_, vec_ = torch.linalg.eigh(e_.T @ e_ / len(e_))
            w_ = (w_ / w_.norm()).double()
            print(f'    {what:8s} {how:5s}: largest eigenvalues {np.round(ev_.flip(0)[:8].cpu().numpy(), 2).tolist()}, mean {float(ev_.mean()):.2f}, cos of the first three with a common gain {[round(abs(float(vec_[:, -k] @ w_)), 2) for k in (1, 2, 3)]}', flush=True)


def main():
    mice, name, chain, tag = sys.argv[1].split(','), *sys.argv[2:5]
    opt = dict(hide=.2, epochs=8, h=320, seed=0, lr=2e-3, bs=512, p=.25, gaps='', fill=.5, wd=.02, e=96, ft=0, rev=0, s5=None, neg='', k=24, ftbs=96, ftlr=3e-4, gen=.02, shape=0, promote=0, prom='',
               query=0, qfile='', qthr=.8, top=40, load=0, img=0, half='', only3=0, known=0, bins=25, cross=0, rec=0, udrop=0, kind='gru', layers=3, d=192, seq=0, own=0, res=0, place=0, hist=0, coup=0, diag=0, lik='p', cap=0, mask='')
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
    trunk = Trunk(h, e, p) if opt['kind'] == 'gru' else TF(h, e, p, int(opt['layers']), int(opt['d']), int(opt['d']) // 32)
    nets = [AR2(Front(q.U, h, e, p, int(opt['shape']), int(opt['img']) + (int(opt['place']) > 0), int(opt['seq'])), trunk, opt['kind'], int(opt['rec']), int(opt['hist']), int(opt['coup'])).to(dev) for q in M]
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
                X = x.Z[own].float()
                if train and float(opt['udrop']):
                    k = (torch.rand(len(pos), 1, mo.U, device=dev) > float(opt['udrop'])).float()
                    c, X = (c[0] * k, c[1] * k, *c[2:]), X * k
                o = o - fit(x, own, net(net.gap(*c), X)).sum()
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
            n.load_state_dict(torch.load(OUT / f"arnet7_{opt['from'] or tag}_{q.m}.pt", map_location=dev))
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
            torch.save(n.state_dict(), OUT / f'arnet7_{tag}_{q.m}.pt')

    if dev == 'cuda':
        o = l = None
        torch.cuda.empty_cache()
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
                if int(opt['diag']):
                    diagnose(mo, net, x, name, int(opt['diag']))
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
                for k in torch.arange(gap.size, device=dev).split(PART):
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
