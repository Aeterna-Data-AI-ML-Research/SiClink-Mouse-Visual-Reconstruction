"""EXP256: Task 2 with the known order, second version: neighbour networks + linear prediction of a trial from soft neighbours at distances 1-60 (slow activity, drift).

The linear model and all weights come from the labelled sessions of the mouse and are applied unchanged to the query session.
usage: groups2.py mouse session chain_save [key=value ...]
  start=FILE   log-posterior [group, character] to start from (default t2_em_{mouse}.npy for session 5)
  sim=3        rehearsal on a labelled session: artificial honest start of this quality; that session is then left out of all training
  hot=1        sharpen the start      rounds=16   K=12   cap=.2 (largest claim of the drift evidence, nats)   ctl=1 shuffled order   save=NAME"""
import itertools
import sys
import time
import numpy as np
import torch
from nce import Rec, OUT, dev, z_, feat
from slow import counts
from nce5 import load5, vectors
from vec5 import compress
from passchain import G, P
from groups import sink, lse, std
from gcal import balance

PM = torch.as_tensor(list(itertools.permutations(range(P), 4)), device=dev)
TW = ((0, 25), (25, 50), (50, 100), (100, 150), (150, 200), (200, 250))
NS = G * P
T = 4 * G


def bvec(m, j, r, i, tag=''):
    """vectors of the boundary-network ensemble that never saw session j (bnet.py), mean score over the members"""
    from bnet import BNet, features, take
    cache = OUT / f'bvec_{tag}_{m}_{j}.npz'
    if cache.exists():
        z = np.load(cache)
        at = np.full(z['full'].max() + 1, -1)
        at[z['full']] = np.arange(len(z['full']))
        k = torch.as_tensor(at[np.asarray(i)])
        return torch.as_tensor(z['a'])[k].to(dev), torch.as_tensor(z['b'])[k].to(dev)
    f, U, full = features(m, j)
    k = torch.arange(len(full), device=dev)
    A, B = [], []
    fs = sorted(q for q in OUT.glob(f'bnet_{tag}v{j}s*_{m}.pt') if not q.name.startswith('._'))
    assert fs, 'no boundary networks'
    for q in fs:
        z = torch.load(q, map_location='cpu', weights_only=False)
        U_, na, nb, d, h, p, u = z['cfg']
        net = BNet(m, U_, na, nb, d, h, p, u).to(dev)
        net.load_state_dict(z['net'])
        net.eval()
        with torch.no_grad():
            A.append(torch.cat([net.a(take(f, c)) for c in k.split(1024)]).cpu())
            B.append(torch.cat([net.b(take(f, c)) for c in k.split(1024)]).cpu())
    a, b, keep = compress(torch.cat(A, 1) / len(fs), torch.cat(B, 1))
    print(f'  {m}_{j}: {len(fs)} boundary networks, {a.shape[1]} dimensions keep {keep:.4f}', flush=True)
    np.savez(cache, a=a.numpy(), b=b.numpy(), full=full)
    at = np.full(full.max() + 1, -1)
    at[full] = np.arange(len(full))
    k = torch.as_tensor(at[np.asarray(i)])
    return a[k].to(dev), b[k].to(dev)


class Sess:
    def __init__(s, m, j, net=None):
        r = Rec(m, j)
        s.r, s.U, s.j = r, r.U, j
        kind, lab = np.asarray(r.kind), np.asarray(r.label)
        i = np.where(kind == (0 if j < 5 else 3))[0]
        s.i = i[np.argsort(lab[i], kind='stable')]
        o = torch.as_tensor(s.i, device=dev)
        n = lambda x: ((x - x.mean(0)) / x.std(0).clamp_min(.05))[o]
        s.win = torch.stack([n(counts(r, *w)) for w in TW], 1)
        ii = torch.arange(r.n, device=dev).split(4096)
        s.fa = z_(torch.cat([feat(r, q, 250., 'A', (.4, 1.2, 2.5, 5, 10, 20, 40, 80), 150.) for q in ii]))[o]
        s.fb = z_(torch.cat([feat(r, q, 0., 'B', (.4, 1.2, 2.5, 5, 10, 20, 35), 50.) for q in ii]))[o]
        s.tot = n(counts(r, 0, 250))
        ae, be = vectors(load5('A', m, r.U), r)
        al, bl = vectors(load5('L', m, r.U), r)
        a, b, _ = compress(torch.cat([ae, .5 * al], 1), torch.cat([be, std(bl) * bl.std(0)], 1))
        s.a, s.b = a.to(dev)[o], b.to(dev)[o]
        if net is not None:
            s.a, s.b = bvec(m, j, r, s.i, net)
        s.u, s.v = balance(s.a, s.b)

    def permute(s, perm):
        q = (4 * torch.as_tensor(perm, device=dev)[:, None] + torch.arange(4, device=dev)).reshape(-1)
        for k in ('win', 'fa', 'fb', 'tot', 'a', 'b', 'u', 'v'):
            setattr(s, k, getattr(s, k)[q])


def walks(nx, pv, n=60):
    step = lambda cur, st: torch.where(cur >= 0, st.reshape(-1)[cur.clamp_min(0)] + (cur.clamp_min(0) // G) * G * (st.reshape(-1)[cur.clamp_min(0)] >= 0), torch.full_like(cur, -1))
    out = []
    for st in (pv, nx):
        c = [torch.arange(NS, device=dev)]
        for _ in range(n):
            c.append(step(c[-1], st))
        out.append(c)
    return out


def soft(F, w, i):
    """expected feature at every position"""
    F = F.flatten(1)
    return torch.cat([(F[q] * p[:, :, None]).sum(1) for p, q in zip(w.split(1374), i.split(1374))])


def side_context(s, w, i, W, side):
    """predictors from one side; w, i [position, K]: who sits there"""
    near = soft(s.fa if side == 0 else s.fb, w, i)
    win = soft(s.win[:, 2:] if side == 0 else s.win[:, 1:], w, i)
    tot = soft(s.tot, w, i)
    get = lambda F, q: F[q.clamp_min(0)] * (q >= 0)[:, None]
    f = [get(near, W[1]), get(win, W[1]), get(tot, W[2]), get(tot, W[3])]
    for q in ((4, 5, 6), (7, 8, 9, 10, 11, 12)):
        c = sum((W[k] >= 0).float() for k in q).clamp_min(1)[:, None]
        f.append(sum(get(tot, W[k]) for k in q) / c**.5)
    acc = [torch.zeros_like(tot) for _ in range(5)]
    cnt = [torch.zeros(NS, 1, device=dev) for _ in range(5)]
    for d in range(1, 61):
        ok, v = (W[d] >= 0).float()[:, None], get(tot, W[d])
        for k, g in enumerate((float(13 <= d <= 30), float(d > 30), np.exp(-d / 2), np.exp(-d / 6), np.exp(-d / 20))):
            if g > 1e-3:
                acc[k] += float(g) * v
                cnt[k] += float(g)**2 * ok
    f += [(2. if k > 1 else 1.) * acc[k] / cnt[k].clamp_min(1e-3)**.5 for k in range(5)]
    return torch.cat(f, 1)


class Linear:
    """trial at a position = left context + right context + response of the character + noise"""

    def __init__(self, S, places, W, resp, lam=1e5):
        A = B = yy = 0
        self.parts = []
        for s, (pos, t) in zip(S, places):
            w, i = torch.zeros(NS, 1, device=dev), torch.zeros(NS, 1, dtype=torch.long, device=dev)
            w[pos, 0], i[pos, 0] = 1., t
            C = torch.cat([side_context(s, w, i, W[k], k) for k in (0, 1)], 1)
            R, n = resp
            g = pos % G
            own = (R[g] - s.win[t].flatten(1)) / (n - 1) * 2
            X, Y = torch.cat([C[pos], own], 1), s.win[t].flatten(1)
            A, B = A + (X.T @ X).cpu().double(), B + (X.T @ Y).cpu().double()
            self.parts.append((X.cpu(), Y.cpu()))
            self.dc = C.shape[1] // 2
        self.dl = side_context(S[0], w, i, W[0], 0).shape[1]
        self.W = torch.linalg.solve(A + lam * torch.eye(len(A), dtype=torch.double), B).float().to(dev)
        E = torch.cat([y.to(dev) - x.to(dev) @ self.W for x, y in self.parts])
        self.parts = None
        C = (E.T @ E / len(E)).cpu().double()
        e, v = torch.linalg.eigh(C + .02 * torch.eye(len(C), dtype=torch.double))
        self.H = (v @ torch.diag(e**-.5) @ v.T).float().to(dev)
        self.WL, self.WR, self.Wr = self.W[:self.dl] @ self.H, self.W[self.dl:-Y.shape[1]] @ self.H, self.W[-Y.shape[1]:] @ self.H

    def white(self, s):
        y = s.win.flatten(1) @ self.H
        return (y / ((1 + y.pow(2).mean(1, keepdim=True)) / 2).sqrt()).clamp(-3, 3)


def hard_places(J, names, m, j, thr=.8):
    post = torch.as_tensor(J['post'][names.index(f'{m}_{j}')], device=dev)
    f, k = post.max(1)  # [G, pass]
    pos = torch.where(f.T.reshape(-1) > thr)[0]
    return pos, 4 * (pos % G) + k.T.reshape(-1)[pos]


def known_scores(s, pos, t, W, lin, mur, pick):
    """three score parts of the trials t[pick] against all characters at their own pass, everybody else in place"""
    w, i = torch.zeros(NS, 1, device=dev), torch.zeros(NS, 1, dtype=torch.long, device=dev)
    w[pos, 0], i[pos, 0] = 1., t
    muL, muR = side_context(s, w, i, W[0], 0) @ lin.WL, side_context(s, w, i, W[1], 1) @ lin.WR
    y = lin.white(s)[t[pick]]
    ps = pos[pick] // G
    bias = -.5 * (muL**2).sum(1) - .5 * (muR**2).sum(1) - (muL * muR).sum(1) - ((muL + muR) * mur.repeat(P, 1)).sum(1)
    gs = y @ (muL + muR).T + bias
    out = torch.zeros(3, len(pick), G, device=dev)
    for p in range(P):
        k = torch.where(ps == p)[0]
        q = torch.arange(p * G, (p + 1) * G, device=dev)
        out[0, k] = gs[k][:, q]
        L, R = W[0][1][q], W[1][1][q]
        for d, (nb, A, B, u, v) in enumerate(((L, s.b, s.a, s.v, s.u), (R, s.a, s.b, s.u, s.v))):
            o = i[nb.clamp_min(0), 0]
            on = (nb >= 0) & (w[nb.clamp_min(0), 0] > 0)
            out[1 + d, k] = torch.log(((A[t[pick][k]] @ B[o].T + u[t[pick][k]][:, None] + v[o]).clamp(-20, 14).exp()) + .02) * on
    return out, pos[pick] % G


def main():
    m, js, chain = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    opt = dict(q.split('=') for q in sys.argv[4:])
    rounds, K, cap, NC = int(opt.get('rounds', 16)), int(opt.get('K', 12)), float(opt.get('cap', .2)), int(opt.get('NC', 200))
    t0 = time.time()
    J = np.load(OUT / f'joint_{chain}.npz')
    names = [str(q) for q in J['names']]
    jj, jp = J['j'], J['p'].astype('f4')
    nx = torch.as_tensor(np.where(jp > .5, jj, -1), device=dev)
    pv = torch.full_like(nx, -1)
    for p in range(P):
        g = torch.where(nx[p] >= 0)[0]
        pv[p, nx[p, g]] = g
    W = walks(nx, pv)
    use = [j for j in (1, 2, 3, 4) if j != js]
    net = opt.get('net')
    net = None if net is None else '' if net == '-' else net
    S = [Sess(m, j, net if j == use[-1] else None) for j in use]
    places = [hard_places(J, names, m, j) for j in use]
    R = sum(s.win.flatten(1).reshape(G, 4, -1).sum(1) for s in S)
    print(f'{m}_{js}: learning from sessions {use} | {time.time()-t0:.0f}s', flush=True)
    # weights: model without the last labelled session, judged there
    R1 = R - S[-1].win.flatten(1).reshape(G, 4, -1).sum(1)
    l1 = Linear(S[:-1], places[:-1], W, (R1, 4 * (len(S) - 1)))
    pos, t = places[-1]
    pick = torch.as_tensor(np.random.default_rng(0).permutation(len(pos))[:2500], device=dev)
    Q, c = known_scores(S[-1], pos, t, W, l1, R1 / (4 * (len(S) - 1)) * 2 @ l1.Wr, pick)
    Q, c = Q.cpu(), c.cpu()
    ar = torch.arange(len(c))
    nat = lambda w: (torch.log_softmax(torch.tensordot(w, Q, 1), 1)[ar, c]).mean() + np.log(G)
    w = torch.tensor([.5, .6, .6], requires_grad=True)
    o = torch.optim.LBFGS([w], max_iter=40, line_search_fn='strong_wolfe')

    def cl():
        o.zero_grad()
        l = -nat(w)
        l.backward()
        return l
    o.step(cl)
    w = w.detach()
    alone = [round(max(float(nat(torch.eye(3)[k] * q)) for q in (.3, .5, .7, 1.)), 2) for k in range(3)]
    print(f'  unseen session {use[-1]}, neighbours known: nats context, previous, next {alone}; together {float(nat(w)):.2f}; weights {np.round(w.numpy(), 2)} | {time.time()-t0:.0f}s', flush=True)
    wg, wi, wo = [float(q) * float(opt.get('gain', 1)) for q in w]
    if 'noctx' in opt:
        wg = 0.
        wi = wo = .95
    lin = Linear(S, places, W, (R, 4 * len(S)))
    mur = (R / (4 * len(S)) * 2) @ lin.Wr
    del S, l1, Q
    torch.mps.empty_cache()
    # ---- query session ----
    s = Sess(m, js, net)
    true = None
    if js < 5:
        perm = np.random.default_rng(js).permutation(G)
        s.permute(perm)
        true = torch.as_tensor(perm, device=dev)
    if 'sim' in opt:
        z = float(opt['sim'])
        torch.manual_seed(1)
        em = z * torch.randn(G, G, device=dev)
        em[torch.arange(G, device=dev), true] += z * z
    else:
        em = torch.as_tensor(np.load(OUT / opt.get('start', f't2_em_{m}.npy')), device=dev).float()
    if 'ctl' in opt:  # shuffled order: every link points to a random character
        q = np.random.default_rng(0)
        nx = torch.as_tensor(np.stack([q.permutation(G) for _ in range(P)]), device=dev)
        pv = torch.stack([n.argsort() for n in nx])
        W = walks(nx, pv)
    em = torch.log(sink(em * float(opt.get('hot', 1))) + 1e-7)
    em_full, held = em, None
    if 'hold' in opt:  # label-free check: hide the image evidence of some groups, later ask it whether the order named them well
        held = torch.as_tensor(np.random.default_rng(11).permutation(G)[:int(float(opt['hold']) * G)], device=dev)
        em = em.clone()
        em[held] = -np.log(G)
    ref = em_full if js < 5 else torch.as_tensor(np.load(OUT / f't2_em_{m}.npy'), device=dev)  # always our own images as the judge
    q_ = torch.softmax(ref, 1)

    def check(R):
        if held is None:
            return ''
        r = R[held] / R[held].sum(1, keepdim=True)
        b = float(torch.log2(G * (r * q_[held]).sum(1) + 1e-3).mean())
        z = float(torch.log2(G * (r * q_[held[torch.randperm(len(held), device=dev)]]).sum(1) + 1e-3).mean())
        return f'| held-out groups: agreement with their images {b:.2f} bits (shuffled {z:.2f}), certainty {float(r.amax(1).mean()):.2f}' + ('' if true is None else f', right {100 * float((r.argmax(1) == true[held]).float().mean()):.1f}%')
    acc = lambda R: '' if true is None else f'named right {100 * float((R.argmax(1) == true).float().mean()):.1f}%'
    y = lin.white(s)
    dy = torch.cat([std(counts(s.r, 0, 125)), std(counts(s.r, 125, 250))], 1)[torch.as_tensor(s.i, device=dev)]
    if js < 5:
        dy = dy[(4 * true[:, None] + torch.arange(4, device=dev)).reshape(-1)]
    f = torch.arange(T, device=dev) // 4 % 4
    ll = torch.zeros(T, P, device=dev)
    d0 = float(opt.get('d0', 0))  # label-free drift estimate (drift5.py) as a start and as an anchor
    if d0:
        l0 = np.load(OUT / f'drift5_{m}_{js}.npy')
        l0 = l0[perm] if js < 5 else l0
        l0 = torch.log_softmax(torch.as_tensor(l0, device=dev).float().reshape(T, P), 1)
        ll = l0.clone()
    Obs = Ibs = None
    bias = torch.zeros(G, P, device=dev)
    LG = em
    tt = torch.arange(T, device=dev).reshape(G, 1, 4).expand(G, NC, 4)
    L1, R1 = W[0][1].reshape(P, G), W[1][1].reshape(P, G)
    for it in range(rounds):
        cand = LG.topk(NC, 1).indices
        ix = cand[:, :, None].expand(G, NC, 4)
        if Obs is None:
            Oc = Ic = torch.zeros(G, NC, 4, P, device=dev)
        else:
            Oc, Ic = Obs[tt, ix].float(), Ibs[tt, ix].float()
        Wt = ll.reshape(G, 1, 4, P) + Oc + Ic + bias[ix]
        SS = sum(Wt[:, :, k][:, :, PM[:, k]] for k in range(4))
        LG = torch.full((G, G), -30., device=dev)
        LG.scatter_(1, cand, em.gather(1, cand) + lse(SS, 2) - np.log(120))
        Rm = sink(LG)
        Rc = Rm.gather(1, cand)
        marg = lambda S_: torch.stack([torch.stack([S_[:, :, PM[:, k] == p].sum(2) for p in range(P)], 2) for k in range(4)], 2)
        Jt = marg(torch.softmax(SS, 2)) * Rc[:, :, None, None]
        print(f'  round {it}: certainty {float(Rm.amax(1).mean()):.3f}, pass certainty {float(Jt.sum(1).amax(2).mean()):.2f} {acc(Rm)} {check(Rm)} | {time.time()-t0:.0f}s', flush=True)
        c_ = float(Rm.amax(1).mean())
        if it == 0 or c_ > top[0]:  # keep the round with the highest certainty
            top = (c_, it, Rm.half().cpu(), Jt.sum(1).cpu())
        if it == rounds - 1 or it > top[1] + 5:
            break
        if it >= 2 and cap > 0:  # drift, learned from the neighbour evidence only
            Wn = Wt - ll.reshape(G, 1, 4, P)
            PN = (marg(torch.softmax(sum(Wn[:, :, k][:, :, PM[:, k]] for k in range(4)), 2)) * Rc[:, :, None, None]).sum(1).reshape(T, P)
            PN = PN / PN.sum(1, keepdim=True)
            new = torch.zeros(T, P, device=dev)
            for h in range(4):
                a_, wt = f != h, PN[f != h]
                A = torch.cat([dy[a_], torch.ones(int(a_.sum()), 1, device=dev)], 1)
                H = (A.T @ A).cpu().double() + 1500 * torch.eye(A.shape[1], dtype=torch.double)
                B = torch.linalg.solve(H, (A.T @ (wt - wt.mean(0))).cpu().double()).float().to(dev)
                pr = (torch.cat([dy, torch.ones(T, 1, device=dev)], 1) @ B)[:, :4]
                e_, nk = pr[a_], wt.sum(0)
                mk = (wt.T @ e_) / nk[:, None]
                cv = ((e_.T @ e_) - (mk.T * nk) @ mk) / nk.sum()
                iv = torch.linalg.inv(cv.cpu().double() + 1e-6 * torch.eye(4, dtype=torch.double)).float().to(dev)
                new[f == h] = torch.log_softmax(-.5 * torch.einsum('tpd,de,tpe->tp', pr[:, None] - mk, iv, pr[:, None] - mk), 1)[f == h]
            claim = lambda c: float((torch.softmax(new * c, 1) * torch.log_softmax(new * c, 1)).sum(1).mean()) + np.log(P)
            c = max((float(torch.log((torch.softmax(new * q, 1) * PN * P).sum(1)).mean()), q) for q in (0., .25, .5, .75, 1., 1.5, 2., 3., 4., 6., 8.))[1]
            c_ = float(Rm.amax(1).mean())
            lim = cap if c_ < .35 else cap * 1.6 if c_ < .5 else cap * 2.5 if c_ < .7 else 9.
            while claim(c) > lim:
                c *= .85
            ll = torch.log_softmax(new * c + (d0 * l0 if d0 else 0), 1)
        occ = []
        for own in (Oc * wo, Ic * wi) if False else (Oc, Ic):  # 0: seen from the right neighbour's side (used for left contexts), 1: for right contexts
            tw, ti = [], []
            for p in range(P):
                wq = Jt[:, :, :, p] * torch.exp(-own[:, :, :, p].clamp(-10, 10))
                D = torch.zeros(T, G, device=dev)
                D.index_put_((tt.reshape(-1), ix.reshape(-1)), wq.reshape(-1), accumulate=True)
                e0 = torch.zeros(G, device=dev).index_add_(0, cand.reshape(-1), (Rc - Jt[:, :, :, p].sum(2)).clamp_min(0).reshape(-1))
                ww, q = (D / (D.sum(0) + e0 + 1e-6)).topk(K, 0)
                tw.append(ww.T)
                ti.append(q.T)
            occ.append((torch.stack(tw), torch.stack(ti)))
        muL = side_context(s, occ[0][0].reshape(NS, K), occ[0][1].reshape(NS, K), W[0], 0) @ lin.WL
        muR = side_context(s, occ[1][0].reshape(NS, K), occ[1][1].reshape(NS, K), W[1], 1) @ lin.WR
        bias = -wg * ((muL * muR).sum(1) + ((muL + muR) * mur.repeat(P, 1)).sum(1)).reshape(P, G).T
        nL, nR = -.5 * (muL**2).sum(1), -.5 * (muR**2).sum(1)
        On, In = torch.zeros(T, G, P, device=dev, dtype=torch.half), torch.zeros(T, G, P, device=dev, dtype=torch.half)
        for k in torch.arange(T, device=dev).split(916):
            Eo = (s.a[k] @ s.b.T + s.u[k][:, None] + s.v).clamp(-20, 14).exp()
            Ei = (s.b[k] @ s.a.T + s.v[k][:, None] + s.u).clamp(-20, 14).exp()
            for p in range(P):
                q = torch.arange(p * G, (p + 1) * G, device=dev)
                for E, (ow, oi), nb, M, wn, mu, nm in ((Ei, occ[0], L1[p], In, wi, muL, nL), (Eo, occ[1], R1[p], On, wo, muR, nR)):
                    x = (E[:, oi[p].reshape(-1)].reshape(len(k), G, K) * ow[p]).sum(2) + 1 - ow[p].sum(1)
                    x = torch.where(nb >= 0, torch.log(x[:, (nb - p * G).clamp_min(0)] + .02), torch.zeros((), device=dev))
                    x = wn * x + wg * (y[k] @ mu[q].T + nm[q])
                    if 'even' in opt:  # a pass as a whole must not attract trials of one brain state: only differences between its positions count
                        x = x - float(opt['even']) * (lse(x, 1)[:, None] - np.log(G))
                    M[k, :, p] = x.half()
        Obs = On if Obs is None else .3 * Obs + .7 * On
        Ibs = In if Ibs is None else .3 * Ibs + .7 * In
        del On, In
        torch.mps.empty_cache()
        LG = em.clone()
        for k in range(4):
            LG += lse(Obs[k::4].float() + Ibs[k::4].float() + ll[k::4][:, None] + bias, 2) - np.log(P)
    print(f'best round {top[1]}: certainty {top[0]:.3f} {acc(top[2].float().to(dev))}')
    np.savez(OUT / f"groups_{m}_{js}{opt.get('save', '')}.npz", R=top[2].numpy(), true=true.cpu().numpy() if true is not None else 0, passes=top[3].numpy(), trials=s.i)


if __name__ == '__main__':
    main()
