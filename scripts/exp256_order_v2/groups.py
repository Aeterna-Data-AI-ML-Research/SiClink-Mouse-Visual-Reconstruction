"""EXP256: Task 2 with the known order. A session gives 2,748 unlabelled groups of four trials (one character per group, four of its five passes).

Unknown: the character of every group (one-to-one) and the pass of every trial. Evidence: (1) template match of the group mean against the character's
average response in the labelled sessions of the mouse, (2) neighbour networks along the recovered order, (3) after the first rounds drift and slow context.
Belief propagation; messages leave out the receiver's own contribution.

usage: groups.py mouse session chain_save [rounds] [templates from sessions, e.g. 123]
  session 5 = the real Task 2.  Sessions 1-4 = rehearsal: labels are hidden, groups shuffled, templates only from other sessions, and the labels are used
  only for the printed accuracy. (The chain itself was found with all eight labelled recordings.)
  random=1 as 6th argument: control with a shuffled order"""
import itertools
import sys
import time
import numpy as np
import torch
from nce import Rec, OUT, dev
from slow import counts
from nce5 import load5, vectors
from vec5 import compress
from passchain import G, P

PM = torch.as_tensor(list(itertools.permutations(range(P), 4)), device=dev)
TW = ((0, 25), (25, 50), (50, 100), (100, 150), (150, 200), (200, 250))


def lse(x, d):
    return torch.logsumexp(x, d)


def std(x):
    return (x - x.mean(0)) / x.std(0).clamp_min(.05)


def win(r):
    return torch.cat([std(counts(r, *w)) for w in TW], 1)


def sink(S, it=60):
    b = torch.zeros(S.shape[1], device=dev)
    for _ in range(it):
        a = -lse(S + b, 1)
        b = -lse(S + a[:, None], 0)
    return (S + a[:, None] + b).exp()


def templates(m, use):
    """average response of every character and the noise around it"""
    S, n, E = 0., 0., []
    for j in use:
        r = Rec(m, j)
        X = win(r)
        k = np.asarray(r.kind) == 0
        t = torch.as_tensor(np.asarray(r.label)[k], device=dev)
        x = X[torch.as_tensor(k, device=dev)]
        s = torch.zeros(G, x.shape[1], device=dev).index_add_(0, t, x)
        S, n = S + s, n + 4.
        E.append((x - (s[t] - x) / 3)[::3])
    E = torch.cat(E)
    C = (E.T @ E / len(E)).cpu().double() * .75
    return S / n, n, C


def template_score(X, q, mu, n, C):
    """log-likelihood [group, character] of group means; the characters' own spread enters as a prior (shrinks unreliable units)"""
    e, v = torch.linalg.eigh(C + .02 * torch.eye(len(C), dtype=torch.double))
    W = (v @ torch.diag(e**-.5) @ v.T).float().to(dev)
    y = torch.zeros(G, X.shape[1], device=dev).index_add_(0, q, X) / 4
    y, u = (y - y.mean(0)) @ W, (mu - mu.mean(0)) @ W
    cu = (u.T @ u / G).cpu().double() - torch.eye(len(C), dtype=torch.double) / n  # signal covariance
    e, v = torch.linalg.eigh(cu)
    e = e.clamp_min(1e-4)
    v = v.float().to(dev)
    e = e.float().to(dev)
    y, u = y @ v, u @ v
    # posterior of the true response given the template: mean k u, variance d; group mean = truth + noise / 4
    k = e / (e + 1 / n)
    d = e * (1 - k) + 1 / 4
    return y / d @ (k * u).T - .5 * ((k * u)**2 / d).sum(1)


if __name__ == '__main__':
    m, js, chain = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    rounds = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    use = [int(c) for c in sys.argv[5]] if len(sys.argv) > 5 and sys.argv[5] != '-' else [j for j in (1, 2, 3, 4) if j != js]
    ctl = 'ctl' in sys.argv
    t0 = time.time()
    J = np.load(OUT / f'joint_{chain}.npz')
    if ctl:
        g = np.random.default_rng(0)
        perm = g.permutation(G)
        J = dict(p=J['p'][:, perm], j=perm[J['j'][:, perm]] if False else J['j'][:, g.permutation(G)])
    qn = torch.as_tensor(J['p'].astype('f4'), device=dev).clamp(max=.995)  # [pass, G]: probability of the link to the next character
    nx = torch.as_tensor(J['j'], device=dev)
    pv, qp = torch.zeros_like(nx), torch.zeros_like(qn)
    for p in range(P):
        o = qn[p].argsort()
        pv[p, nx[p, o]], qp[p, nx[p, o]] = o, qn[p, o]
    r = Rec(m, js)
    kind, lab = np.asarray(r.kind), np.asarray(r.label)
    i = np.where(kind == (0 if js < 5 else 3))[0]
    i = i[np.argsort(lab[i], kind='stable')]
    true = None
    if js < 5:
        perm = np.random.default_rng(js).permutation(G)  # group number -> character, hidden from the solver
        i = i.reshape(G, 4)[perm].reshape(-1)
        true = torch.as_tensor(perm, device=dev)
    T = len(i)
    tr = torch.as_tensor(i, device=dev)
    grp = torch.arange(T, device=dev) // 4
    X = win(r)[tr]
    from tmpl import scores
    em = torch.log(sink(scores(X, grp, m, use, 1., .1, dims=100) * .35) + 1e-7)
    if js == 5 and (OUT / f't2_em_{m}.npy').exists() and '192' in sys.argv:
        em = torch.as_tensor(np.load(OUT / f't2_em_{m}.npy'), device=dev)
    opt = dict(q.split('=') for q in sys.argv if '=' in q)  # hot: sharpen the start, dstart: certainty needed before drift is learned, tr: transferred drift scale
    hot, dstart, trs = float(opt.get('hot', 1)), float(opt.get('dstart', 0)), float(opt.get('tr', 0))
    if 'sim' in opt:  # rehearsal only: artificial honest start of a chosen quality instead of the decoder
        z = float(opt['sim'])
        torch.manual_seed(1)
        em = z * torch.randn(G, G, device=dev)
        em[torch.arange(G, device=dev), true] += z * z
    em = torch.log(sink(em * hot) + 1e-7)
    acc = lambda S: '' if true is None else f'named right {100 * float((S.argmax(1) == true).float().mean()):.1f}%'
    print(f'{m}_{js}: templates from {use}: certainty {float(em.exp().amax(1).mean()):.2f} {acc(em)} | {time.time()-t0:.0f}s', flush=True)
    ne, nl = load5('A', m, r.U), load5('L', m, r.U)
    ae, be = vectors(ne, r)
    al, bl = vectors(nl, r)
    a, b, _ = compress(torch.cat([ae, .5 * al], 1), torch.cat([be, std(bl) * bl.std(0)], 1))
    a, b = a.to(dev)[tr], b.to(dev)[tr]
    v = torch.zeros(T, device=dev)
    for _ in range(6):
        u, ac = [], torch.full((T,), -torch.inf, device=dev)
        for k in torch.arange(T, device=dev).split(2748):
            M = a[k] @ b.T + v
            w = -lse(M, 1)
            u.append(w)
            ac = torch.logaddexp(ac, lse(M - v + w[:, None], 0))
        v = -ac
    u = torch.cat(u) + np.log(T)
    ll = torch.zeros(T, P, device=dev)  # drift, learned later
    if trs:
        import dtrans as dt
        JP = np.load(OUT / 'joint_t1.npz')
        nm = [str(q) for q in JP['names']]
        fx = torch.cat([dt.feats(m, j, 0)[0] for j in use])
        fy = torch.cat([torch.as_tensor(JP['post'][nm.index(f'{m}_{j}')]).reshape(-1, P).to(dev) for j in use])
        w = dt.fit(fx, fy / fy.sum(1, keepdim=True), .1)
        ft = (X.new_zeros(0),)
        fq = dt.feats(m, js, 0 if js < 5 else 3)[0]
        if js < 5:
            fq = fq.reshape(G, 4, -1)[perm].reshape(T, -1)
        ll = torch.log_softmax((fq @ w[:-1] + w[-1]) * trs, 1)
        ll_tr = ll
    NC = 200
    O = I = None
    prevR = None
    K = int(opt.get('K', 6))
    for it in range(rounds):
        # ---- characters considered for every group ----
        if O is None:
            LG = em
        cand = LG.topk(NC, 1).indices  # [group, NC]
        W0 = ll.reshape(G, 1, 4, P).expand(G, NC, 4, P)
        ix = cand[:, :, None].expand(G, NC, 4)
        if O is not None:
            tt = torch.arange(T, device=dev).reshape(G, 1, 4).expand(G, NC, 4)
            Oc, Ic = O[tt, ix].float(), I[tt, ix].float()
        else:
            Oc = Ic = torch.zeros(G, NC, 4, P, device=dev)
        W = W0 + Oc + Ic
        S = sum(W[:, :, k][:, :, PM[:, k]] for k in range(4))  # [group, cand, 120]
        lg = lse(S, 2) - np.log(120)
        LG = torch.full((G, G), -30., device=dev)
        LG.scatter_(1, cand, em.gather(1, cand) + lg)
        R = sink(LG)
        Rc = R.gather(1, cand)
        pi = torch.softmax(S, 2)
        Jt = torch.zeros(G, NC, 4, P, device=dev)
        for k in range(4):
            for p in range(P):
                Jt[:, :, k, p] = pi[:, :, PM[:, k] == p].sum(2)
        Jt = Jt * Rc[:, :, None, None]
        print(f'  round {it}: certainty {float(R.amax(1).mean()):.3f}, pass certainty {float(Jt.sum(1).amax(2).mean()):.2f} {acc(R)} | {time.time()-t0:.0f}s', flush=True)
        if it == rounds - 1:
            break
        # ---- learn drift from the trials whose pass is clear ----
        PP = Jt.sum(1).reshape(T, P)
        Sn = Oc + Ic  # same belief without the drift evidence: the drift is learned from this one only, otherwise it confirms itself
        pn = torch.softmax(sum(Sn[:, :, k][:, :, PM[:, k]] for k in range(4)), 2)
        PN = torch.stack([torch.stack([(pn[:, :, PM[:, k] == p].sum(2) * Rc).sum(1) for p in range(P)], 1) for k in range(4)], 1).reshape(T, P)
        PN = PN / PN.sum(1, keepdim=True)
        del Sn, pn
        if it >= 2 and float(R.amax(1).mean()) > dstart:
            y = torch.cat([std(counts(r, 0, 125)), std(counts(r, 125, 250))], 1)[tr]
            f = torch.arange(T, device=dev) // 4 % 4
            ll = torch.zeros(T, P, device=dev)
            for h in range(4):
                s, wt = f != h, (PN if 'co' in opt else PP)[f != h]
                A = torch.cat([y[s], torch.ones(int(s.sum()), 1, device=dev)], 1)
                H = (A.T @ A).cpu().double() + 1500 * torch.eye(A.shape[1], dtype=torch.double)
                B = torch.linalg.solve(H, (A.T @ (wt - wt.mean(0))).cpu().double()).float().to(dev)
                pr = torch.cat([y, torch.ones(T, 1, device=dev)], 1) @ B
                e_ = pr[s]  # Gaussian classes in the space of the five regression outputs (without the last, they sum to zero)
                e_, prf = e_[:, :4], pr[:, :4]
                nk = wt.sum(0)
                mk = (wt.T @ e_) / nk[:, None]
                cv = ((e_.T @ e_) - (mk.T * nk) @ mk) / nk.sum()
                iv = torch.linalg.inv(cv.cpu().double() + 1e-6 * torch.eye(4, dtype=torch.double)).float().to(dev)
                q = -.5 * torch.einsum('tpd,de,tpe->tp', prf[:, None] - mk, iv, prf[:, None] - mk)
                ll[f == h] = torch.log_softmax(q, 1)[f == h]
            if 'co' in opt:  # strength of the drift evidence: marginal likelihood of the neighbour evidence
                fit_ = [(float(torch.log((torch.softmax(ll * c, 1) * PN * P).sum(1)).mean()), c) for c in (0., .25, .5, .75, 1., 1.5, 2., 2.5, 3., 4., 5., 7., 10.)]
                claim = lambda q: float((torch.softmax(ll * q, 1) * torch.log_softmax(ll * q, 1)).sum(1).mean()) + np.log(P)
                c = max(fit_)[1]
                while claim(c) > float(opt.get('cap', 9)):  # labelled sessions of this mouse: a perfectly learned drift knows 0.3-0.6 nats
                    c *= .85
                ll = torch.log_softmax(ll * c * float(opt['co']), 1)
                print(f'      drift strength {c:.2f}', end='')
                if trs:
                    ll = torch.log_softmax(ll + ll_tr, 1)
        if js < 5 and 'names' in np.load(OUT / 'joint_t1.npz').files:  # rehearsal only: how much the drift evidence really knows
            if it == 0:
                JT = np.load(OUT / 'joint_t1.npz')
                tp = torch.as_tensor(JT['post'][[str(q) for q in JT['names']].index(f'{m}_{js}')][perm]).reshape(T, P).to(dev)
            nat = lambda L: float((tp * torch.log_softmax(L, 1)).sum(1).mean()) + np.log(P)
            print(f'      drift evidence {nat(ll):.3f} nats, claims {float((torch.softmax(ll, 1) * torch.log_softmax(ll, 1)).sum(1).mean()) + np.log(P):.3f}; pass belief {nat(torch.log(PP / PP.sum(1, keepdim=True) + 1e-4)):.3f} nats', flush=True)
        # ---- who sits at every position, seen from the left (B) and from the right (F) ----
        tt = torch.arange(T, device=dev).reshape(G, 1, 4).expand(G, NC, 4)
        occ = {}
        for name, own in (('F', Oc), ('B', Ic)):
            tw, ti, ma = [], [], []
            for p in range(P):
                w = Jt[:, :, :, p] * torch.exp(-own[:, :, :, p].clamp(-10, 10))
                D = torch.zeros(T, G, device=dev)
                D.index_put_((tt.reshape(-1), ix.reshape(-1)), w.reshape(-1), accumulate=True)
                empty = (Rc * (1 - Jt[:, :, :, p].sum(2) / Rc.clamp_min(1e-9)).clamp_min(0)).reshape(-1)
                e0 = torch.zeros(G, device=dev).index_add_(0, cand.reshape(-1), empty)
                z = D.sum(0) + e0 + 1e-6
                w, q = (D / z).topk(K, 0)
                tw.append(w.T)
                ti.append(q.T)
            occ[name] = torch.stack(tw), torch.stack(ti)  # [pass, G, K]
        # ---- messages for every trial at every position ----
        On, In = torch.zeros(T, G, P, device=dev, dtype=torch.half), torch.zeros(T, G, P, device=dev, dtype=torch.half)
        for k in torch.arange(T, device=dev).split(916):
            Eo = (a[k] @ b.T + u[k][:, None] + v).clamp(-20, 14).exp()
            Ei = (b[k] @ a.T + v[k][:, None] + u).clamp(-20, 14).exp()
            for p in range(P):
                w, q = occ['B'][0][p], occ['B'][1][p]
                M = (Eo[:, q.reshape(-1)].reshape(len(k), G, K) * w).sum(2) + 1 - w.sum(1)
                On[k, :, p] = torch.log(qn[p] * M[:, nx[p]] + 1 - qn[p] + 1e-4).half()
                w, q = occ['F'][0][p], occ['F'][1][p]
                M = (Ei[:, q.reshape(-1)].reshape(len(k), G, K) * w).sum(2) + 1 - w.sum(1)
                In[k, :, p] = torch.log(qp[p] * M[:, pv[p]] + 1 - qp[p] + 1e-4).half()
        O = On if O is None else (.3 * O + .7 * On)
        I = In if I is None else (.3 * I + .7 * In)
        del On, In
        torch.mps.empty_cache()
        # candidate list: best over all characters with the best pass of every trial (upper bound), then exact on the list
        LG = em.clone()
        for k in range(4):
            LG += lse(O[k::4].float() + I[k::4].float() + ll[k::4][:, None], 2) - np.log(P)
    np.savez(OUT / f"groups_{m}_{js}{'_ctl' if ctl else ''}.npz", R=R.half().cpu().numpy(), true=perm if js < 5 else 0, passes=Jt.sum(1).cpu().numpy(), trials=i)
