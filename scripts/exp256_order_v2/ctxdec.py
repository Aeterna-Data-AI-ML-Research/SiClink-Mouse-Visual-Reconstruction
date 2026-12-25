"""EXP256: name unknown trials once the order is known.

For every position the model predicts what the trial there should look like, from (1) the trials before and after it, (2) the character's average response
in other trials of the mouse. Ridge regression + Gaussian noise, trained on known trials. The log-likelihood of every unknown trial at every open position is
combined with the neighbour networks and the decoder; the few combination weights are fitted on known trials (repeat 3, which the decoder never saw).
Hidden repeats of a rehearsal are treated exactly like Task 3 and used only for the printed score.

usage: ctxdec.py joint_save vec_tag hide out_name [mice1|mice2|both] [rounds]"""
import sys
import time
import numpy as np
import torch
from nce import Rec, OUT, dev, z_, feat
from slow import counts
from passchain import G, P
from joint import T3

save, tag, frac, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
mice = ('mice1', 'mice2') if len(sys.argv) < 6 or sys.argv[5] == 'both' else (sys.argv[5],)
rounds = int(sys.argv[6]) if len(sys.argv) > 6 else 2
J = np.load(OUT / f'joint_{save}.npz')
names = [str(n) for n in J['names']]
TW = ((0, 25), (25, 50), (50, 100), (100, 150), (150, 200), (200, 250))
nx = torch.as_tensor(np.where(J['p'] > .5, J['j'], -1), device=dev)  # [pass, G]
pv = torch.full_like(nx, -1)
for p in range(P):
    g = torch.where(nx[p] >= 0)[0]
    pv[p, nx[p, g]] = g
NS = G * P  # position s = pass * G + character
walk = lambda cur, step: torch.where(cur >= 0, step.reshape(-1)[cur.clamp_min(0)] + (cur.clamp_min(0) // G) * G * (step.reshape(-1)[cur.clamp_min(0)] >= 0), torch.full_like(cur, -1))


def lse(x, d):
    return torch.logsumexp(x, d)


class Rcd:
    """one recording: features, position -> trial map"""

    def __init__(s, m, j):
        s.m, s.j = m, j
        r = Rec(m, j)
        s.U = r.U
        kind, lab = np.asarray(r.kind), np.asarray(r.label)
        i = np.where(kind == 0)[0]
        tr = i[np.argsort(lab[i], kind='stable')]
        t3 = np.where(kind == 2)[0]
        s.hid = np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[:int(frac * G)])
        s.full = np.r_[tr, t3]  # trial index used here: 4 g + k, then Task 3
        post = J['post'][names.index(f'{m}_{j}')].copy()
        post[s.hid, 3] = 0
        s.known = np.ones(4 * G, bool)
        s.known[4 * s.hid + 3] = False
        k, f = post.argmax(1), post.max(1)  # [G, pass]
        at = np.where(f > .5, 4 * np.arange(G)[:, None] + k, -1).T.reshape(-1)
        s.at_known = torch.as_tensor(at, device=dev)
        s.open_ = np.where(f.T.reshape(-1) <= .5)[0]  # positions without a known trial
        s.conf = torch.as_tensor(f.T.reshape(-1), device=dev)
        s.pool = np.r_[4 * G + np.arange(G), 4 * s.hid + 3]
        o = torch.as_tensor(s.full, device=dev)
        n = lambda x: ((x - x.mean(0)) / x.std(0).clamp_min(.05))[o]
        s.win = torch.stack([n(counts(r, *w)) for w in TW], 1)  # [trial, window, unit]
        ii = torch.arange(r.n, device=dev).split(4096)
        s.fa = z_(torch.cat([feat(r, q, 250., 'A', (.4, 1.2, 2.5, 5, 10, 20, 40, 80), 150.) for q in ii]))[o]
        s.fb = z_(torch.cat([feat(r, q, 0., 'B', (.4, 1.2, 2.5, 5, 10, 20, 35), 50.) for q in ii]))[o]
        s.tot = n(counts(r, 0, 250))
        z = np.load(OUT / f'tw{tag}_{m}_{j}.npz')
        s.a, s.b = (torch.as_tensor(z[q]).to(dev)[o] for q in 'ab')
        s.at = s.at_known.clone()


def fast_norm(x):
    N = len(x.a)
    v = torch.zeros(N, device=dev)
    for _ in range(6):
        u, acc = [], torch.full((N,), -torch.inf, device=dev)
        for i in torch.arange(N, device=dev).split(2748):
            M = x.a[i] @ x.b.T
            w = -lse(M + v, 1)
            u.append(w)
            acc = torch.logaddexp(acc, lse(M + w[:, None], 0))
        v = -acc
    x.u, x.v = torch.cat(u) + np.log(N), v


def context(x, pos):
    """predictors for positions pos from the neighbours in this recording [n, dims]; missing neighbours count as average (zero)"""
    def take(F, t):
        return torch.where((t >= 0).reshape(-1, *[1] * (F.ndim - 1)), F[t.clamp_min(0)], torch.zeros((), device=dev))
    at = lambda q: torch.where(q >= 0, x.at[q.clamp_min(0)], torch.full_like(q, -1))
    L, R = [pos], [pos]
    for _ in range(60):
        L.append(walk(L[-1], pv))
        R.append(walk(R[-1], nx))
    tl, tr = [at(q) for q in L], [at(q) for q in R]
    f = [take(x.fa, tl[1]), take(x.win[:, 2:], tl[1]).flatten(1), take(x.fb, tr[1]), take(x.win[:, 1:], tr[1]).flatten(1)]
    for side in (tl, tr):
        f += [take(x.tot, side[2]), take(x.tot, side[3])]
        for q in ((4, 5, 6), (7, 8, 9, 10, 11, 12)):
            c = sum((side[k] >= 0).float() for k in q).clamp_min(1)[:, None]
            f.append(sum(take(x.tot, side[k]) for k in q) / c**.5)
    acc = [torch.zeros(len(pos), x.U, device=dev) for _ in range(5)]  # averages over longer stretches of the order, both sides
    cnt = [torch.zeros(len(pos), 1, device=dev) for _ in range(5)]
    for side in (tl, tr):
        for d in range(1, 61):
            ok, v = (side[d] >= 0).float()[:, None], take(x.tot, side[d])
            for k, w in enumerate((float(13 <= d <= 30), float(d > 30), np.exp(-d / 2), np.exp(-d / 6), np.exp(-d / 20))):
                if w > 1e-3:
                    acc[k] += float(w) * v
                    cnt[k] += float(w)**2 * ok
    f += [(2. if k > 1 else 1.) * acc[k] / cnt[k].clamp_min(1e-3)**.5 for k in range(5)]
    return torch.cat(f, 1), tl[1], tr[1]


def char_means(X):
    """sum and number of known responses per character over the sessions of a mouse"""
    S, n = torch.zeros(G, len(TW), X[0].U, device=dev), torch.zeros(G, device=dev)
    for x in X:
        t = torch.as_tensor(np.where(x.known)[0], device=dev)
        S.index_add_(0, t // 4, x.win[t])
        n.index_add_(0, t // 4, torch.ones(len(t), device=dev))
    return S, n


def sinkhorn(S, cap, it=60):
    b = torch.zeros(S.shape[1], device=dev)
    for _ in range(it):
        a = -lse(S + b, 1)
        b = torch.minimum(torch.log(cap) - lse(S + a[:, None], 0), torch.full_like(b, 30.))
    return (S + a[:, None] + b).exp()


t0 = time.time()
for m in mice:
    X = [Rcd(m, j) for j in range(1, 5)]
    for x in X:
        fast_norm(x)
        n = f'{m}_{x.j}'
        test = np.load(T3 / f'post_hown_{m}_{x.j-1}.npy').astype('f4')
        x.held = np.load(T3 / f'post_f_all3_{m}_{x.j-1}.npy').astype('f4')
        x.em = torch.log(torch.as_tensor(np.concatenate([test, x.held[x.hid]]), device=dev) + 1e-7)
    S, cn = char_means(X)
    U = X[0].U
    for rnd in range(rounds):
        # ---- training set: known trials at their positions, 4 folds by character ----
        fold = torch.as_tensor(np.random.default_rng(7).permutation(G) % 4, device=dev)
        XX, YY, FF, KK = [], [], [], []
        for x in X:
            pos = torch.where((x.at_known >= 0) & (x.conf > .8))[0]
            t = x.at_known[pos]
            C, _, _ = context(x, pos)
            g = pos % G
            own = (S[g] - x.win[t]) / (cn[g] - 1).clamp_min(1)[:, None, None]
            XX.append(torch.cat([C, own.flatten(1) * 2], 1))
            YY.append(x.win[t].flatten(1))
            FF.append(fold[g])
            KK.append(torch.stack([torch.full_like(t, x.j - 1), pos, t]))
        XX, YY, FF, KK = torch.cat(XX), torch.cat(YY), torch.cat(FF), torch.cat(KK, 1)
        D = XX.shape[1]
        gram = [((XX[FF == f].T @ XX[FF == f]).cpu().double(), (XX[FF == f].T @ YY[FF == f]).cpu().double()) for f in range(4)]
        A, B = sum(q[0] for q in gram), sum(q[1] for q in gram)
        best = None
        for lam in ((5e4, 1e5, 2e5) if rnd == 0 else (lam0,)):
            eye = lam * torch.eye(D, dtype=torch.double)
            W = [torch.linalg.solve(A - gram[f][0] + eye, B - gram[f][1]).float().to(dev) for f in range(4)]
            E = torch.zeros_like(YY)
            for f in range(4):
                E[FF == f] = YY[FF == f] - XX[FF == f] @ W[f]
            r2 = 1 - float((E**2).sum() / (YY**2).sum())
            ld = float(torch.linalg.slogdet((E.T @ E / len(E)).cpu().double() + .02 * torch.eye(E.shape[1], dtype=torch.double))[1])
            if rnd == 0:
                print(f'   ridge {lam:.0e}: explained variance on unseen characters {r2:.4f}, log-determinant of the noise {ld:.1f}', flush=True)
            if best is None or ld < best[0]:
                best = (ld, lam, W, E, r2)
        _, lam0, W, E, r2 = best
        Wall = torch.linalg.solve(A + lam0 * torch.eye(D, dtype=torch.double), B).float().to(dev)
        Cv = (E.T @ E / len(E)).cpu().double()
        ev, vec = torch.linalg.eigh(Cv + .02 * torch.eye(len(Cv), dtype=torch.double))
        Wh = (vec @ torch.diag(ev**-.5) @ vec.T).float().to(dev)
        print(f'{m} round {rnd+1}: {len(XX)} known trials, {D} predictors, explained variance on unseen characters {r2:.3f} | {time.time()-t0:.0f}s', flush=True)

        def parts(x, trials, pos, Wt, em):
            """score components [component, trial, position]"""
            C, tl, tr = context(x, pos)
            g = pos % G
            own = S[g] / cn[g][:, None, None]
            mu = torch.cat([C, own.flatten(1) * 2], 1) @ Wt @ Wh
            y = (x.win[trials].flatten(1) @ Wh)
            y = (y / ((1 + y.pow(2).mean(1, keepdim=True)) / 2).sqrt()).clamp(-3, 3)
            gs = y @ mu.T - .5 * (mu**2).sum(1)
            f1 = (x.b[trials] @ x.a[tl.clamp_min(0)].T + x.v[trials][:, None] + x.u[tl.clamp_min(0)]).clamp(-8, 8) * (tl >= 0)
            f2 = (x.a[trials] @ x.b[tr.clamp_min(0)].T + x.u[trials][:, None] + x.v[tr.clamp_min(0)]).clamp(-8, 8) * (tr >= 0)
            return torch.stack([gs, f1, f2, em[:, g]])

        # ---- combination weights: known repeat-3 trials against 3,000 positions, cross-fitted model ----
        w = torch.tensor([.5, .3, .3, .7], requires_grad=True)
        Q, tgt = [], []
        rng = np.random.default_rng(1)
        for x in X:
            sel = torch.where((KK[0] == x.j - 1) & (KK[2] % 4 == 3) & (KK[2] < 4 * G))[0]
            for f in range(4):
                q = sel[FF[sel] == f]
                q = q[torch.as_tensor(rng.permutation(len(q))[:250], device=dev)]
                neg = torch.as_tensor(rng.permutation(NS)[:2500], device=dev)
                pos = torch.cat([KK[1, q], neg[~torch.isin(neg, KK[1, q])]])
                em = torch.log(torch.as_tensor(x.held[(KK[2, q] // 4).cpu().numpy()], device=dev) + 1e-7)
                keepS = S.clone()  # the character mean must not contain the trial that is being judged
                S.index_add_(0, KK[2, q] // 4, -x.win[KK[2, q]])
                cn.index_add_(0, KK[2, q] // 4, -torch.ones(len(q), device=dev))
                Q.append(parts(x, KK[2, q], pos, W[f], em).cpu())
                cn.index_add_(0, KK[2, q] // 4, torch.ones(len(q), device=dev))
                S.copy_(keepS)
                tgt.append(len(q))
        opt = torch.optim.LBFGS([w], max_iter=60, line_search_fn='strong_wolfe')

        def nat(w, only=None):
            o = []
            for c, n in zip(Q, tgt):
                M = torch.tensordot(w, c, 1)
                k = torch.arange(n)
                o.append((torch.log_softmax(M, 1)[k, k] + np.log(M.shape[1])).mean())
            return torch.stack(o).mean()

        def closure():
            opt.zero_grad()
            l = -nat(w) + .002 * (w**2).sum()
            l.backward()
            return l
        opt.step(closure)
        w = w.detach()
        single = [round(max(float(nat(torch.eye(4)[k] * c)) for c in (.3, .5, .7, 1.)), 2) for k in range(4)]
        print(f'   nats on known repeat-3 trials: context+response, before, after, decoder alone {single}; together {float(nat(w)):.2f} of {np.log(2700):.2f}; weights {np.round(w.numpy(), 2)}', flush=True)

        # ---- unknown trials against open positions ----
        res = []
        for x in X:
            trials, pos = torch.as_tensor(x.pool, device=dev), torch.as_tensor(x.open_, device=dev)
            M = torch.tensordot(w.to(dev), parts(x, trials, pos, Wall, x.em), 1)
            R = sinkhorn(M, torch.ones(len(pos), device=dev))
            C = torch.zeros(len(trials), G, device=dev).index_add_(1, pos % G, R)
            x.R = C / C.sum(1, keepdim=True)
            h = torch.as_tensor(x.hid, device=dev)
            if len(h):
                q = x.R[G:]
                res.append([float((q.argmax(1) == h).float().mean()), float(torch.log2(q[torch.arange(len(h), device=dev), h].clamp_min(1e-9)).mean()) + np.log2(G), float(q.amax(1).mean())])
            c, k = (R / R.sum(1, keepdim=True)).max(1)  # certain unknown trials become neighbours in the next round
            x.at = x.at_known.clone()
            x.at[pos[k[c > .6]]] = trials[c > .6]
            np.save(OUT / f'ctx_{out}_{m}_{x.j}.npy', x.R.half().cpu().numpy())
        if res:
            r = np.array(res)
            print(f'   HIDDEN trials named right {np.round(100*r[:,0],1)} mean {100*r[:,0].mean():.1f}% | bits {np.round(r[:,1],2)} mean {r[:,1].mean():.2f} | claimed certainty {np.round(r[:,2],2)} | {time.time()-t0:.0f}s', flush=True)
        print(f'   Task 3 certainty {np.round([float(x.R[:G].amax(1).mean()) for x in X], 2)}, open positions {[len(x.open_) for x in X]} for {[len(x.pool) for x in X]} trials', flush=True)
    del X
    torch.mps.empty_cache()
