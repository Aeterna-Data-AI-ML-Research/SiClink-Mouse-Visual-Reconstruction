"""EXP256: name unknown trials once the order is known, fifth version (ctxdec3.py + the solved Task 2 session as a fifth recording + eight-fold neighbour networks that also learn from the session itself, bnet2.py).

New against ctxdec.py: neighbour networks trained on recovered boundaries (bnet.py, never on the session they score) and soft neighbours: a position whose trial
is unknown contributes the average over its likely trials, weighted by a belief that leaves out what the receiving position itself said.
Hidden repeats of a rehearsal are treated exactly like Task 3 and used only for the printed score.

usage: ctxdec5.py joint_save hide out_name mouse [key=value ...]     net=TAG prefix of the bnet2 networks   s5=SUFFIX of the Task 2 solution   rounds=3   K=8"""
import sys
import time
import numpy as np
import torch
from nce import Rec, OUT, dev, z_, feat
from slow import counts
from passchain import G, P
from joint import T3
from groups2 import walks, side_context, TW, NS
from bnet import BNet, features, take
from bnet2 import FOLD, FOLDS, places
from vec5 import compress
from gcal import balance
from carry import tails, predictors


def lse(x, d):
    return torch.logsumexp(x, d)


def sinkhorn(S, it=60):
    b = torch.zeros(S.shape[1], device=dev)
    for _ in range(it):
        a = -lse(S + b, 1)
        b = torch.minimum(-lse(S + a[:, None], 0), torch.full_like(b, 30.))
    return (S + a[:, None] + b).exp()


def vecs(m, j, tag):
    """vectors of every fold's ensemble and of all of them together, rows as in features(): list of (a, b), the last one for unknown trials"""
    cache = OUT / f'bvec2_{tag}_{m}_{j}.npz'
    if not cache.exists():
        f, U, full = features(m, j)
        k, o, A, B = torch.arange(len(full), device=dev), dict(full=full), [], []
        for fold in range(FOLDS):
            fs = sorted(q for q in OUT.glob(f'bnet_{tag}f{fold}s*_{m}.pt') if not q.name.startswith('._'))
            assert fs, f'no networks for fold {fold}'
            a, b = [], []
            for q in fs:
                z = torch.load(q, map_location='cpu', weights_only=False)
                U_, na, nb, d, h, p, u = z['cfg']
                net = BNet(m, U_, na, nb, d, h, p, u).to(dev)
                net.load_state_dict(z['net'])
                net.eval()
                with torch.no_grad():
                    a.append(torch.cat([net.a(take(f, c)) for c in k.split(1024)]).cpu())
                    b.append(torch.cat([net.b(take(f, c)) for c in k.split(1024)]).cpu())
            a, b, keep = compress(torch.cat(a, 1) / len(fs), torch.cat(b, 1))
            o[f'a{fold}'], o[f'b{fold}'] = a.half().numpy(), b.half().numpy()
            A.append(a / FOLDS)
            B.append(b)
        a, b, k2 = compress(torch.cat(A, 1), torch.cat(B, 1))
        o['a'], o['b'] = a.half().numpy(), b.half().numpy()
        print(f'  {m}_{j}: {FOLDS} x {len(fs)} networks, compression keeps {keep:.4f} and {k2:.4f}', flush=True)
        np.savez(cache, **o)
    z = np.load(cache)
    return z['full'], [(torch.as_tensor(z[f'a{f}'].astype('f4')), torch.as_tensor(z[f'b{f}'].astype('f4'))) for f in range(FOLDS)] + [(torch.as_tensor(z['a'].astype('f4')), torch.as_tensor(z['b'].astype('f4')))]


class Rcd:
    def __init__(s, m, j, post, frac, tag, s5=''):
        s.m, s.j = m, j
        if j == 5:
            s.task2(m, s5)
            return
        r = Rec(m, j)
        s.U = r.U
        kind, lab = np.asarray(r.kind), np.asarray(r.label)
        i = np.where(kind == 0)[0]
        s.hid = np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[:int(frac * G)])
        s.full = np.r_[i[np.argsort(lab[i], kind='stable')], np.where(kind == 2)[0]]  # 4 g + k, then Task 3
        post = post.copy()
        post[s.hid, 3] = 0
        s.known = np.ones(4 * G, bool)
        s.known[4 * s.hid + 3] = False
        k, f = post.argmax(1), post.max(1)
        s.at = torch.as_tensor(np.where(f > .5, 4 * np.arange(G)[:, None] + k, -1).T.reshape(-1), device=dev)
        s.conf = torch.as_tensor(f.T.reshape(-1), device=dev)
        s.open_ = torch.where(s.at < 0)[0]
        s.pool = torch.as_tensor(np.r_[4 * G + np.arange(G), 4 * s.hid + 3], device=dev)
        o = torch.as_tensor(s.full, device=dev)
        n = lambda x: ((x - x.mean(0)) / x.std(0).clamp_min(.05))[o]
        s.win = torch.stack([n(counts(r, *w)) for w in TW], 1)
        ii = torch.arange(r.n, device=dev).split(4096)
        s.fa = z_(torch.cat([feat(r, q, 250., 'A', (.4, 1.2, 2.5, 5, 10, 20, 40, 80), 150.) for q in ii]))[o]
        s.fb = z_(torch.cat([feat(r, q, 0., 'B', (.4, 1.2, 2.5, 5, 10, 20, 35), 50.) for q in ii]))[o]
        s.tot = n(counts(r, 0, 250))
        full, s.sets = vecs(m, j, tag)
        assert (full == s.full).all()
        s.bal = {}
        s.use(FOLDS)
        s.occ = None

    def task2(s, m, s5):
        """the solved Task 2 session: more examples for the linear model and the character means"""
        r = Rec(m, 5)
        s.U = r.U
        lab = np.asarray(r.label)
        o = torch.as_tensor(np.argsort(lab, kind='stable'), device=dev)
        s.at = torch.as_tensor(places(m, 5, '', s5=s5).reshape(-1), device=dev)
        s.conf = (s.at >= 0).float()
        n = lambda x: ((x - x.mean(0)) / x.std(0).clamp_min(.05))[o]
        s.win = torch.stack([n(counts(r, *w)) for w in TW], 1)
        ii = torch.arange(r.n, device=dev).split(4096)
        s.fa = z_(torch.cat([feat(r, q, 250., 'A', (.4, 1.2, 2.5, 5, 10, 20, 40, 80), 150.) for q in ii]))[o]
        s.fb = z_(torch.cat([feat(r, q, 0., 'B', (.4, 1.2, 2.5, 5, 10, 20, 35), 50.) for q in ii]))[o]
        s.tot = n(counts(r, 0, 250))
        s.occ = None

    def use(s, f):
        """switch to the networks of one fold (FOLDS: all of them, for unknown trials)"""
        s.a, s.b = (q.to(dev) for q in s.sets[f])
        if f not in s.bal:
            s.bal[f] = balance(s.a, s.b)
        s.u, s.v = s.bal[f]

    def neighbours(s, K, bel=None):
        """who sits at every position: known trials, and the K likeliest unknown ones at open positions [side][w, i]"""
        w, i = torch.zeros(NS, K, device=dev), torch.zeros(NS, K, dtype=torch.long, device=dev)
        k = torch.where(s.at >= 0)[0]
        w[k, 0], i[k, 0] = 1., s.at[k]
        out = []
        for d in (0, 1):
            w_, i_ = w.clone(), i.clone()
            if bel is not None:
                q, t = bel[d].topk(K, 0)
                w_[s.open_], i_[s.open_] = q.T, s.pool[t.T]
            out.append((w_, i_))
        s.occ = out


def main():
    save, frac, out, m = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
    opt = dict(net='h', rounds=3, K=8, damp=.3, s5='')
    opt.update(q.split('=') for q in sys.argv[5:])
    K, damp = int(opt['K']), float(opt['damp'])
    t0 = time.time()
    J = np.load(OUT / f'joint_{save}.npz')
    names = [str(n) for n in J['names']]
    nx = torch.as_tensor(np.where(J['p'] > .5, J['j'], -1), device=dev)
    pv = torch.full_like(nx, -1)
    for p in range(P):
        g = torch.where(nx[p] >= 0)[0]
        pv[p, nx[p, g]] = g
    W = walks(nx, pv)
    X = [Rcd(m, j, J['post'][names.index(f'{m}_{j}')], frac, opt['net']) for j in range(1, 5)]
    S, cn = torch.zeros(G, 6 * X[0].U, device=dev), torch.zeros(G, device=dev)
    for x in X:
        test = np.load(T3 / f'post_hown_{m}_{x.j-1}.npy').astype('f4')
        x.held = np.load(T3 / f'post_f_all3_{m}_{x.j-1}.npy').astype('f4')
        x.em = torch.log(torch.as_tensor(np.concatenate([test, x.held[x.hid]]), device=dev) + 1e-7)
        t = torch.as_tensor(np.where(x.known)[0], device=dev)
        S.index_add_(0, t // 4, x.win[t].flatten(1))
        cn.index_add_(0, t // 4, torch.ones(len(t), device=dev))
        x.neighbours(K)
    if opt['s5'] != '-':
        x = Rcd(m, 5, None, 0, '', opt['s5'])
        x.neighbours(1)
        k = torch.where(x.at >= 0)[0]
        S.index_add_(0, k % G, x.win[x.at[k]].flatten(1))
        cn.index_add_(0, k % G, torch.ones(len(k), device=dev))
        print(f'  Task 2 session: {len(k)} trials placed')
        Y5 = X + [x]
    else:
        Y5 = X
    z = np.load(OUT / f't2_ad_{m}.npz')  # image embeddings of the two models that never saw repeat 3, and image-kernel components
    e = z['V'].shape[1] // int(z['nz'])
    V = torch.as_tensor(z['V'][:, e:3 * e].astype('f4'), device=dev)
    V = V - V.mean(0)
    ev, vec = torch.linalg.eigh((V.T @ V).cpu().double())
    V = V @ vec[:, -200:].float().to(dev)
    V = V / V.std(0).clamp_min(1e-6) * (ev[-200:].float().to(dev) / ev[-1].float()).sqrt() ** .5
    k_ = torch.as_tensor(z['k'].astype('f4'), device=dev)
    V = torch.cat([V, k_ / k_.std() * .5], 1) * 6
    T, nT, pS, pN, left = tails(Y5, W, S, cn)
    blocks = ('own', 'prev', 'tail', 'tail2', 'pos')
    scale = dict(own=2., prev=2., tail=2., tail2=2., pos=1.)

    def chars(pos, L=None, y=None):
        o = predictors(pos, W, S, cn, T, nT, pS, pN, L, y)
        return torch.cat([o[q] * scale[q] for q in blocks] + [V[pos % G]], 1)
    fold8 = torch.as_tensor(FOLD, device=dev)
    fold = fold8 % 4
    lam = None
    print(f'{m}: ready | {time.time()-t0:.0f}s', flush=True)
    for rnd in range(int(opt['rounds'])):
        # ---- linear model ----
        XX, YY, FF, KK = [], [], [], []
        for x in Y5:
            x.C = [side_context(x, *x.occ[d], W[d], d) for d in (0, 1)]
            pos, t, L = left[x.j - 1]
            g = pos % G
            XX.append(torch.cat([x.C[0][pos], x.C[1][pos], chars(pos, L, x.win[t].flatten(1))], 1))
            YY.append(x.win[t].flatten(1))
            FF.append(fold[g])
            KK.append(torch.stack([torch.full_like(t, x.j - 1), pos, t]))
        d1 = X[0].C[0].shape[1]
        d2 = d1 + X[0].C[1].shape[1]
        XX, YY, FF, KK = torch.cat(XX), torch.cat(YY), torch.cat(FF), torch.cat(KK, 1)
        gram = [((XX[FF == f].T @ XX[FF == f]).cpu().double(), (XX[FF == f].T @ YY[FF == f]).cpu().double()) for f in range(4)]
        A, B = sum(q[0] for q in gram), sum(q[1] for q in gram)
        best = None
        for lam_ in (1e5,):
            eye = lam_ * torch.eye(XX.shape[1], dtype=torch.double)
            Wf = [torch.linalg.solve(A - gram[f][0] + eye, B - gram[f][1]).float().to(dev) for f in range(4)]
            E = torch.zeros_like(YY)
            for f in range(4):
                E[FF == f] = YY[FF == f] - XX[FF == f] @ Wf[f]
            ld = float(torch.linalg.slogdet((E.T @ E / len(E)).cpu().double() + .02 * torch.eye(E.shape[1], dtype=torch.double))[1])
            if best is None or ld < best[0]:
                best = (ld, lam_, Wf, E)
        _, lam, Wf, E = best
        r2 = 1 - float((E**2).sum() / (YY**2).sum())
        Wall = torch.linalg.solve(A + lam * torch.eye(XX.shape[1], dtype=torch.double), B).float().to(dev)
        e, v = torch.linalg.eigh((E.T @ E / len(E)).cpu().double() + .02 * torch.eye(E.shape[1], dtype=torch.double))
        H = (v @ torch.diag(e**-.5) @ v.T).float().to(dev)
        n_known = len(XX)
        del XX, YY, E, gram, A, B
        torch.mps.empty_cache()

        def parts(x, trials, pos, Wt, em, ch):
            """[score part, trial, position] and the two one-sided Gaussian parts"""
            V_ = Wt @ H
            g = pos % G
            mL, mR, mr = x.C[0][pos] @ V_[:d1], x.C[1][pos] @ V_[d1:d2], ch @ V_[d2:]
            y = x.win[trials].flatten(1) @ H
            y = (y / ((1 + y.pow(2).mean(1, keepdim=True)) / 2).sqrt()).clamp(-3, 3)
            mu = mL + mR + mr
            gs = y @ mu.T - .5 * (mu**2).sum(1)
            side = [y @ q.T - .5 * (q**2).sum(1) for q in (mL, mR)]
            net = []
            for d, (F1, F2, u1, u2) in enumerate(((x.b, x.a, x.v, x.u), (x.a, x.b, x.u, x.v))):
                nb = W[d][1][pos]
                w, i = x.occ[d][0][nb.clamp_min(0)], x.occ[d][1][nb.clamp_min(0)]
                w = w * (nb >= 0)[:, None]
                f = 1 - w.sum(1).clamp(max=1.) + torch.zeros(len(trials), len(pos), device=dev)
                for k in range(w.shape[1]):
                    if float(w[:, k].max()) > 0:
                        f += w[:, k] * (F1[trials] @ F2[i[:, k]].T + u1[trials][:, None] + u2[i[:, k]]).clamp(-20, 12).exp()
                net.append(torch.log(f + 5e-4))
            return torch.stack([gs, net[0], net[1], em[:, g]]), side

        # ---- weights: known repeat-3 trials against 2,500 positions, cross-fitted ----
        w = torch.tensor([.5, .6, .6, .7], requires_grad=True)
        Q, tgt = [], []
        rng = np.random.default_rng(1)
        for x in X:
            sel = torch.where((KK[0] == x.j - 1) & (KK[2] % 4 == 3) & (KK[2] < 4 * G))[0]
            for f8 in range(FOLDS):
                f = f8 % 4
                x.use(f8)
                q = sel[fold8[KK[1, sel] % G] == f8]
                q = q[torch.as_tensor(rng.permutation(len(q))[:200], device=dev)]
                neg = torch.as_tensor(rng.permutation(NS)[:2500], device=dev)
                pos = torch.cat([KK[1, q], neg[~torch.isin(neg, KK[1, q])]])
                t = KK[2, q]
                em = torch.log(torch.as_tensor(x.held[(t // 4).cpu().numpy()], device=dev) + 1e-7)
                ch = chars(pos)
                at = torch.searchsorted(left[x.j - 1][0], KK[1, q])
                ch[:len(q)] = chars(KK[1, q], left[x.j - 1][2][at], x.win[t].flatten(1))  # nothing at the true position may contain the judged trial
                Q.append(parts(x, t, pos, Wf[f], em, ch)[0].cpu())
                tgt.append(len(q))

            x.use(FOLDS)

        def nat(w):
            o = []
            for c, n in zip(Q, tgt):
                M = torch.tensordot(w, c, 1)
                k = torch.arange(n)
                o.append((torch.log_softmax(M, 1)[k, k] + np.log(M.shape[1])).mean())
            return torch.stack(o).mean()
        o = torch.optim.LBFGS([w], max_iter=60, line_search_fn='strong_wolfe')

        def closure():
            o.zero_grad()
            l = -nat(w) + .002 * (w**2).sum()
            l.backward()
            return l
        o.step(closure)
        w = w.detach()
        single = [round(max(float(nat(torch.eye(4)[k] * c)) for c in (.3, .5, .7, 1.)), 2) for k in range(4)]
        print(f'round {rnd+1}: {n_known} known trials, explained variance {r2:.3f} | nats: context+response, before, after, decoder {single}; together {float(nat(w)):.2f} of 7.90; weights {np.round(w.numpy(), 2)}', flush=True)
        del Q

        # ---- unknown trials against open positions ----
        res = []
        wg, wi, wo, _ = w.tolist()
        for x in X:
            M, side = parts(x, x.pool, x.open_, Wall, x.em, chars(x.open_))
            net = [M[1].clone(), M[2].clone()]
            R = sinkhorn(torch.tensordot(w.to(dev), M, 1))
            msg = [wi * net[0] + wg * side[0], wo * net[1] + wg * side[1]]  # from the left neighbour, from the right neighbour
            bel = []
            for other in (1, 0):  # as a left neighbour (side 0) a position forgets what its right side told it
                B_ = R * torch.exp(-(msg[other] - msg[other].amax(0)).clamp(-12, 12))
                bel.append(B_ / B_.sum(0).clamp_min(1e-9) * R.sum(0).clamp(max=1.))
            if getattr(x, 'bel', None) is not None:
                bel = [(1 - damp) * a + damp * b for a, b in zip(bel, x.bel)]
            x.bel = bel
            x.neighbours(K, bel)
            C = torch.zeros(len(x.pool), G, device=dev).index_add_(1, x.open_ % G, R)
            x.R = C / C.sum(1, keepdim=True)
            h = torch.as_tensor(x.hid, device=dev)
            if len(h):
                q = x.R[G:]
                res.append([float((q.argmax(1) == h).float().mean()), float(torch.log2(q[torch.arange(len(h), device=dev), h].clamp_min(1e-9)).mean()) + np.log2(G), float(q.amax(1).mean())])
            np.save(OUT / f'ctx_{out}_{m}_{x.j}.npy', x.R.half().cpu().numpy())
        if res:
            r = np.array(res)
            print(f'   HIDDEN trials named right {np.round(100*r[:,0],1)} mean {100*r[:,0].mean():.1f}% | bits {np.round(r[:,1],2)} mean {r[:,1].mean():.2f} | claimed {np.round(r[:,2],2)} | {time.time()-t0:.0f}s', flush=True)
        print(f'   Task 3 certainty {np.round([float(x.R[:G].amax(1).mean()) for x in X], 3)} | {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
