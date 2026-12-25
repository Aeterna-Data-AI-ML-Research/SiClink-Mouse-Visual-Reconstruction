"""EXP256: name unknown trials once the order is known, seventh version (ctxdec6.py + a matching network, posnet.py, in the last round; ctxdec6.py = ctxdec5.py + the pass of every known trial is re-estimated every round and its uncertainty is kept; ctxdec5.py = ctxdec3.py + the solved Task 2 session as a fifth recording + eight-fold neighbour networks that also learn from the session itself, bnet2.py).

New against ctxdec.py: neighbour networks trained on recovered boundaries (bnet.py, never on the session they score) and soft neighbours: a position whose trial
is unknown contributes the average over its likely trials, weighted by a belief that leaves out what the receiving position itself said.
Hidden repeats of a rehearsal are treated exactly like Task 3 and used only for the printed score.

usage: ctxdec7.py joint_save hide out_name mouse [key=value ...]     net=TAG prefix of the bnet2 networks   s5=SUFFIX of the Task 2 solution   rounds=4   K=8   mix=.3 (weight of the earlier pass estimate)"""
import itertools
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
import posnet
from vec5 import compress
from gcal import balance
from carry import tails, predictors


def lse(x, d):
    return torch.logsumexp(x, d)


GAINS = (.85, 1., 1.15, 1.3, 1.5, 1.75)
PM4 = torch.as_tensor(list(itertools.permutations(range(P), 4)), device=dev)


def sinkhorn(S, o, it=60):
    """rows sum to 1, columns to the chance o that the position is open"""
    b, lo = torch.zeros(S.shape[1], device=dev), torch.log(o)
    for _ in range(it):
        a = -lse(S + b, 1)
        b = (lo - lse(S + a[:, None], 0)).clamp(max=30.)
    a = -lse(S + b, 1)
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
                    a_, b_, keep = compress(torch.cat([net.a(take(f, c)) for c in k.split(1024)]), torch.cat([net.b(take(f, c)) for c in k.split(1024)]))
                a.append(a_)
                b.append(b_)
                del net
            a, b, _ = compress(torch.cat(a, 1) / len(fs), torch.cat(b, 1))
            o[f'a{fold}'], o[f'b{fold}'] = a.half().numpy(), b.half().numpy()
            A.append(a / FOLDS)
            B.append(b)
        a, b, k2 = compress(torch.cat(A, 1), torch.cat(B, 1))
        o['a'], o['b'] = a.half().numpy(), b.half().numpy()
        print(f'  {m}_{j}: {FOLDS} x {len(fs)} networks, compression keeps {keep:.4f} and {k2:.4f}', flush=True)
        np.savez(cache, **o)
    z = np.load(cache)
    return z['full'], Lazy(z)


class Lazy:
    """vectors are read from disk when asked for"""

    def __init__(s, z):
        s.z = z

    def __getitem__(s, f):
        n = '' if f == FOLDS else str(f)
        return torch.as_tensor(s.z['a' + n].astype('f4')), torch.as_tensor(s.z['b' + n].astype('f4'))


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
        s.free = torch.zeros(G, 4, dtype=torch.bool, device=dev)
        s.free[torch.as_tensor(s.hid, device=dev), 3] = True  # rehearsal: not a known trial
        s.set_post(torch.as_tensor(post, device=dev).float())
        s.post0 = s.post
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

    def set_post(s, post):
        """[character, known trial, pass]"""
        s.post = post
        f, k = post.max(1)
        g = torch.arange(G, device=dev)[:, None]
        s.at = torch.where(f > .5, 4 * g + k, torch.full_like(k, -1)).T.reshape(-1)
        s.conf = f.T.reshape(-1)
        o = (1 - post.sum(1)).clamp(0, 1)
        s.o = o.T.reshape(-1)
        s.open_ = torch.where(s.o > .01)[0]
        w, k = post.topk(3, 1)  # who else could sit here
        s.kw, s.ki = w.permute(2, 0, 1).reshape(NS, 3), (4 * g[:, :, None] + k).permute(2, 0, 1).reshape(NS, 3)

    def recall(s):
        """last round's beliefs at the present open positions"""
        o, B = s.bel
        k = torch.full((NS,), -1)
        k[o] = torch.arange(len(o))
        k = k[s.open_.cpu()]
        return [torch.where(k >= 0, b[:, k.clamp_min(0)].float(), torch.zeros(())).to(dev) for b in B]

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
        if s.j == 5:
            s.occ = [((s.at >= 0).float()[:, None], s.at.clamp_min(0)[:, None])] * 2
            return
        out = []
        for d in (0, 1):
            w_, i_ = torch.zeros(NS, K, device=dev), torch.zeros(NS, K, dtype=torch.long, device=dev)
            if bel is not None:
                q, t = bel[d].topk(K, 0)
                w_[s.open_], i_[s.open_] = q.T, s.pool[t.T]
            out.append((torch.cat([s.kw, w_], 1), torch.cat([s.ki, i_], 1)))
        s.occ = out


def main():
    save, frac, out, m = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
    opt = dict(net='h', rounds=4, K=8, damp=.3, s5='', mix=.3, passes=1, gain=1, match=1, seeds=2, steps=400, d=48, h=128, q=12, p=.8, lr=1e-3, wd=1., gaps=0, neg=0, start='')
    opt.update(q.split('=') for q in sys.argv[5:])
    K, damp = int(opt['K']), float(opt['damp'])
    t0 = time.time()
    torch.manual_seed(0)
    J = np.load(OUT / f'joint_{save}.npz')
    names = [str(n) for n in J['names']]
    nx = torch.as_tensor(np.where(J['p'] > .5, J['j'], -1), device=dev)
    pv = torch.full_like(nx, -1)
    for p in range(P):
        g = torch.where(nx[p] >= 0)[0]
        pv[p, nx[p, g]] = g
    W = walks(nx, pv)
    st_ = np.load(OUT / f"passes_{opt['start']}_{m}.npz") if opt['start'] else None          # EXP259: passes judged by the networks (newpass.py); use with passes=0
    X = [Rcd(m, j, J['post'][names.index(f'{m}_{j}')] if st_ is None else st_[f'post{j}'], frac, opt['net']) for j in range(1, 5)]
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
    blocks = ('own', 'prev', 'tail', 'tail2', 'pos')
    scale = dict(own=2., prev=2., tail=2., tail2=2., pos=1.)

    def chars(pos, L=None, y=None):
        o = predictors(pos, W, S, cn, T, nT, pS, pN, L, y)
        return torch.cat([o[q] * scale[q] for q in blocks] + [V[pos % G]], 1)
    U = X[0].U
    c_ = torch.arange(U, device=dev)
    sidecols = lambda a, k: [(a + c_ * k + i) for i in range(k)] + [(a + U * k + i * U + c_) for i in range((4 if k == 8 else 5) + 9)]  # near features are stored unit by unit, the rest window by window
    dl = U * (8 + 4 + 9)
    cols = torch.cat(sidecols(0, 8) + sidecols(dl, 7) + [torch.arange(2 * dl, 2 * dl + 30 * U + V.shape[1], device=dev)])
    fold8 = torch.as_tensor(FOLD, device=dev)
    fold = fold8 % 4
    print(f'{m}: ready | {time.time()-t0:.0f}s', flush=True)
    for rnd in range(int(opt['rounds'])):
        T, nT, pS, pN, left = tails(Y5, W, S, cn)
        # ---- linear model ----
        # rows are made in chunks and never kept: the full table (50,000 x 10,000) does not fit next to everything else
        Y_, FF, KK = [], [], []
        for x in Y5:
            x.C = [side_context(x, *x.occ[d], W[d], d).half() for d in (0, 1)]
            pos, t, L = left[x.j - 1]
            Y_.append(x.win[t].flatten(1))
            FF.append(fold[pos % G])
            KK.append(torch.stack([torch.full_like(t, x.j - 1), pos, t]))
        d1 = X[0].C[0].shape[1]
        d2 = d1 + X[0].C[1].shape[1]
        n_ = [len(q) for q in Y_]
        YY, FF, KK = torch.cat(Y_), torch.cat(FF), torch.cat(KK, 1)
        del Y_

        def rows(want):
            """(indices, predictors) of the wanted known trials, 3,000 at a time"""
            at = 0
            for x, n in zip(Y5, n_):
                pos, t, L = left[x.j - 1]
                for q in torch.where(want[at:at + n])[0].split(3000):
                    y_ = x.win[t[q]].flatten(1)
                    yield at + q, torch.cat([x.C[0][pos[q]].float(), x.C[1][pos[q]].float(), chars(pos[q], L[q], y_)], 1)
                at += n
        lam = 1e5

        def ridge(want):  # single precision is enough: the ridge keeps the problem well conditioned
            A_ = B_ = 0
            for q, z_x in rows(want):
                A_, B_ = A_ + z_x.T @ z_x, B_ + z_x.T @ YY[q]
            A_, B_ = A_.cpu(), B_.cpu()
            torch.mps.empty_cache()
            A_.diagonal().add_(lam)
            return torch.cholesky_solve(B_, torch.linalg.cholesky(A_)).to(dev)
        Wf = [ridge(FF != f) for f in range(4)]
        Wall = ridge(FF >= 0)
        E, Mu = torch.zeros_like(YY), torch.zeros_like(YY)
        for f in range(4):
            for q, z_x in rows(FF == f):
                Mu[q] = z_x @ Wf[f]
                E[q] = YY[q] - Mu[q]
        r2 = 1 - float((E**2).sum() / (YY**2).sum())
        e, v = torch.linalg.eigh((E.T @ E / len(E)).cpu().double() + .02 * torch.eye(E.shape[1], dtype=torch.double))
        H = (v @ torch.diag(e**-.5) @ v.T).float().to(dev)
        n_known = len(YY)
        Mu = Mu @ H
        match_on = int(opt['match']) and rnd == int(opt['rounds']) - 1
        if match_on:
            some = torch.rand(len(YY), device=dev) < .12
            mX, sX = posnet.norm(torch.cat([z_x.half() for _, z_x in rows(some)]).float())
            fix = lambda z_: (((z_.float() - mX) / sX).clamp(-6, 6))[:, cols].half()
            XP = torch.cat([fix(z_x).cpu() for _, z_x in rows(FF >= 0)])  # rows() goes through the trials in order
        del YY, E
        torch.mps.empty_cache()

        def white(x, trials):
            y = x.win[trials].flatten(1) @ H
            return (y / ((1 + y.pow(2).mean(1, keepdim=True)) / 2).sqrt()).clamp(-3, 3)

        def nets(x, trials, pos):
            net = []
            for d, (F1, F2, u1, u2) in enumerate(((x.b, x.a, x.v, x.u), (x.a, x.b, x.u, x.v))):
                nb = W[d][1][pos]
                w, i = x.occ[d][0][nb.clamp_min(0)], x.occ[d][1][nb.clamp_min(0)]
                w = w * (nb >= 0)[:, None]
                f = 1 - w.sum(1).clamp(max=1.) + torch.zeros(len(trials), len(pos), device=dev)
                for k in range(w.shape[1]):
                    if float(w[:, k].max()) > 1e-3:
                        f += w[:, k] * (F1[trials] @ F2[i[:, k]].T + u1[trials][:, None] + u2[i[:, k]]).clamp(-20, 12).exp()
                net.append(torch.log(f + 5e-4))
            return net

        def parts(x, trials, pos, Wt, em, ch):
            """[score part, trial, position] and the two one-sided Gaussian parts"""
            V_ = Wt @ H
            g = pos % G
            mL, mR, mr = x.C[0][pos].float() @ V_[:d1], x.C[1][pos].float() @ V_[d1:d2], ch @ V_[d2:]
            y = white(x, trials)
            mu = mL + mR + mr
            gs = y @ mu.T - .5 * (mu**2).sum(1)
            side = [y @ q.T - .5 * (q**2).sum(1) for q in (mL, mR)]
            net = nets(x, trials, pos)
            return torch.stack([gs, net[0], net[1], em[:, g]]), side

        # ---- matching network on top of the known parts; every score it sees comes from networks without the character ----
        PN = []
        if match_on:
            data = []
            for x in X:
                x.ti = torch.cat([x.win.flatten(1), x.fa.reshape(-1, U, 8).transpose(1, 2).flatten(1), x.fb.reshape(-1, U, 7).transpose(1, 2).flatten(1)], 1).half()
                mine = torch.where(KK[0] == x.j - 1)[0]
                for f8 in range(FOLDS):
                    torch.mps.empty_cache()
                    x.use(f8)
                    k = mine[fold8[KK[1, mine] % G] == f8]
                    yw = white(x, KK[2, k])
                    of = torch.stack([yw @ Mu[k].T - .5 * (Mu[k]**2).sum(1), *nets(x, KK[2, k], KK[1, k])]).half().cpu()
                    data.append(dict(x=x, t=KK[2, k], p=XP[k.cpu()], f=f8 % 4, pas=(KK[1, k] // G).cpu().numpy(), off=of))
                x.use(FOLDS)
            del XP
            kw = dict(d=int(opt['d']), h=int(opt['h']), q=int(opt['q']), p=float(opt['p']))
            for f in range(4):
                PN.append([posnet.train2(data, U, 21, len(cols[:-V.shape[1]]) // U, V.shape[1], (float(w0[0]), float(w0[1]), float(w0[2])), f, steps=int(opt['steps']), lr=float(opt['lr']), wd=float(opt['wd']), seed=sd, **kw) for sd in range(int(opt['seeds']))])
                print('      network', f, 'on unseen characters, nats at network scale 0 .5 .75 1 1.25:', np.round(posnet.heldout2(PN[-1], data, f), 3), f'| {time.time()-t0:.0f}s', flush=True)
            del data
        if 'Mu' in dir():
            del Mu

        def pfeat(x, pos, ch):
            return fix(torch.cat([x.C[0][pos], x.C[1][pos], ch.half()], 1))

        def match(ns, x, trials, pf):
            return sum(posnet.embed(n, x.ti[trials], 't') @ posnet.embed(n, pf, 'p').T for n in ns) / len(ns)

        # ---- weights: known repeat-3 trials against 2,500 positions, cross-fitted ----
        w = torch.tensor([.5, .6, .6, .7, .8][:5 if match_on else 4], requires_grad=True)
        Q, tgt = [], []
        rng = np.random.default_rng(1)
        for x in X:
            sel = torch.where((KK[0] == x.j - 1) & (KK[2] % 4 == 3) & (KK[2] < 4 * G))[0]
            sel = sel[x.conf[KK[1, sel]] > .985]  # a misplaced trial would only teach the weights to be timid
            for f8 in range(FOLDS):
                f = f8 % 4
                torch.mps.empty_cache()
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
                M = parts(x, t, pos, Wf[f], em, ch)[0]
                if match_on:
                    M = torch.cat([M, match(PN[f], x, t, pfeat(x, pos, ch))[None]])
                Q.append(M.cpu())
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
        w0 = w
        single = [round(max(float(nat(torch.eye(len(w))[k] * c)) for c in (.3, .5, .7, 1.)), 2) for k in range(len(w))]
        print(f'round {rnd+1}: {n_known} known trials, explained variance {r2:.3f} | nats: context+response, before, after, decoder {single}; together {float(nat(w)):.2f} of 7.90; weights {np.round(w.numpy(), 2)}', flush=True)
        del Q

        if int(opt['neg']) and match_on:  # EXP258: the most convincing wrong gaps of every known trial, for training arnet.py (scores never contain the judged trial's character fold)
            for x in X:
                T_, P_, N_, S_, A_ = [], [], [], [], []
                every = torch.where(x.at >= 0)[0]
                near = torch.stack([W[d][s_] for d in (0, 1) for s_ in range(1, 42)], 1)  # places whose surroundings hold the trial itself
                for f8 in range(FOLDS):
                    torch.mps.empty_cache()
                    x.use(f8)
                    f = f8 % 4
                    q_all = torch.where((KK[0] == x.j - 1) & (KK[2] < 4 * G) & (fold8[KK[1] % G] == f8))[0]
                    q_all = q_all[x.conf[KK[1, q_all]] > .95]
                    ch_all = chars(every)
                    for q in q_all.split(700):
                        t, true = KK[2, q], KK[1, q]
                        at = torch.searchsorted(left[x.j - 1][0], true)
                        ct = chars(true, left[x.j - 1][2][at], x.win[t].flatten(1))
                        em0 = torch.zeros(len(q), G, device=dev)
                        sc = []
                        for ps_, ch_ in ((true, ct), (every, ch_all)):
                            M = parts(x, t, ps_, Wf[f], em0, ch_)[0]
                            M = torch.cat([M, match(PN[f], x, t, torch.cat([pfeat(x, a_, b_) for a_, b_ in zip(ps_.split(1000), ch_.split(1000))]))[None]])
                            sc.append(torch.tensordot(w.to(dev), M, 1))
                            del M
                        S0 = sc[0].diagonal()
                        S1 = sc[1]
                        S1[(every[None] % G) == (true[:, None] % G)] = -1e9
                        bad = torch.zeros(len(q), NS, dtype=torch.bool, device=dev)
                        nn_ = near[true]
                        bad.scatter_(1, nn_.clamp_min(0), nn_ >= 0)
                        S1[bad[:, every]] = -1e9
                        v_, i_ = S1.topk(96, 1)
                        T_.append(t.cpu()), P_.append(true.cpu()), N_.append(every[i_].cpu()), S_.append(v_.cpu()), A_.append(S0.cpu())
                x.use(FOLDS)
                np.savez(OUT / f'neg_{out}_{m}_{x.j}.npz', t=torch.cat(T_).numpy(), pos=torch.cat(P_).numpy(), neg=torch.cat(N_).numpy().astype('i2'), sneg=torch.cat(S_).numpy(), strue=torch.cat(A_).numpy())
                print(f'   {m}_{x.j}: wrong gaps of {sum(map(len, T_))} known trials saved; the right gap beats all others for {float((torch.cat(A_) > torch.cat(S_)[:, 0]).float().mean()):.3f} | {time.time()-t0:.0f}s', flush=True)

        # ---- which pass does every known trial belong to? ----
        wg, wi, wo = w.tolist()[:3]
        if int(opt['passes']):
            say = []
            for x in X:
                LL = torch.zeros(G, 4, P, device=dev)
                Lx = torch.zeros(4 * G + G, x.win[0].numel(), device=dev)  # leftovers that entered the means of tails()
                here = torch.full((5 * G,), -1, device=dev)
                p_, t_, l_ = left[x.j - 1]
                Lx[t_], here[t_] = l_, p_
                for f8 in range(FOLDS):
                    torch.mps.empty_cache()
                    x.use(f8)
                    g = torch.where(fold8 == f8)[0]
                    pos = (torch.arange(P, device=dev)[:, None] * G + g).reshape(-1)  # [pass, character]
                    own = (4 * g[:, None] + torch.arange(4, device=dev)).reshape(-1)  # [character, trial]
                    smp = torch.as_tensor(rng.permutation(np.where(x.known)[0])[:1500], device=dev)
                    smp = smp[fold8[smp // 4] != f8]
                    V_ = Wf[f8 % 4] @ H
                    side = x.C[0][pos].float() @ V_[:d1] + x.C[1][pos].float() @ V_[d1:d2]
                    mu = side + chars(pos) @ V_[d2:]
                    net = nets(x, torch.cat([smp, own]), pos)
                    y = white(x, smp)
                    b = lse(wg * (y @ mu.T - .5 * (mu**2).sum(1)) + wi * net[0][:len(smp)] + wo * net[1][:len(smp)], 0) - np.log(len(smp))
                    y = white(x, own)
                    for p in range(P):
                        q = (p * G + g)[:, None].expand(-1, 4).reshape(-1)
                        at_ = p * len(g) + torch.arange(len(g), device=dev)[:, None].expand(-1, 4).reshape(-1)
                        on = (here[own] == q).float()[:, None]
                        o_ = predictors(q, W, S, cn, T, nT, pS, pN, Lx[own] * on, x.win[own].flatten(1), here=on)
                        m_ = side[at_] + torch.cat([o_[z] * scale[z] for z in blocks] + [V[q % G]], 1) @ V_[d2:]
                        k = len(smp) + torch.arange(len(own), device=dev)
                        LL[g, :, p] = (wg * ((y * m_).sum(1) - .5 * (m_**2).sum(1)) + wi * net[0][k, at_] + wo * net[1][k, at_] - b[at_]).reshape(-1, 4)
                LL += float(opt['mix']) * torch.log(x.post0.clamp_min(1e-4))
                LL[x.free] = 0
                sc = torch.softmax(sum(LL[:, k][:, PM4[:, k]] for k in range(4)), 1)
                new = torch.stack([torch.stack([sc[:, PM4[:, k] == p].sum(1) for p in range(P)], 1) for k in range(4)], 1)
                new[x.free] = 0
                kn = ~x.free
                say.append([float(x.post[kn].amax(1).mean()), float(new[kn].amax(1).mean()), float((x.post[kn].argmax(1) != new[kn].argmax(1)).float().mean())])
                x.next_post = new
            x.use(FOLDS)
            print(f'   pass certainty {np.round([q[0] for q in say], 3)} -> {np.round([q[1] for q in say], 3)}, moved {np.round([q[2] for q in say], 3)} | {time.time()-t0:.0f}s', flush=True)
        # ---- unknown trials against open positions ----
        res, gn = [], []
        for x in X:
            if int(opt['passes']):  # contexts of this round were built with the old passes; only the open positions move now
                x.set_post(x.next_post)
            M, side = parts(x, x.pool, x.open_, Wall, x.em, chars(x.open_))
            if match_on:
                M = torch.cat([M, match([n for q in PN for n in q], x, x.pool, torch.cat([pfeat(x, q, chars(q)) for q in x.open_.split(1000)]))[None]])
            net = [M[1].clone(), M[2].clone()]
            R = sinkhorn(torch.tensordot(w.to(dev), M, 1) * float(opt['gain']), x.o[x.open_])
            if len(x.hid):
                for q_ in GAINS:
                    r_ = sinkhorn(torch.tensordot(w.to(dev), M, 1) * q_, x.o[x.open_])
                    r_ = torch.zeros(len(x.pool), G, device=dev).index_add_(1, x.open_ % G, r_)[G:]
                    gn.append(float(torch.log2(r_[torch.arange(len(r_), device=dev), torch.as_tensor(x.hid, device=dev)].clamp_min(1e-9)).mean()) + np.log2(G))
            msg = [wi * net[0] + wg * side[0], wo * net[1] + wg * side[1]]  # from the left neighbour, from the right neighbour
            bel = []
            for other in (1, 0):  # as a left neighbour (side 0) a position forgets what its right side told it
                B_ = R * torch.exp(-(msg[other] - msg[other].amax(0)).clamp(-12, 12))
                bel.append(B_ / B_.sum(0).clamp_min(1e-9) * R.sum(0).clamp(max=1.))
            if getattr(x, 'bel', None) is not None:
                bel = [(1 - damp) * a + damp * b for a, b in zip(bel, x.recall())]
            x.bel = (x.open_.cpu(), [q.half().cpu() for q in bel])
            x.neighbours(K, bel)
            C = torch.zeros(len(x.pool), G, device=dev).index_add_(1, x.open_ % G, R)
            if int(opt['gaps']):  # EXP258: the same beliefs gap by gap, 160 likeliest gaps of every trial, and every part of the score
                v_, i_ = R.topk(160, 1)
                np.savez(OUT / f'gaps_{out}_{m}_{x.j}.npz', gap=x.open_[i_].cpu().numpy().astype('i2'), p=v_.cpu().numpy(), parts=torch.stack([q.gather(1, i_) for q in M], 2).half().cpu().numpy(),
                         w=w.cpu().numpy(), open=x.open_.cpu().numpy(), cap=x.o[x.open_].cpu().numpy())
            x.R = C / C.sum(1, keepdim=True)
            h = torch.as_tensor(x.hid, device=dev)
            if len(h):
                q = x.R[G:]
                res.append([float((q.argmax(1) == h).float().mean()), float(torch.log2(q[torch.arange(len(h), device=dev), h].clamp_min(1e-9)).mean()) + np.log2(G), float(q.amax(1).mean())])
            del M, R, C, B_, bel
            torch.mps.empty_cache()
            np.save(OUT / f'ctx_{out}_{m}_{x.j}.npy', x.R.half().cpu().numpy())
        if res:
            r = np.array(res)
            print('   bits on hidden trials at gains', GAINS, np.round(np.array(gn).reshape(4, -1).mean(0), 3))
            print(f'   HIDDEN trials named right {np.round(100*r[:,0],1)} mean {100*r[:,0].mean():.1f}% | bits {np.round(r[:,1],2)} mean {r[:,1].mean():.2f} | claimed {np.round(r[:,2],2)} | {time.time()-t0:.0f}s', flush=True)
        print(f'   Task 3 certainty {np.round([float(x.R[:G].amax(1).mean()) for x in X], 3)} | {time.time()-t0:.0f}s', flush=True)

    np.savez(OUT / f'passes_{out}_{m}.npz', **{f'post{x.j}': x.post.cpu().numpy() for x in X})


if __name__ == '__main__':
    main()
