"""EXP256: does a trial still carry the response to the character shown before it? Adds predictors to the linear trial model (ctxdec2.py) and measures them on
known repeat-3 trials: how well the model picks the true position among 2,500 others (nats, cross-fitted over characters).

Blocks:  ctx   activity of the trials around the position (as before)
         own   mean response of the character, without the judged trial
         prev  mean response of the previous character (its late part is what could still be running)
         tail  mean leftover of all trials that followed the previous character (leftover = trial minus its own character's mean), without the judged trial
         tail2 the same for the character two steps back
         pos   mean leftover of the trials at the same position in the other sessions
usage: carry.py mouse [joint_save hide]"""
import sys
import time
import numpy as np
import torch
from nce import Rec, OUT, dev, z_, feat
from slow import counts
from passchain import G, P
from groups2 import walks, side_context, NS

FINE = ((0, 12.5), (12.5, 25), (25, 37.5), (37.5, 50), (50, 62.5), (62.5, 75), (75, 100), (100, 125), (125, 150), (150, 200), (200, 250))
TW = ((0, 25), (25, 50), (50, 100), (100, 150), (150, 200), (200, 250))


class Light:
    """features of one recording without the networks"""

    def __init__(s, m, j, post, frac=0., tw=TW):
        s.m, s.j = m, j
        r = Rec(m, j)
        s.U = r.U
        kind, lab = np.asarray(r.kind), np.asarray(r.label)
        i = np.where(kind == 0)[0]
        s.hid = np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[:int(frac * G)])
        s.full = np.r_[i[np.argsort(lab[i], kind='stable')], np.where(kind == 2)[0]]
        post = post.copy()
        post[s.hid, 3] = 0
        s.known = np.ones(4 * G, bool)
        s.known[4 * s.hid + 3] = False
        k, f = post.argmax(1), post.max(1)
        s.at = torch.as_tensor(np.where(f > .5, 4 * np.arange(G)[:, None] + k, -1).T.reshape(-1), device=dev)
        s.conf = torch.as_tensor(f.T.reshape(-1), device=dev)
        o = torch.as_tensor(s.full, device=dev)
        n = lambda x: ((x - x.mean(0)) / x.std(0).clamp_min(.05))[o]
        s.win = torch.stack([n(counts(r, *w)) for w in tw], 1)
        s.win_ctx = s.win if tw == TW else torch.stack([n(counts(r, *w)) for w in TW], 1)
        ii = torch.arange(r.n, device=dev).split(4096)
        s.fa = z_(torch.cat([feat(r, q, 250., 'A', (.4, 1.2, 2.5, 5, 10, 20, 40, 80), 150.) for q in ii]))[o]
        s.fb = z_(torch.cat([feat(r, q, 0., 'B', (.4, 1.2, 2.5, 5, 10, 20, 35), 50.) for q in ii]))[o]
        s.tot = n(counts(r, 0, 250))

    def ctx(s, W):
        w = (s.at >= 0).float()[:, None]
        keep, s.win = s.win, s.win_ctx
        C = torch.cat([side_context(s, w, s.at.clamp_min(0)[:, None], W[d], d) for d in (0, 1)], 1)
        s.win = keep
        return C


def tails(X, W, own_sum, own_n):
    """sum of leftovers by previous character, by the one before that, and by position; leftover excludes the trial from its own character's mean"""
    d = X[0].win.shape[1] * X[0].U
    T = [torch.zeros(G, d, device=dev) for _ in range(2)]
    n = [torch.zeros(G, device=dev) for _ in range(2)]
    pos_s, pos_n = torch.zeros(NS, d, device=dev), torch.zeros(NS, device=dev)
    left = []
    for x in X:
        k = torch.where((x.at >= 0) & (x.conf > .8))[0]
        t, g = x.at[k], k % G
        y = x.win[t].flatten(1)
        L = y - (own_sum[g] - y) / (own_n[g] - 1).clamp_min(1)[:, None]
        for b in (0, 1):
            q = W[0][b + 1][k]
            ok = q >= 0
            T[b].index_add_(0, q[ok] % G, L[ok])
            n[b].index_add_(0, q[ok] % G, torch.ones(int(ok.sum()), device=dev))
        pos_s.index_add_(0, k, L)
        pos_n.index_add_(0, k, torch.ones(len(k), device=dev))
        left.append((k, t, L))
    return T, n, pos_s, pos_n, left


def predictors(pos, W, own_sum, own_n, T, n, pos_s, pos_n, L=None, y=None, shrink=2., here=1.):
    """character blocks at positions pos; L, y = leftover and activity of the trial sitting there if it must be left out"""
    g = pos % G
    o = {}
    a, b = own_sum[g], own_n[g]
    if y is not None:
        a, b = a - y, b - 1
    o['own'] = a / b.clamp_min(1)[:, None]
    q = W[0][1][pos]
    ok = (q >= 0).float()[:, None]
    o['prev'] = own_sum[q.clamp_min(0) % G] / own_n[q.clamp_min(0) % G].clamp_min(1)[:, None] * ok
    for i, nm in ((0, 'tail'), (1, 'tail2')):
        q = W[0][i + 1][pos]
        ok = (q >= 0).float()
        a, b = T[i][q.clamp_min(0) % G], n[i][q.clamp_min(0) % G]
        if L is not None:
            a, b = a - L, b - (here if isinstance(here, float) else here[:, 0])
        o[nm] = a / (b.clamp_min(0) + shrink)[:, None] * ok[:, None]
    a, b = pos_s[pos], pos_n[pos]
    if L is not None:
        a, b = a - L, b - (here if isinstance(here, float) else here[:, 0])
    o['pos'] = a / (b.clamp_min(0) + shrink)[:, None]
    return o


if __name__ == '__main__':
    m = sys.argv[1]
    fine = 'fine' in sys.argv
    sys.argv = [q for q in sys.argv if q != 'fine']
    tw = FINE if fine else TW
    NW = len(tw)
    save, frac = (sys.argv[2], float(sys.argv[3])) if len(sys.argv) > 3 else ('t1', 0.)
    t0 = time.time()
    J = np.load(OUT / f'joint_{save}.npz')
    names = [str(q) for q in J['names']]
    nx = torch.as_tensor(np.where(J['p'] > .5, J['j'], -1), device=dev)
    pv = torch.full_like(nx, -1)
    for p in range(P):
        g = torch.where(nx[p] >= 0)[0]
        pv[p, nx[p, g]] = g
    W = walks(nx, pv)
    X = [Light(m, j, J['post'][names.index(f'{m}_{j}')], frac, tw) for j in range(1, 5)]
    d = NW * X[0].U
    own_sum, own_n = torch.zeros(G, d, device=dev), torch.zeros(G, device=dev)
    for x in X:
        t = torch.as_tensor(np.where(x.known)[0], device=dev)
        own_sum.index_add_(0, t // 4, x.win[t].flatten(1))
        own_n.index_add_(0, t // 4, torch.ones(len(t), device=dev))
    T, n, ps, pn, left = tails(X, W, own_sum, own_n)
    print(f'{m}: features | {time.time()-t0:.0f}s', flush=True)
    # how large is the carry-over, by time window: correlation of a trial's leftover with the mean leftover of other trials after the same character
    k, t, L = left[0]
    o = predictors(k, W, own_sum, own_n, T, n, ps, pn, L, X[0].win[t].flatten(1), 0.)
    c = lambda a, b: [round(float((a.reshape(len(a), NW, -1)[:, w] * b.reshape(len(b), NW, -1)[:, w]).sum() / (a.reshape(len(a), NW, -1)[:, w].norm() * b.reshape(len(b), NW, -1)[:, w].norm())), 4) for w in range(NW)]
    print('   correlation with other trials, windows 0-25, 25-50, 50-100, 100-150, 150-200, 200-250 ms')
    y = X[0].win[t].flatten(1)
    for nm in ('own', 'tail', 'tail2', 'pos'):
        print(f'     {nm:6s}', c(y if nm == 'own' else L, o[nm]), flush=True)
    fold = torch.as_tensor(np.random.default_rng(7).permutation(G) % 4, device=dev)
    C = [x.ctx(W) for x in X]
    B, Y, F, K = {q: [] for q in ('ctx', 'own', 'prev', 'tail', 'tail2', 'pos')}, [], [], []
    for x, c_, (k, t, L) in zip(X, C, left):
        y = x.win[t].flatten(1)
        o = predictors(k, W, own_sum, own_n, T, n, ps, pn, L, y)
        B['ctx'].append(c_[k])
        for q in o:
            B[q].append(o[q])
        Y.append(y)
        F.append(fold[k % G])
        K.append(torch.stack([torch.full_like(t, x.j - 1), k, t]))
    Y, F, K = torch.cat(Y), torch.cat(F), torch.cat(K, 1)
    # image side: embeddings of the two models that never saw repeat 3, and image-kernel components
    z = np.load(OUT / f't2_ad_{m}.npz')
    e = z['V'].shape[1] // int(z['nz'])
    V = torch.as_tensor(z['V'][:, e:3 * e].astype('f4'), device=dev)
    V = V - V.mean(0)
    ev, vec = torch.linalg.eigh((V.T @ V).cpu().double())
    V = V @ vec[:, -200:].float().to(dev)
    V = V / V.std(0).clamp_min(1e-6) * (ev[-200:].float().to(dev) / ev[-1].float()).sqrt() ** .5
    k_ = torch.as_tensor(z['k'].astype('f4'), device=dev)
    V = torch.cat([V, k_ / k_.std() * .5], 1)

    def image(pos):
        q, q2 = W[0][1][pos], W[0][2][pos]
        return dict(vown=V[pos % G], vprev=V[q.clamp_min(0) % G] * (q >= 0)[:, None], vprev2=V[q2.clamp_min(0) % G] * (q2 >= 0)[:, None])
    B = {q: torch.cat(v) for q, v in B.items()}
    B.update(image(K[1]))
    sc = dict(ctx=1., own=2., prev=2., tail=2., tail2=2., pos=1., vown=6., vprev=6., vprev2=6.)
    rng = np.random.default_rng(1)
    picks = []
    for j in range(4):
        sel = torch.where((K[0] == j) & (K[2] % 4 == 3) & (K[2] < 4 * G))[0]
        for f in range(4):
            q = sel[F[sel] == f]
            q = q[torch.as_tensor(rng.permutation(len(q))[:250], device=dev)]
            neg = torch.as_tensor(rng.permutation(NS)[:2500], device=dev)
            picks.append((j, f, q, torch.cat([K[1, q], neg[~torch.isin(neg, K[1, q])]])))
    A_ = ('ctx', 'own', 'prev', 'tail', 'tail2', 'pos')
    for use in (('own',), ('own', 'vown'), ('own', 'vown', 'prev', 'vprev'), ('ctx', 'own', 'vown'), A_, A_ + ('vown',), A_ + ('vown', 'vprev'), A_ + ('vown', 'vprev', 'vprev2')):
        Z = torch.cat([B[q] * sc[q] for q in use], 1)
        gram = [((Z[F == f].T @ Z[F == f]).cpu().double(), (Z[F == f].T @ Y[F == f]).cpu().double()) for f in range(4)]
        A0, B0 = sum(q[0] for q in gram), sum(q[1] for q in gram)
        eye = 1e5 * torch.eye(Z.shape[1], dtype=torch.double)
        Wf = [torch.linalg.solve(A0 - gram[f][0] + eye, B0 - gram[f][1]).float().to(dev) for f in range(4)]
        E = torch.zeros_like(Y)
        for f in range(4):
            E[F == f] = Y[F == f] - Z[F == f] @ Wf[f]
        r2 = 1 - float((E**2).sum() / (Y**2).sum())
        e, v = torch.linalg.eigh((E.T @ E / len(E)).cpu().double() + .02 * torch.eye(E.shape[1], dtype=torch.double))
        H = (v @ torch.diag(e**-.5) @ v.T).float().to(dev)
        del Z, E
        o_ = []
        for j, f, q, pos in picks:
            t = K[2, q]
            # predictors at all positions; at the true ones the judged trial is left out
            y = X[j].win[t].flatten(1)
            P_ = {**predictors(pos, W, own_sum, own_n, T, n, ps, pn), **image(pos)}
            true = {z: B[z][q] for z in B}
            Zp = torch.cat([(C[j][pos] if z == 'ctx' else P_[z]) * sc[z] for z in use], 1)
            Zp[:len(q)] = torch.cat([true[z] * sc[z] for z in use], 1)
            mu = Zp @ Wf[f] @ H
            yy = y @ H
            yy = (yy / ((1 + yy.pow(2).mean(1, keepdim=True)) / 2).sqrt()).clamp(-3, 3)
            M = yy @ mu.T - .5 * (mu**2).sum(1)
            r = torch.arange(len(q), device=dev)
            o_.append([float((torch.log_softmax(M * c_, 1)[r, r]).mean()) + np.log(len(pos)) for c_ in (.4, .6, .8, 1.)])
        o_ = np.mean(o_, 0)
        print(f'   {"+".join(use):36s} explained variance {r2:.4f} | {o_.max():.3f} nats (scale {(.4, .6, .8, 1.)[int(o_.argmax())]}) | {time.time()-t0:.0f}s', flush=True)
