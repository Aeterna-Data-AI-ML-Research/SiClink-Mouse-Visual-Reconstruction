"""EXP264: assign5.py with the clues of clues6.py inside the matching (more=COLUMNS; more= : exactly assign5.py). Written by make_assign6.py.
EXP263: assign4.py with the shared-cut clue (exp263_clock/cutclue.py) inside the matching: option cut=WEIGHT (0 = exactly assign4.py), cut=hmm: from the model of the whole rhythm.
EXP259: assign3.py where the free places of a character are known together (free=NAME, free=RNAME for the real data): one missing trial, so exactly one free place (two if a trial of it is hidden).
assign2.py with belief propagation instead of balancing (test: exp259_overnight/bpmatch.py). Strength of the decoder and of the networks chosen on three recordings, judged on the fourth.
assign.py with learned weights. Score of a gap = decoder score + networks, each with its own weight, + corrections to the five parts of the decoder; then the one-to-one matching of assign.py.
The weights are a softmax fit over the gaps of a trial on the hidden trials of the rehearsal, with a ridge towards the plain average. In the rehearsal every recording is decoded with weights from the other three.
usage: assign3.py mouse tags [plain=1: no weights of their own for the networks] [ridge=.03] [save=NAME]                         rehearsal (gaps_reh_*)
       assign3.py mouse tags real=RTAGS save=NAME [gaps=r3] [ridge=.03] [plain=1]      weights from all four rehearsal recordings, applied to the real data; RTAGS: the same networks trained for the real data, same order"""
import sys
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import logsumexp
from nce import OUT
from passchain import G

m, tags = sys.argv[1], sys.argv[2].split(',')
opt = dict(ridge='.03', save='', real='', gaps='r3', plain='0', reh='reh', free='', rfree='', cut='0', first='', more='', more7='', b7='', more8='', t8='', quick='0', add='')
SETS = [(p,) for p in range(5)] + [(p, q) for p in range(5) for q in range(p + 1, 5)]
IN = torch.tensor([[p in s for p in range(5)] for s in SETS])                     # [set, pass]
opt.update(q.split('=') for q in sys.argv[3:])
torch.set_num_threads(3)
RIDGE = float(opt['ridge'])
CUT = 1. if opt['cut'].startswith('hmm') else float(opt['cut'])


def clues_hmm(gap, hid, j):
    """the same from the hidden Markov model of the cuts (exp263_clock/cuthmm.py): partner trial, rhythm and activity together; cut=hmm. Fitted without labels, never on the trials to be placed"""
    sys.path.insert(0, '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp263_clock')
    import cuthmm
    kind = "reh" if len(hid) else "real"
    f = OUT / f'cutprob{"2" if opt["cut"] == "hmm2" else ""}_{m}_{j}_{kind}.npz'
    if not f.exists():
        soft = None
        if opt['cut'] == 'hmm2':                                              # second round: with the beliefs of the first decode (option first=REHEARSAL,REAL)
            z1, c1 = np.load(OUT / f'gaps_{opt["first"].split(",")[len(hid) == 0]}_{m}_{j}.npz'), np.load(OUT / f'cutprob_{m}_{j}_{kind}.npz')
            soft = (z1['gap'].astype(int), z1['p'].astype('f8'), c1['L'])
            assert len(soft[0]) == len(soft[2]) == len(gap)
        Q, _, _, pi, ev, o, h, K = cuthmm.place_prob(f'{m}_{j}', hide=hid if len(hid) else None, soft=soft)
        t = np.load(cuthmm.D_ + f'test/task3/{m}/session{j}.npz')
        assert len(t['trial_ptr']) == G + 1
        w = cuthmm.evidence(t)
        fit = np.r_[np.ones(4 * G, bool), np.zeros(G, bool)]
        if len(hid):
            fit[o[hid, 3]] = False
        L, pi = cuthmm.ratio(*(np.concatenate([x, y]) for x, y in zip(ev, w)), fit=fit)
        np.savez(f, P=np.where(np.isfinite(Q), Q, pi), L=np.r_[L[4 * G:], L[o[hid, 3]]], pi=pi)
    z = np.load(f)
    P, L = z['P'][gap // G, gap % G], z['L'][:, None]
    assert len(L) == len(gap)
    return np.log(1 - P + P * L) - np.log(1 - z['pi'] + z['pi'] * L)


def clues(gap, hid, j):
    """clue in nats for every trial and every place of its list; rows: the Task 3 trials in file order, then the hidden training trials"""
    ns = {'np': np, 'G': G, 'R': '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2/', 'm': m}
    src = open('/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp263_clock/cutclue.py').read()
    exec(src[src.index('J = np.load(R'):src.index('LAM = [0')], ns)
    nm, nx, prev, EDGE = f'{m}_{j}', ns['nx'], ns['prev'], ns['EDGE']
    at, L4, _ = ns['load'](nm, hide=hid if len(hid) else None)
    sd = ns['sides']((nm, at))
    t = np.load(f'/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/test/task3/{m}/session{j}.npz')
    tp, sp = t['trial_ptr'], t['spike_samples']
    Lt = np.r_[7499 - np.array([sp[tp[i + 1] - 1] if tp[i + 1] > tp[i] else 0 for i in range(G)]), L4[hid, 3]]
    k_ = lambda x: np.digitize(x, EDGE)
    q = np.where(sd >= 0, np.where(sd == 1, prev, nx), -1)
    pt = np.where(q >= 0, np.take_along_axis(at, q.clip(0), 1), -1)
    ok = (at >= 0) & (pt >= 0)
    T = np.zeros((len(EDGE) + 1,) * 2)
    np.add.at(T, (k_(at[ok]), k_(pt[ok])), 1)
    T = T + T.T
    E = T.sum(1, keepdims=True) @ T.sum(0, keepdims=True) / T.sum()
    b = 4 * E / E.max().clip(1) + 2
    T = np.log((T + b) / (E + b))
    u = pt[gap // G, gap % G]
    return np.where(u >= 0, T[k_(Lt)[:, None], k_(u)], 0.)


def load(gaps, tags, free=''):
    D = []
    F_ = np.load(OUT / f'passes_{free}_{m}.npz') if free else None
    for j in range(1, 5):
        z = np.load(OUT / f'gaps_{gaps}_{m}_{j}.npz')
        n = len(z['gap'])
        h = np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[:n - G])
        gap = z['gap'].astype(int)
        col = np.full(5 * G, -1)
        col[z['open']] = np.arange(len(z['open']))
        L = np.stack([np.load(OUT / f'argap_{t}_{m}.npz')[f'll{j}'].sum(2) for t in tags], 2).astype('f8')
        assert L.shape == (n, 160, len(tags)) and np.isfinite(L).all()
        L -= L.mean(1, keepdims=True)
        pt = z['parts'].astype('f8')
        old = pt @ z['w'].astype('f8')
        a = L.mean(2)
        X = np.concatenate([old[:, :, None], a[:, :, None], L - a[:, :, None], pt - pt.mean(1, keepdims=True)], 2)
        if opt['more']:
            f6 = OUT / f'clue6_{gaps}_{free}_{m}_{j}.npy'
            if not f6.exists():
                import clues6
                c6, info = clues6.clues(m, j, gap, h, free)
                np.save(f6, c6); print(f'clues of recording {j}: share of the rest explained by the state, by tau', np.round(info, 4), flush=True)
            c6 = np.load(f6)[:, :, [int(q) for q in opt['more'].split(',')]].astype('f8')
            assert np.isfinite(c6).all()
            X = np.concatenate([X, c6 - c6.mean(1, keepdims=True)], 2)
        if opt['more7']:
            f7 = OUT / f"clue7_{gaps}_{free}_{m}_{j}{opt['b7']}.npy"
            if not f7.exists():
                import clues7
                c7, info = clues7.clues(m, j, gap, clues7.sets(m, gaps), free, int(opt['b7'][2:] or 2))
                np.save(f7, c7); print(f'clues of recording {j}: character mean, state, ridge, state without neighbours, ridge', info, flush=True)
            c7 = np.load(f7)[:, :, [int(q) for q in opt['more7'].split(',')]].astype('f8')
            assert np.isfinite(c7).all() and len(c7) == n
            X = np.concatenate([X, c7 - c7.mean(1, keepdims=True)], 2)
        if opt['more8']:
            c8 = np.load(OUT / f"clue8{opt['t8']}_{gaps}_{free}_{m}_{j}.npy")[:, :, [int(q) for q in opt['more8'].split(',')]].astype('f8')
            assert np.isfinite(c8).all() and len(c8) == n
            X = np.concatenate([X, c8 - c8.mean(1, keepdims=True)], 2)
        for q_ in [q for q in opt['add'].split('+') if q]:                    # add=8c:0,1,2+9:0,1   columns of clue files made before (clues8.py, clues9.py with the same gaps= and passes=)
            t_, k_ = q_.split(':')
            c_ = np.load(OUT / f"clue{t_}_{gaps}_{free}_{m}_{j}.npy")[:, :, [int(q) for q in k_.split(',')]].astype('f8')
            assert np.isfinite(c_).all() and len(c_) == n
            X = np.concatenate([X, c_ - c_.mean(1, keepdims=True)], 2)
        p = z['p'].astype('f8')
        D.append(dict(clue=clues_hmm(gap, h, j) if opt['cut'].startswith('hmm') else CUT * clues(gap, h, j) if CUT else 0., nets=len(tags), X=X, logp=np.log(p / p.sum(1, keepdims=True) + 1e-9), hid=h, gap=gap, c=torch.as_tensor(col[gap]), open=torch.as_tensor(z['open'].astype(int)), cap=torch.as_tensor(z['cap']), free=None if F_ is None else torch.log(torch.as_tensor(F_[f'free{j}'].astype('f8')) + 1e-7)))
    return D


def excl_row(x):
    """log sum exp over the other entries of the row"""
    v, i = x.max(1, keepdim=True)
    e = (x - v).exp()
    rest = (e.sum(1, keepdim=True) - e).clamp_min(0)
    rest.scatter_(1, i, e.scatter(1, i, 0.).sum(1, keepdim=True))
    return v + torch.log(rest + 1e-30)


def excl_col(r, c, n):
    """the same over the other trials that have this gap in their list; c [trials, 160] column of every entry"""
    f, k = r.reshape(-1), c.reshape(-1)
    v = torch.full((n,), -1e30, dtype=f.dtype).scatter_reduce_(0, k, f, 'amax')
    top = f == v[k]
    e = (f - v[k]).exp()
    low = torch.zeros(n, dtype=f.dtype).index_add_(0, k, torch.where(top, 0., e))          # all but the largest
    num = torch.zeros(n, dtype=f.dtype).index_add_(0, k, top.to(f.dtype))
    rest = torch.where(top, low[k] + num[k] - 1, low[k] + num[k] - e)
    return (v[k] + torch.log(rest.clamp_min(0) + 1e-30)).view_as(r)


def match(d, w, g=(.85, .85), it=40, damp=.3):
    """every trial in exactly one gap; a gap with capacity c holds one trial with prior probability c. g: strength of the decoder part and of the network part.
    Works on the 160 gaps of every trial's list; one more place stands for all gaps outside the list, each with the lowest score of the list - 1 and no competition"""
    f = np.r_[g[0], np.full(1 + d['nets'], g[1]), np.full(d['X'].shape[2] - 2 - d['nets'], g[0])]
    s = torch.as_tensor(d['X'] @ (w * f) + d['clue'])
    n, nc = len(s), len(d['open'])
    out = s.amin(1, keepdim=True) - 1 + np.log(max(nc - s.shape[1], 1))
    col, ok = d['c'].clamp_min(0), d['c'] >= 0
    s = torch.where(ok, s, -60.)
    c = d['cap'].double().clamp(1e-6, 1 - 1e-6)[col]
    lc, l0, a = torch.log(c), torch.log(1 - c), torch.zeros_like(s)
    for k in range(it):
        r = s - excl_row(torch.cat([s + a, out], 1))[:, :-1]
        if d['free'] is not None:
            f_, k_ = r.reshape(-1), col.reshape(-1)
            v_ = torch.full((nc,), -20., dtype=f_.dtype).scatter_reduce_(0, k_, f_, 'amax')
            want = v_ + torch.log(torch.zeros(nc, dtype=f_.dtype).index_add_(0, k_, (f_ - v_[k_]).exp()) + 1e-9)          # how much all trials want this place
            lam = torch.full((5 * G,), -20., dtype=f_.dtype)
            lam[d['open']] = want.clamp(-20, 40)
            lam = lam.view(5, G).T                                                       # [character, pass]
            lw = d['free'] + lam @ IN.T.double()                                         # [character, set]
            on = torch.stack([torch.logsumexp(lw[:, IN[:, p]], 1) - lam[:, p] for p in range(5)])
            off = torch.stack([torch.logsumexp(lw[:, ~IN[:, p]], 1) for p in range(5)])
            z_ = torch.logaddexp(on, off)
            lc, l0 = ((q - z_).reshape(-1)[d['open']][col] for q in (on, off))
        q = lc - torch.logaddexp(l0, lc + excl_col(r, col, nc))
        a = damp * a + (1 - damp) * q if k else q
    q = torch.cat([s + a, out], 1)
    q = (q - torch.logsumexp(q, 1, keepdim=True)).exp().float()
    R = (q[:, -1:] / nc).expand(-1, nc).clone()
    return R.scatter_add_(1, col, q[:, :-1] * ok)


def judge(R, d):
    C = torch.zeros(len(R), G).index_add_(1, d['open'] % G, R)[G:]
    i = torch.arange(len(C))
    h = torch.as_tensor(d['hid'])
    return (C.argmax(1) == h).numpy(), torch.log2(C[i, h] + 1e-9).numpy() + np.log2(G)


def fit(D, idx, extra=True):
    """weights in the units of X. The fit uses the decoder's own probability as first feature, because it holds the chance that a gap is open; the matching takes that from cap instead"""
    X, H, Q = [], [], []
    for i in idx:
        d = D[i]
        x = d['X'][G:].copy()
        x[:, :, 0] = d['logp'][G:]
        X.append(x), H.append(d['gap'][G:] % G == d['hid'][:, None]), Q.append(np.broadcast_to(d['clue'], (G + len(d['hid']), 160))[G:])
    X, H, Q = np.concatenate(X), np.concatenate(H), np.concatenate(Q)
    ok = H.any(1)
    X, H, Q = X[ok], H[ok], Q[ok]
    n = X.shape[2]
    sd = X.reshape(-1, n).std(0) + 1e-9
    X = X / sd
    if not extra:
        X[:, :, 2:] = 0
    w0 = np.r_[1. * sd[0], .2 * sd[1], np.zeros(n - 2)]
    pen = np.r_[0., 0., np.full(n - 2, RIDGE)]

    def loss(w):
        s = X @ w + Q
        q = np.exp(s - logsumexp(s, 1, keepdims=True))
        t = np.where(H, q, 0)
        tt = t.sum(1) + 1e-12
        return -np.log(tt).mean() + (pen * (w - w0)**2).sum(), -np.einsum('ij,ijf->f', t / tt[:, None] - q, X) / len(X) + 2 * pen * (w - w0)
    return minimize(loss, w0, jac=True, method='L-BFGS-B', options=dict(maxiter=150)).x / sd


def write(name, D, W, GS):
    top = []
    for d, w, g, j in zip(D, W, GS, range(1, 5)):
        R = match(d, w, g)
        C = torch.zeros(len(R), G).index_add_(1, d['open'] % G, R)
        np.save(OUT / f'ctx_{name}_{m}_{j}.npy', C.half().numpy())
        v, i = R.topk(160, 1)
        np.savez(OUT / f'gaps_{name}_{m}_{j}.npz', gap=d['open'][i].numpy().astype('i2'), p=v.numpy())
        top.append(round(float(C[:G].amax(1).mean()), 3))
    print('saved', name, 'Task 3 certainty', top)


GRID = [(a, a * b) for a in (.75, .85, .95) for b in (.8, 1., 1.25)] if opt['quick'] == '0' else [(.85, .85 * 1.25)]      # quick=1: the strength that was always chosen

if __name__ == '__main__':
    D, extra = load(opt['reh'], tags, opt['free']), not int(opt['plain'])
    W = [fit(D, [i for i in range(4) if i != j], extra) for j in range(4)]
    A = [[judge(match(d, w, g), d) for g in GRID] for d, w in zip(D, W)]          # [recording][setting]; the weights of a recording never saw it
    sc = np.array([[A[j][k][1].clip(-9).mean() for k in range(len(GRID))] for j in range(4)])
    pick = [int(sc[[i for i in range(4) if i != j]].mean(0).argmax()) for j in range(4)]
    r = np.concatenate([A[j][pick[j]][0] for j in range(4)]).astype(float)
    print(f'{m} {len(tags)} networks, {"own weights" if extra else "plain average"}, belief propagation: right {r.mean():.4f} {[round(float(A[j][pick[j]][0].mean()), 3) for j in range(4)]}, bits {np.mean([sc[j, pick[j]] for j in range(4)]):.3f}; strengths chosen {[tuple(round(q, 2) for q in GRID[k]) for k in pick]}')
    if opt['real']:
        rt = opt['real'].split(',')
        assert len(rt) == len(tags) and opt['save'] and all(a.lstrip('R') == b for a, b in zip(rt, tags)), 'the real networks must be the same as the rehearsed ones, in the same order'
        g = GRID[int(sc.mean(0).argmax())]
        E = load(opt['gaps'], rt, opt['rfree'])
        assert all(len(d['X']) == G for d in E)
        print('real data, strength', g)
        write(opt['save'], E, [fit(D, range(4), extra)] * 4, [g] * 4)
    elif opt['save']:
        write(opt['save'], D, W, [GRID[k] for k in pick])
