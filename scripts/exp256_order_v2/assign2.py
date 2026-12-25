"""EXP259: assign.py with learned weights. Score of a gap = decoder score + networks, each with its own weight, + corrections to the five parts of the decoder; then the one-to-one matching of assign.py.
The weights are a softmax fit over the gaps of a trial on the hidden trials of the rehearsal, with a ridge towards the plain average. In the rehearsal every recording is decoded with weights from the other three.
usage: assign2.py mouse tags [ridge=.03] [save=NAME]                         rehearsal (gaps_reh_*)
       assign2.py mouse tags real=RTAGS save=NAME [gaps=r3] [ridge=.03]      weights from all four rehearsal recordings, applied to the real data; RTAGS: the same networks trained for the real data, same order"""
import sys
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import logsumexp
from nce import OUT
from passchain import G

m, tags = sys.argv[1], sys.argv[2].split(',')
opt = dict(ridge='.03', save='', real='', gaps='r3')
opt.update(q.split('=') for q in sys.argv[3:])
torch.set_num_threads(3)
RIDGE = float(opt['ridge'])


def load(gaps, tags):
    D = []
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
        p = z['p'].astype('f8')
        D.append(dict(X=X, logp=np.log(p / p.sum(1, keepdims=True) + 1e-9), hid=h, gap=gap, c=torch.as_tensor(col[gap]), open=torch.as_tensor(z['open'].astype(int)), cap=torch.as_tensor(z['cap'])))
    return D


def match(d, w, it=40):
    s = torch.as_tensor((d['X'] @ w).astype('f4'))
    S = s.amin(1, keepdim=True).expand(-1, len(d['open'])).clone() - 1
    S.scatter_(1, d['c'], s)
    v, lc = torch.zeros(S.shape[1]), torch.log(d['cap'].clamp_min(1e-6))
    for _ in range(it):
        u = -torch.logsumexp(S + v, 1)
        v = torch.minimum(lc - torch.logsumexp(S + u[:, None], 0), torch.full_like(v, 30.))
    R = (S + u[:, None] + v).exp()
    return R / R.sum(1, keepdim=True)


def judge(R, d):
    C = torch.zeros(len(R), G).index_add_(1, d['open'] % G, R)[G:]
    i = torch.arange(len(C))
    h = torch.as_tensor(d['hid'])
    return (C.argmax(1) == h).numpy(), torch.log2(C[i, h] + 1e-9).numpy() + np.log2(G)


def fit(D, idx, extra=True):
    """weights in the units of X. The fit uses the decoder's own probability as first feature, because it holds the chance that a gap is open; the matching takes that from cap instead"""
    X, H = [], []
    for i in idx:
        d = D[i]
        x = d['X'][G:].copy()
        x[:, :, 0] = d['logp'][G:]
        X.append(x), H.append(d['gap'][G:] % G == d['hid'][:, None])
    X, H = np.concatenate(X), np.concatenate(H)
    ok = H.any(1)
    X, H = X[ok], H[ok]
    n = X.shape[2]
    sd = X.reshape(-1, n).std(0) + 1e-9
    X = X / sd
    if not extra:
        X[:, :, 2:] = 0
    w0 = np.r_[1. * sd[0], .2 * sd[1], np.zeros(n - 2)]
    pen = np.r_[0., 0., np.full(n - 2, RIDGE)]

    def loss(w):
        s = X @ w
        q = np.exp(s - logsumexp(s, 1, keepdims=True))
        t = np.where(H, q, 0)
        tt = t.sum(1) + 1e-12
        return -np.log(tt).mean() + (pen * (w - w0)**2).sum(), -np.einsum('ij,ijf->f', t / tt[:, None] - q, X) / len(X) + 2 * pen * (w - w0)
    return minimize(loss, w0, jac=True, method='L-BFGS-B', options=dict(maxiter=150)).x / sd


def write(name, D, W):
    top = []
    for d, w, j in zip(D, W, range(1, 5)):
        R = match(d, w)
        C = torch.zeros(len(R), G).index_add_(1, d['open'] % G, R)
        np.save(OUT / f'ctx_{name}_{m}_{j}.npy', C.half().numpy())
        v, i = R.topk(160, 1)
        np.savez(OUT / f'gaps_{name}_{m}_{j}.npz', gap=d['open'][i].numpy().astype('i2'), p=v.numpy())
        top.append(round(float(C[:G].amax(1).mean()), 3))
    print('saved', name, 'Task 3 certainty', top)


if __name__ == '__main__':
    D = load('reh', tags)
    if opt['real']:
        rt = opt['real'].split(',')
        assert len(rt) == len(tags) and opt['save'] and all(a.lstrip('R') == b for a, b in zip(rt, tags)), 'the real networks must be the same as the rehearsed ones, in the same order'
        w = fit(D, range(4))
        E = load(opt['gaps'], rt)
        assert all(len(d['X']) == G for d in E)
        print('weights', w.round(3).tolist())
        write(opt['save'], E, [w] * 4)
        sys.exit()
    W = {k: [fit(D, [i for i in range(4) if i != j], k) for j in range(4)] for k in (False, True)}
    J = {k: [judge(match(d, w), d) for d, w in zip(D, W[k])] for k in W}
    a, b = (np.concatenate([r[0] for r in J[k]]).astype(float) for k in (False, True))
    d_ = b - a
    print(f'{m} {len(tags)} networks with matching: right, plain average {a.mean():.4f} -> learned weights {b.mean():.4f} {[round(float(r[0].mean()), 3) for r in J[True]]}, difference {d_.mean():+.4f} +- {d_.std() / len(d_)**.5:.4f}; '
          f'bits {np.mean([r[1].mean() for r in J[False]]):.3f} -> {np.mean([r[1].mean() for r in J[True]]):.3f}')
    if opt['save']:
        write(opt['save'], D, W[True])
