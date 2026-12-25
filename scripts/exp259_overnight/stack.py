"""EXP259: more out of the same networks? Learned weights instead of the plain average (argapfuse.py), gap by gap, softmax over the 160 gaps of a trial. Fitted on three recordings, judged on the fourth.
Score = sum of weight * feature. Ridge pulls the weights to the plain average. Feature sets:
  base   log probability of the decoder, mean score of the networks
  nets   base + every network on its own
  blocks base + the mean score split into 0-50, 50-120, 120-250 ms
  known  base + both scores again where the trial before / after the gap is unknown (their weight may differ there)
  parts  base + the five parts of the decoder
usage: stack.py mouse tags [ridge=...]"""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp256_order_v2'))
from nce import OUT
from bnet2 import places
G = 2748
m, tags = sys.argv[1], sys.argv[2].split(',')
opt = dict(q.split('=') for q in sys.argv[3:])          # sets=nets+parts;nets+parts+gp  ridge=.03,.1
J = np.load(OUT / 'joint_g3h.npz')
nxt = np.where(J['p'] > .5, J['j'], -1).astype(int)
prv = np.full_like(nxt, -1)
for p in range(5):
    c = np.flatnonzero(nxt[p] >= 0)
    prv[p, nxt[p, c]] = c
D = []
for j in range(1, 5):
    z = np.load(OUT / f'gaps_reh_{m}_{j}.npz')
    h = np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[:int(.2 * G)])
    gap, pr = z['gap'][G:].astype(int), z['p'][G:].astype('f8')
    ll = np.stack([np.load(OUT / f'argap_{t}_{m}.npz')[f'll{j}'][-len(h):] for t in tags]).astype('f8')   # [net, trial, gap, block]
    ll -= ll.mean(2, keepdims=True)
    at = places(m, j, 'g3h', .2)
    know = lambda nb: np.where(nb[gap // G, gap % G] >= 0, at[gap // G, nb[gap // G, gap % G].clip(0)] >= 0, False)
    kp, kn = know(prv), know(nxt)
    old = np.log(pr / pr.sum(1, keepdims=True) + 1e-9)
    avg = ll.sum(3).mean(0)
    pt = z['parts'][G:].astype('f8')
    pt -= pt.mean(1, keepdims=True)
    F = dict(base=np.stack([old, avg], 2), nets=np.moveaxis(ll.sum(3), 0, 2) - avg[:, :, None], blocks=ll.mean(0) - avg[:, :, None] / 3,
             known=np.stack([old * ~kp, avg * ~kp, old * ~kn, avg * ~kn, ~kp * 1., ~kn * 1.], 2), parts=pt)
    if 'gp' in opt.get('sets', ''):
        g_ = np.load(OUT / f'argap_gp0_{m}.npz')[f'll{j}'][-len(h):].astype('f8').sum(2)
        F['gp'] = (g_ - g_.mean(1, keepdims=True))[:, :, None]
    D.append(dict(F=F, hit=gap % G == h[:, None], ch=gap % G))
print(f'{m}: gaps in the lists with an unknown trial before {1 - kp.mean():.2f}, after {1 - kn.mean():.2f}')


def run(sets, ridge):
    X = [np.concatenate([d['F'][s] for s in sets], 2) for d in D]
    sd = np.sqrt(np.concatenate([x.reshape(-1, x.shape[2]) for x in X]).var(0)) + 1e-9
    X = [x / sd for x in X]
    n = X[0].shape[2]
    w0 = np.zeros(n)
    w0[:2] = np.array([1., .2]) * sd[:2]
    pen = np.r_[0., 0., np.full(n - 2, ridge)]
    bits, right, W = [], [], []
    for k in range(4):
        tr = [i for i in range(4) if i != k]

        def loss(w):
            L, g, N = 0., np.zeros(n), 0
            for i in tr:
                x, hit = X[i], D[i]['hit']
                ok = hit.any(1)
                s = x @ w
                q = np.exp(s - logsumexp(s, 1, keepdims=True))
                t = np.where(hit, q, 0)
                tt = t.sum(1) + 1e-12
                L -= np.log(tt[ok]).sum()
                g -= np.einsum('ij,ijf->f', (t / tt[:, None] - q) * ok[:, None], x)
                N += ok.sum()
            return L / N + (pen * (w - w0)**2).sum(), g / N + 2 * pen * (w - w0)
        w = minimize(loss, w0, jac=True, method='L-BFGS-B', options=dict(maxiter=200)).x
        s = X[k] @ w
        q = np.exp(s - logsumexp(s, 1, keepdims=True))
        bits.append(np.log2((q * D[k]['hit']).sum(1) + 1e-5).mean() + np.log2(G))
        r = np.arange(len(q))
        c = np.bincount((r[:, None] * G + D[k]['ch']).reshape(-1), q.reshape(-1), minlength=len(q) * G).reshape(len(q), G)
        right.append(D[k]['hit'][r, (D[k]['ch'] == c.argmax(1)[:, None]).argmax(1)])
        W.append(w / sd)
    return np.mean(bits), np.concatenate(right).astype(float), np.mean(W, 0)


b0, r0, w = run(['base'], 0.)
print(f'plain average of {len(tags)}: right {r0.mean():.4f}, bits {b0:.3f}, weights {w.round(3)}')
for sets in [q.split('+') for q in opt['sets'].split(';')] if 'sets' in opt else (['nets'], ['blocks'], ['known'], ['parts'], ['nets', 'blocks', 'known', 'parts']):
    for ridge in map(float, opt.get('ridge', '.003,.03,.3').split(',')):
        b, r, w = run(['base'] + sets, ridge)
        d = r - r0
        print(f'   + {"+".join(sets):26s} ridge {ridge:<5}: right {r.mean():.4f} ({d.mean():+.4f} +- {d.std() / len(d)**.5:.4f}), bits {b:.3f} ({b - b0:+.3f})', w.round(2).tolist() if len(w) < 9 else '')
