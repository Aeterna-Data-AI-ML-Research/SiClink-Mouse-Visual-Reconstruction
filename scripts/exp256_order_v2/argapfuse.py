"""EXP258: does the spike-prediction network (arnet.py) add anything to the decoder? Gap by gap, weights fitted on three recordings and judged on the fourth.

score of a gap = a * log(old probability of the gap) + b * log likelihood of the trial in that gap; a character is the sum over its gaps.
The old probability already holds the chance that a gap is open, so nothing here knows which characters were hidden (a trap of arfuse.py's first version).
Control: the same fit with the network's scores scrambled between the gaps of a trial. It must gain nothing.
usage: argapfuse.py mouse gaps tag[,tag2,...] [blocks]     several tags are averaged; blocks: one weight for each of 0-50, 50-120, 120-250 ms"""
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from nce import OUT
from passchain import G

m, gaps, tags, blocks = sys.argv[1], sys.argv[2], sys.argv[3].split(','), 'blocks' in sys.argv
D = []
for j in range(1, 5):
    z = np.load(OUT / f'gaps_{gaps}_{m}_{j}.npz')
    h = np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[:int(.2 * G)])
    gap, p = z['gap'][G:].astype(int), z['p'][G:].astype('f8')
    assert len(gap) == len(h)
    ll = np.stack([np.load(OUT / f'argap_{t}_{m}.npz')[f'll{j}'][-len(h):] for t in tags]).astype('f8')
    say = ~np.isnan(ll)  # NaN: a network that was trained on this trial has no say about it
    ll = np.where(say, ll, 0).sum(0) / np.maximum(say.sum(0), 1)
    ll = ll if blocks else ll.sum(2, keepdims=True)
    D.append(dict(ll=ll - ll.mean(1, keepdims=True), old=np.log(p / p.sum(1, keepdims=True) + 1e-9), hit=gap % G == h[:, None], ch=gap % G))


def post(w, d):
    s = w[0] * d['old'] + d['ll'] @ np.asarray(w[1:])
    return np.exp(s - logsumexp(s, 1, keepdims=True))


def truth(q, d):
    return (q * d['hit']).sum(1)


def right(q, d):
    """is the character with the largest sum over its gaps the true one?"""
    n = np.arange(len(q))[:, None] * G + d['ch']
    c = np.bincount(n.reshape(-1), q.reshape(-1), minlength=len(q) * G).reshape(len(q), G)
    return d['hit'][np.arange(len(q)), (d['ch'] == c.argmax(1)[:, None]).argmax(1)]


loss = lambda w, ds: -np.mean(np.concatenate([np.log(truth(post(w, d), d) + 1e-5) for d in ds]))
nb = D[0]['ll'].shape[2]


def judge(D, text, show):
    tot, bt = [], []
    for j in range(4):
        tr = [D[i] for i in range(4) if i != j]
        ref = np.r_[minimize(lambda a: loss([a[0]] + [0.] * nb, tr), [1.], method='L-BFGS-B', bounds=[(.2, 3.)]).x, np.zeros(nb)]
        w = min((minimize(loss, [1.] + [b] * nb, args=(tr,), method='L-BFGS-B', bounds=[(.2, 3.)] + [(0., 2.)] * nb) for b in (.02, .1, .3)), key=lambda r: r.fun).x
        q0, q1 = post(ref, D[j]), post(w, D[j])
        a, b = right(q0, D[j]), right(q1, D[j])
        tot.append((a, b))
        bt.append([np.log2(truth(q, D[j]) + 1e-5).mean() + np.log2(G) for q in (q0, q1)])
        if show:
            print(f"recording {j+1}: truth in the list {D[j]['hit'].any(1).mean():.3f} | right {a.mean():.3f} -> {b.mean():.3f} | bits {bt[-1][0]:.2f} -> {bt[-1][1]:.2f} | weights old {w[0]:.2f} network {np.round(w[1:], 3)}, old alone {ref[0]:.2f}")
    a, b = (np.concatenate([t[k] for t in tot]).astype(float) for k in (0, 1))
    d = b - a
    print(f'{text}: right {a.mean():.4f} -> {b.mean():.4f}, difference {d.mean():+.4f} +- {d.std() / len(d) ** .5:.4f} ({int((d > 0).sum())} gained, {int((d < 0).sum())} lost of {len(d)}); bits {np.mean(bt, 0).round(3)}')


judge(D, f'{m} {",".join(tags)}', True)
rng = np.random.default_rng(0)
judge([d | dict(ll=np.take_along_axis(d['ll'], rng.random(d['ll'].shape[:2]).argsort(1)[:, :, None], 1)) for d in D], 'control, scrambled scores', False)
