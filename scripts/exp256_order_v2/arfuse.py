"""EXP258: does the spike-prediction network (arnet.py) add anything to the decoder? Weights are fitted on three recordings and judged on the fourth.

score of a candidate = a * log(old probability) + log of the mean over its open gaps of exp(b * log likelihood), weighted by the chance that the gap is open
It has to be a mean: in the rehearsal only the hidden characters have two open gaps, so a sum (or a free weight on the chance) tells the answer without any network.
Control: the same fit with the network's scores scrambled between the candidates of a trial. It must gain nothing.
Candidates outside the list keep their old share of the probability, so a true character outside the list counts as wrong.
usage: arfuse.py mouse tag[,tag2,...]     several tags are averaged (different seeds)"""
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from nce import OUT
from passchain import G

m, tags = sys.argv[1], sys.argv[2].split(',')
Z = [np.load(OUT / f'arnet_{t}_{m}.npz') for t in tags]
D = []
for j in range(1, 5):
    c = Z[0][f'c{j}'].astype(int)
    assert all((z[f'c{j}'] == c).all() for z in Z)
    h = np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[:int(.2 * G)])
    assert len(h) == len(c)
    LL = np.mean([z[f'll{j}'] for z in Z], 0).astype('f8')
    LL -= LL.max((1, 2), keepdims=True)
    po = np.log(Z[0][f'po{j}'].astype('f8') + 1e-3)
    D.append(dict(ll=LL, po=po - logsumexp(po, 2, keepdims=True), old=np.log(Z[0][f'old{j}'].astype('f8') + 1e-9), hit=c == h[:, None]))


def prob(w, d):
    """probability of every listed candidate; the list as a whole keeps the mass the old decoder gave it"""
    s = w[0] * d['old'] + logsumexp(w[1] * d['ll'] + d['po'], 2)
    inside = np.exp(logsumexp(d['old'], 1)).clip(1e-6, 1)
    return np.exp(s - logsumexp(s, 1, keepdims=True)) * inside[:, None]


def loss(w, ds):
    o = []
    for d in ds:
        on = d['hit'].any(1)
        o.append(-np.log(prob(w, d)[on][d['hit'][on]] + 1e-9))
    return np.concatenate(o).mean()


def right(p, d):
    return d['hit'][np.arange(len(p)), p.argmax(1)]


bits = lambda p, d: float(np.log2(p[d['hit'].any(1)][d['hit'][d['hit'].any(1)]] + 1e-9).mean() + np.log2(G))


def fit(ds):
    """best of several starts, network weight never negative"""
    return min((minimize(loss, [1., b], args=(ds,), method='L-BFGS-B', bounds=[(.2, 3.), (0., 2.)]) for b in (.01, .05, .2)), key=lambda r: r.fun).x


def judge(D, text, show):
    tot, bt = [], []
    for j in range(4):
        tr = [D[i] for i in range(4) if i != j]
        ref = minimize(lambda a: loss([a[0], 0.], tr), [1.], method='L-BFGS-B', bounds=[(.2, 3.)]).x[0]  # the old decoder gets its own best temperature
        w = fit(tr)
        q0, q1 = prob([ref, 0.], D[j]), prob(w, D[j])
        a, b = right(np.exp(D[j]['old']), D[j]), right(q1, D[j])
        tot.append((a, b))
        bt.append((bits(q0, D[j]), bits(q1, D[j])))
        if show:
            print(f"recording {j+1}: in the list {D[j]['hit'].any(1).mean():.3f} | right {a.mean():.3f} -> {b.mean():.3f} | bits {bt[-1][0]:.2f} -> {bt[-1][1]:.2f} | weights old {w[0]:.2f} network {w[1]:.3f}, old alone {ref:.2f}")
    a, b = (np.concatenate([t[k] for t in tot]).astype(float) for k in (0, 1))
    d = b - a
    print(f'{text}: right {a.mean():.4f} -> {b.mean():.4f}, difference {d.mean():+.4f} +- {d.std() / len(d) ** .5:.4f} ({int((d > 0).sum())} gained, {int((d < 0).sum())} lost of {len(d)}); bits {np.mean(bt, 0).round(3)}')


judge(D, f'{m} {",".join(tags)}', True)
rng = np.random.default_rng(0)
C = []
for d in D:
    k = rng.random(d['ll'].shape[:2]).argsort(1)[:, :, None]
    C.append(d | dict(ll=np.take_along_axis(d['ll'], k, 1)))  # whole pairs of gaps move, their chances stay
judge(C, 'control, scrambled scores', False)
