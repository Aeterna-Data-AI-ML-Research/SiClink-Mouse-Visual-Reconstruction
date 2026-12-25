"""EXP259: better probabilities from the one-to-one matching. assign.py balances rows and columns (Sinkhorn), which is only a bound on the true matching probabilities. Belief propagation on the matching
(Bethe approximation) is much closer to the exact answer: a trial's belief in a gap discounts what the gap hears from the OTHER trials only.
Every trial sits in exactly one gap; a gap with capacity c holds one trial with prior probability c and none otherwise.
usage: bpmatch.py mouse tags [toy=1]       toy: exact answers of small random matchings, for a check of the method"""
import itertools
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp256_order_v2'))
from assign2 import *


def excl(x, dim):
    """log sum exp over all other entries of the row / column"""
    m_ = x.amax(dim, keepdim=True)
    e = (x - m_).exp()
    rest = (e.sum(dim, keepdim=True) - e).clamp_min(0)
    # the largest entry itself: recompute without cancellation
    i = x.argmax(dim, keepdim=True)
    rest.scatter_(dim, i, e.scatter(dim, i, 0.).sum(dim, keepdim=True))
    return m_ + torch.log(rest + 1e-30)


def bp(S, cap, it=60, damp=.3):
    """S [trials, gaps] scores, cap [gaps]. Returns the beliefs [trials, gaps]"""
    c = cap.clamp(1e-6, 1 - 1e-6)
    a = torch.zeros_like(S)                                   # gap -> trial
    lc, l0 = torch.log(c), torch.log(1 - c)
    for k in range(it):
        r = S - excl(S + a, 1)                                # trial -> gap: odds of this gap against all others
        n = lc - torch.logaddexp(l0.expand_as(S), lc + excl(r, 0))
        a = damp * a + (1 - damp) * n if k else n
    q = S + a
    return (q - torch.logsumexp(q, 1, keepdim=True)).exp()


def table(d, w, g=1.):
    s = torch.as_tensor((d['X'] @ (w * g)))
    S = s.amin(1, keepdim=True).expand(-1, len(d['open'])).clone() - 1
    S.scatter_(1, d['c'], s)
    return S


if __name__ == '__main__':
    if 'toy' in opt:
        rng = np.random.default_rng(0)
        E = {'balancing': [], 'propagation': []}
        for _ in range(40):
            S = rng.normal(0, 2, (7, 7)) + 2 * np.eye(7)
            P = np.zeros((7, 7))
            for q in itertools.permutations(range(7)):
                P[np.arange(7), q] += np.exp(S[np.arange(7), q].sum())
            P /= P[0].sum()
            T = torch.as_tensor(S)
            v = torch.zeros(7, dtype=torch.double)
            for _ in range(200):
                u = -torch.logsumexp(T + v, 1)
                v = -torch.logsumexp(T + u[:, None], 0)
            R = (T + u[:, None] + v).exp()
            E['balancing'].append(np.abs((R / R.sum(1, keepdim=True)).numpy() - P).mean())
            E['propagation'].append(np.abs(bp(T, torch.ones(7, dtype=torch.double)).numpy() - P).mean())
        print('toy, mean error of the probabilities against the exact answer:', {k: round(float(np.mean(v)), 4) for k, v in E.items()})
        sys.exit()
    D = load('reh', tags)
    W = [fit(D, [i for i in range(4) if i != j]) for j in range(4)]

    def judge2(Rs):
        o, b, s = [], [], []
        for R, d in zip(Rs, D):
            C = torch.zeros(len(R), G, dtype=R.dtype).index_add_(1, d['open'] % G, R)[G:]
            i, h = torch.arange(len(C)), torch.as_tensor(d['hid'])
            o.append((C.argmax(1) == h).double()), b.append(torch.log2(C[i, h] + 1e-6) + np.log2(G)), s.append(C.amax(1).double())
        o, b, s = torch.cat(o), torch.cat(b), torch.cat(s)
        return o, f'right {o.mean():.4f}, bits {b.mean():.3f}, says {s.mean():.3f}; says .6-.8 is {o[(s > .6) & (s < .8)].mean():.2f}, says .4-.6 is {o[(s > .4) & (s < .6)].mean():.2f}'
    o0, t = judge2([match(d, w) for d, w in zip(D, W)])
    print(f'{m} balancing (now):          {t}')
    for g in (.7, .85, 1., 1.2):
        o1, t = judge2([bp(table(d, w, g), d['cap'].double()) for d, w in zip(D, W)])
        q = o1 - o0
        print(f'{m} propagation, strength {g}: {t}; difference {q.mean():+.4f} +- {q.std() / len(q)**.5:.4f}', flush=True)
