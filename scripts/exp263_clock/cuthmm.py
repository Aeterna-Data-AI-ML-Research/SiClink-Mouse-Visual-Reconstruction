"""EXP263: which places lie in a cut stretch? Hidden Markov model along the recovered order, fitted without labels on the KNOWN trials of a recording (never the trials to be placed).
State = regime (0 regular rhythm, 1 irregular spell) x places since the last cut stretch began (0, 1 = the two trials of the cut stretch). A new cut can only begin an even number of places after the last one.
Evidence of a trial: L = P(its silent end | cut) / P(... | not cut), from its own activity (cut2.py). Links of the order may be wrong: at every step a small chance of starting anew.
place_prob(nm, hide) -> P [5, G]: chance that the place lies in a cut stretch, from all OTHER known trials; L of all trials.
As a script: bits per known trial, each left out of its own prediction, against the partner-only clue.     usage: cuthmm.py mouse"""
import sys
import numpy as np
G, N = 2748, 7500
R = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2/'
D_ = '/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/'
J = np.load(R + 'joint_g3r.npz')
names = [str(x) for x in J['names']]
nx = np.where(J['p'] > .5, J['j'], -1)
S, EPS, FLOOR = 60, .004, .02
chains = []
for p in range(5):
    hp = np.zeros(G, bool); hp[nx[p][nx[p] >= 0]] = True
    for c0 in np.flatnonzero(~hp):
        q, c = [], c0
        while c >= 0 and len(q) < G:
            q.append(c); c = nx[p, c]
        chains.append((p, np.array(q)))
T = max(len(q) for _, q in chains)


def evidence(z):
    """L of every trial of a file, share of cut stretches"""
    tp, s = z['trial_ptr'], z['spike_samples']
    n = len(tp) - 1
    t, r, sil = np.zeros(n), np.zeros(n), np.zeros((n, 4), bool)
    for i in range(n):
        q = s[tp[i]:tp[i + 1]]
        t[i] = N - 1 - q[-1] if len(q) else N
        r[i] = np.sum((q >= N - 1300) & (q < N - 100))
        sil[i] = [not np.any((q >= N - a - 79) & (q < N - a)) for a in (120, 240, 360, 480)]
    return t, r, sil


def ratio(t, r, sil, fit=None):
    b = np.clip((np.log2(r + 1) * 1.5).astype(int), 0, 15)
    f = np.ones(len(t), bool) if fit is None else fit
    q0 = np.array([(sil[f & (b == c)].sum() + 1) / (4 * (f & (b == c)).sum() + 4) for c in range(16)])
    q = q0[b]
    pi = ((t >= 79) - q)[f].mean() / (1 - q[f]).mean()
    return np.where(t >= 79, 1 / q, FLOOR), pi


def fb(L, mask, h, K, back=True):
    """L [chain, T] evidence for cut, mask [chain, T] place exists; h [2, S//2 + 1] chance that a new cut begins after s = 2k places, K [2, 2] next regime -> prob of cut without the place's own evidence, statistics"""
    B, T_ = L.shape
    E = np.ones((B, T_, S)); E[:, :, 0] = L; E[:, :, 1] = L
    H = np.zeros((2, S)); H[:, 1::2] = h[:, 1:]                                # leaving state s (odd): a new cut begins at s + 1 = 2k
    pi0 = np.ones((2, S)); pi0 /= pi0.sum()
    def step(a):                                                              # a [B, 2, S] -> next
        o = np.zeros_like(a)
        go = a * (1 - H)
        o[:, :, 1:] = go[:, :, :-1]
        o[:, :, S - 2] += go[:, :, S - 1]                                     # beyond S places: waits with the parity kept
        new = (a * H).sum(2)                                                  # [B, 2]
        o[:, :, 0] = new @ K
        return (1 - EPS) * o + EPS * a.sum((1, 2), keepdims=True) * pi0
    def stepb(b):                                                             # b [B, 2, S] of the next place (with its evidence) -> this place
        o = np.zeros_like(b)
        o[:, :, :-1] = b[:, :, 1:]
        o[:, :, S - 1] = b[:, :, S - 2]
        o = o * (1 - H) + H * (b[:, :, 0] @ K.T)[:, :, None]
        return (1 - EPS) * o + EPS * (b * pi0).sum((1, 2), keepdims=True)
    A = np.zeros((T_, B, 2, S)); ll = np.zeros(B)
    a = np.broadcast_to(pi0, (B, 2, S)).copy()
    for i in range(T_):
        A[i] = a                                                              # before the evidence of place i
        x = a * E[:, i, None, :]
        c = x.sum((1, 2), keepdims=True)
        ll += np.log(c[:, 0, 0]) * mask[:, i]
        a = step(x / c)
        a = np.where(mask[:, i + 1, None, None], a, A[i]) if i + 1 < T_ else a
    P = np.zeros((B, T_)); num, den, k_ = np.zeros((2, S)), np.zeros((2, S)), np.zeros((2, 2))
    b = np.ones((B, 2, S))
    for i in range(T_ - 1, -1, -1):
        on = mask[:, i]
        pr = A[i] * b                                                         # without the evidence of place i
        pr = pr / pr.sum((1, 2), keepdims=True)
        P[:, i] = pr[:, :, :2].sum((1, 2))
        x = pr * E[:, i, None, :]
        x = x / x.sum((1, 2), keepdims=True)                                  # posterior at place i
        den += x[on].sum(0)
        be = b * E[:, i, None, :]
        if i > 0:
            # expected renewals between i - 1 and i
            f = A[i - 1] * E[:, i - 1, None, :]
            r_ = (f * H)[:, :, None, :] * K[None, :, :, None] * be[:, None, :, 0, None]          # [B, r, r', s]
            z_ = (f * stepb(be)).sum((1, 2))
            r_ = (1 - EPS) * r_ / z_[:, None, None, None]
            num += r_[on].sum((0, 2)); k_ += r_[on].sum((0, 3))
            nb = stepb(be)
            nb = nb / nb.mean((1, 2), keepdims=True)
            b = np.where(on[:, None, None], nb, 1.)
    return P, ll.sum(), num, den, k_


def lay(La):
    Z, M = np.ones((len(chains), T)), np.zeros((len(chains), T + 1), bool)
    for a, (p, q) in enumerate(chains):
        v = La[p, q]
        Z[a, :len(q)] = np.where(np.isfinite(v), v, 1.); M[a, :len(q)] = True
    return Z, M


def place_prob(nm, hide=None, it=12, quiet=True, soft=None):
    """soft = (places, belief, L) of the trials to be placed from a first decode: second round, open places get the expected evidence of the trials believed there"""
    a, ses = nm.split('_')
    z = np.load(D_ + f'train/{a}/session{ses}.npz')
    o = np.argsort(z['target'], kind='stable').reshape(G, 4)
    ev = evidence(z)
    known = np.ones(4 * G, bool)
    if hide is not None and len(hide):
        known[o[hide, 3]] = False
    L, pi = ratio(*ev, fit=known)
    post = J['post'][names.index(nm)]
    ps, sure = post.argmax(2), post.max(2) > .9
    La = np.full((5, G), np.nan)
    for k in range(4):
        c = np.flatnonzero(sure[:, k] & known[o[:, k]])
        La[ps[c, k], c] = L[o[c, k]]
    if soft is not None:
        gap, b, Lt = soft
        e, w = np.zeros(5 * G), np.zeros(5 * G)
        np.add.at(e, gap.ravel(), (b * Lt[:, None]).ravel()); np.add.at(w, gap.ravel(), b.ravel())
        op = ~np.isfinite(La.ravel())
        f_ = La.ravel()
        f_[op] = (e + (1 - w.clip(0, 1)))[op] / np.maximum(w, 1)[op]
        La = f_.reshape(5, G)
    Z, M = lay(La)
    d = np.arange(S // 2 + 1) * 2
    top = {'mice1': 32.5, 'mice2': 35.5}[a]
    h = np.zeros((2, S // 2 + 1))
    h[0] = np.where(np.abs(d - top) < 3, .5, .01); h[0, d > top + 3] = .3
    h[1] = np.where(d >= 4, .12, .02)
    h[:, 0] = 0
    K = np.array([[.95, .05], [.1, .9]])
    for i in range(it):
        P, ll, num, den, k_ = fb(Z, M[:, :T + 1], h, K)
        if not quiet:
            print(f'   {nm} round {i}: {ll:.1f}', flush=True)
        n_, d__ = num[:, 1::2], den[:, 1::2]
        pr = np.array([.05, .1])[:, None]
        h[:, 1:] = ((n_ + 2 * pr) / (d__ + 2)).clip(1e-4, .98)
        K = (k_ + 1) / (k_ + 1).sum(1, keepdims=True)
    Q = np.full((5, G), np.nan)
    for a_, (p, q) in enumerate(chains):
        Q[p, q] = P[a_, :len(q)]
    return Q, La, L, pi, ev, o, h, K


if __name__ == '__main__':
    m = sys.argv[1]
    for j in range(1, 5):
        Q, La, L, pi, ev, o, h, K = place_prob(f'{m}_{j}')
        ok = np.isfinite(La)
        x, P = La[ok], Q[ok]
        base = np.log2(1 - pi + pi * x)
        g = np.log2(1 - P + P * x) - base
        d = np.arange(S // 2 + 1) * 2
        s0 = [np.r_[1, np.cumprod(1 - h[r, 1:])] for r in (0, 1)]
        dist = [s0[r][:-1] * h[r, 1:] for r in (0, 1)]
        print(f'{m}_{j}: cut share {pi:.3f}, mean chance {P.mean():.3f} | bits per known trial, left out of its own prediction: {g.mean():.3f} +- {g.std() / len(g)**.5:.3f} | places with chance above .5: {np.mean(P > .5):.3f}, below .01: {np.mean(P < .01):.2f}'
              f' | regular: ' + ' '.join(f'{d[k + 1]}:{dist[0][k]:.2f}' for k in np.argsort(-dist[0])[:5]) + ' | irregular: ' + ' '.join(f'{d[k + 1]}:{dist[1][k]:.2f}' for k in np.argsort(-dist[1])[:6]) + f' | regime changes {K[0, 1]:.2f} {K[1, 0]:.2f}', flush=True)
