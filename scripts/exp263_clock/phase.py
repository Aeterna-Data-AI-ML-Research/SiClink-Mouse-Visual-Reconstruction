"""EXP263: is the response shifted in time by a fixed amount at every place of the rhythm of cuts? Known trials, place in the cycle = places since the last cut stretch began (cuthmm.py, places with a sure cut only).
Shift of a group of trials: regression of (its mean spike histogram - overall mean) on the slope of the overall mean, 20 to 120 ms and 0 to 30 ms apart, in samples (30 per ms); + = response later. usage: phase.py mouse"""
import sys
import numpy as np
from cuthmm import G, N, D_, chains, place_prob, J, names
m = sys.argv[1]
B = 30
tot = {}
for j in range(1, 5):
    nm = f'{m}_{j}'
    z = np.load(D_ + f'train/{m}/session{j}.npz')
    tp, s = z['trial_ptr'], z['spike_samples']
    n = len(tp) - 1
    H = np.zeros((n, N // B), 'f4')
    np.add.at(H, (np.repeat(np.arange(n), np.diff(tp)), np.minimum(s // B, N // B - 1)), 1)
    Q, La, L, pi, ev, o, h, K = place_prob(nm)
    post = J['post'][names.index(nm)]
    ps, sure = post.argmax(2), post.max(2) > .9
    at = np.full((5, G), -1)
    for k in range(4):
        c = np.flatnonzero(sure[:, k]); at[ps[c, k], c] = o[c, k]
    P = np.where(np.isfinite(Q), Q, 0)
    x = np.where(np.isfinite(La), La, 1.)
    P = P * x / (1 - P + P * x)                                              # with the place's own evidence
    ph = np.full((5, G), -1); to = np.full((5, G), -1)
    for p, q in chains:
        v = P[p, q]
        st = np.flatnonzero((v[:-1] > .6) & (v[1:] > .6))
        st = st[np.r_[True, np.diff(st) > 1][:len(st)]] if len(st) else st
        for a, b in zip(st[:-1], st[1:]):
            if (b - a) in ((32, 34) if m == 'mice1' else (34, 36)):
                ph[p, q[a:b]] = np.arange(b - a); to[p, q[a:b]] = b - a
    mu = H.mean(0); sl = np.gradient(mu)
    res = []
    for c in range(36):
        i = at[(ph == c) & (at >= 0)]
        if len(i) < 40:
            res.append((np.nan,) * 5); continue
        d = H[i].mean(0) - mu
        d = d - d[30:200].mean() * mu / mu[30:200].mean()
        f = lambda a, b: -(d[a:b] * sl[a:b]).sum() / (sl[a:b]**2).sum() * B
        e = B * np.sqrt(mu[20:120].mean() / len(i) * 1.5 / (sl[20:120]**2).sum())
        res.append((f(20, 120), e, f(0, 30), len(i), H[i][:, :3].mean() / mu[:3].mean()))
    tot[j] = np.array(res)
    print(nm, 'places with a known position in the cycle', int((ph >= 0).sum()), '| shift by position 0..35 (samples):', ' '.join('-' if np.isnan(r[0]) else f'{r[0]:.0f}' for r in res), f'| error of one value {np.nanmean([r[1] for r in res]):.0f}', flush=True)
A = np.nanmean([tot[j][:, 0] for j in tot], 0)
print(m, 'mean of the four recordings, 20-120 ms:', ' '.join('-' if np.isnan(v) else f'{v:.0f}' for v in A))
A = np.nanmean([tot[j][:, 2] for j in tot], 0)
print(m, 'mean, 0-30 ms:', ' '.join('-' if np.isnan(v) else f'{v:.0f}' for v in A))
