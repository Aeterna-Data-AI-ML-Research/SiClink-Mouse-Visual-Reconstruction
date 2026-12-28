"""EXP263: a sharper clue from the cut stretches. A trial of a cut stretch has no spike in its last 79 samples; an uncut trial shows that by chance with probability q = f(its own firing rate near the end).
Evidence of one trial for 'cut': L = P(tail | cut) / P(tail | not cut): about 1 / q for a tail of 79 or more, nearly 0 otherwise.
Belief that a place lies in a cut stretch: from the partner trial (same stretch) and from the other cuts of the same recording along the chain (they recur every 32 to 36 places).
Measured on KNOWN trials, each left out of its own prediction: bits per trial = log2[(1 - P) + P L] - log2[(1 - pi) + pi L].     usage: cut2.py mouse"""
import sys
import numpy as np
m, G = sys.argv[1], 2748
R = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2/'
src = open('/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp263_clock/cutclue.py').read()
exec(src[src.index('J = np.load(R'):src.index('LAM = [0')])
N = 7500


def feats(z):
    """tail and number of spikes in the 40 ms before the last 100 samples"""
    tp, s = z['trial_ptr'], z['spike_samples']
    n = len(tp) - 1
    t, r = np.zeros(n), np.zeros(n)
    for i in range(n):
        q = s[tp[i]:tp[i + 1]]
        t[i] = N - 1 - q[-1] if len(q) else N
        r[i] = np.sum((q >= N - 1300) & (q < N - 100))
    return t, r


for j in range(1, 5):
    nm = f'{m}_{j}'
    z = np.load(f'/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/train/{m}/session{j}.npz')
    t, r = feats(z)
    o = np.argsort(z['target'], kind='stable').reshape(G, 4)
    post = J['post'][names.index(nm)]
    ps, sure = post.argmax(2), post.max(2) > .9
    # chance of a silent end without a cut, by activity: silence of the 79 samples that lie 100 to 179 before the end (never cut), same trials
    tp, s = z['trial_ptr'], z['spike_samples']
    sil = np.array([[not np.any((q >= N - a - 79) & (q < N - a)) for a in (120, 240, 360, 480)] for q in (s[tp[i]:tp[i + 1]] for i in range(len(t)))])
    b = np.clip((np.log2(r + 1) * 1.5).astype(int), 0, 15)
    q0 = np.array([(sil[b == c].sum() + 1) / (4 * (b == c).sum() + 4) for c in range(16)])
    long_ = t >= 79
    share = np.array([long_[b == c].mean() if (b == c).sum() > 30 else np.nan for c in range(16)])
    q = q0[b]
    pi = ((long_ - q) / (1 - q)).mean()
    L = np.where(long_, 1 / q, .02)                                            # .02: a spike in the cut part by mistake of the sorting
    print(f'{nm}: silent last 79 samples {long_.mean():.3f}, by chance (inner windows) {q.mean():.3f} -> cut stretches {pi:.3f}; by activity: ' + ' '.join(f'{int((b == c).sum())}: {share[c]:.2f}/{q0[c]:.2f}' for c in range(16) if (b == c).sum() > 100))
    La = np.full((5, G), np.nan)
    for k in range(4):
        c = np.flatnonzero(sure[:, k])
        La[ps[c, k], c] = L[o[c, k]]
    sd = sides(('none', AT[nm]))
    prev = np.full((5, G), -1)
    for p in range(5):
        c = np.flatnonzero(nx[p] >= 0); prev[p, nx[p][c]] = c
    for kind in ('partner', 'other side'):
        w = np.where(sd >= 0, np.where((sd == 1) == (kind == 'partner'), prev, nx), -1)
        Lp = np.where(w >= 0, np.take_along_axis(La, w.clip(0), 1), np.nan)
        ok = np.isfinite(La) & np.isfinite(Lp)
        x, y = La[ok], Lp[ok]
        both = np.mean((x > 1) & (y > 1)) / np.mean(x > 1)
        best = max(((np.mean(np.log2(1 - P + P * x) - np.log2(1 - pi + pi * x)), e) for e in (.0, .05, .1, .2, .3, .5) for P in [np.clip((1 - e) * pi * y / (1 - pi + pi * y) + e * pi, 1e-4, .999)]))
        print(f'   {kind}: {ok.sum()} pairs, silent end also in the partner {both:.2f}, bits per trial {best[0]:.3f} (error share {best[1]})', flush=True)
    # recurrence: how often is a cut followed by another one d stretches later?
    ev = []
    for p, qq in chains:
        l = La[p, qq]; s_ = sd[p, qq]
        first = np.flatnonzero((s_[:-1] == 0) & (s_[1:] == 1))
        lp = np.nan_to_num(np.log(l[first]), nan=0) + np.nan_to_num(np.log(l[first + 1]), nan=0)
        ev.append((first // 1, 1 / (1 + np.exp(-(lp + np.log(pi / (1 - pi)))))))
    num, den = np.zeros(121), np.zeros(121)
    for f, c in ev:
        M = np.zeros(G + 200); K = np.zeros(G + 200)
        M[f] = c; K[f] = 1
        for d in range(2, 121):
            num[d] += (M[:-d] * M[d:]).sum(); den[d] += (M[:-d] * K[d:]).sum()
    h = num[2::2] / den[2::2].clip(1)
    print('   chance of a cut d places after a cut, d = 2, 4, ...: ' + ' '.join(f'{v:.2f}' for v in h[:36]), flush=True)
