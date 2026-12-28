"""EXP263: the rhythm of the cut stretches as a further clue for the uncertain Task 2 groups (four trials of one unknown character in four passes). Recording 5: nothing is labelled, so the rhythm is fitted on the trials
of groups named with more than 98% certainty (minus the group itself: the chance of a place never uses the place's own trial). Rehearsal: recording 3 of mouse 2 with its labels hidden (argt2_q0).
usage: t2cut.py mouse session [a= b=]"""
import itertools, sys
import numpy as np
from scipy.special import logsumexp
sys.path.insert(0, '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp263_clock')
import cuthmm as H
G = H.G
m, js = sys.argv[1], int(sys.argv[2])
PM = np.array(list(itertools.permutations(range(5), 4)))


def rhythm(La, a):
    """as cuthmm.place_prob, for evidence already laid out [5, G]"""
    S, T = H.S, H.T
    Z, M = H.lay(La)
    d = np.arange(S // 2 + 1) * 2
    top = {'mice1': 32.5, 'mice2': 35.5}[a]
    h = np.zeros((2, S // 2 + 1)); h[0] = np.where(np.abs(d - top) < 3, .5, .01); h[0, d > top + 3] = .3; h[1] = np.where(d >= 4, .12, .02); h[:, 0] = 0
    K = np.array([[.95, .05], [.1, .9]])
    for i in range(12):
        P, ll, num, den, k_ = H.fb(Z, M[:, :T + 1], h, K)
        pr = np.array([.05, .1])[:, None]
        h[:, 1:] = ((num[:, 1::2] + 2 * pr) / (den[:, 1::2] + 2)).clip(1e-4, .98); K = (k_ + 1) / (k_ + 1).sum(1, keepdims=True)
    Q = np.full((5, G), np.nan)
    for a_, (p, q) in enumerate(H.chains): Q[p, q] = P[a_, :len(q)]
    return Q


import glob
opt = dict(q.split('=') for q in sys.argv[3:])
f = np.load(H.R + (f'groups_{m}_5_q.npz' if js == 5 else f'groups_{m}_{js}_r3.npz'))
R = f['R'].astype('f4'); R /= R.sum(1, keepdims=True)
e = np.load(H.R + f'argt2_{"q5" if js == 5 else "q0"}_{m}_{js}.npz')
z = np.load([x for x in glob.glob(H.D_ + (f'test/task2/{m}/session5.npz' if js == 5 else f'train/{m}/session{js}.npz')) if '._' not in x][0])
tr, ps, sure = f['trials'].reshape(G, 4), f['passes'].reshape(G, 4, 5), None
L, pi = H.ratio(*H.evidence(z))
top, cert = R.argmax(1), R.max(1)
La = np.full((5, G), np.nan)
for k in range(4):
    g = np.flatnonzero((cert > .98) & (ps[:, k].max(1) > .9))
    La[ps[g, k].argmax(1), top[g]] = L[tr[g, k]]
P = rhythm(La, m)
back = np.full((5, G), -1)
for p, q in H.chains: back[p, q] = np.roll(q, 7)
Pc = np.take_along_axis(P, back, 1)
ok = np.isfinite(La); x = La[ok]
print(f'{m} recording {js}: cut share {pi:.3f}; bits per placed trial, own place left out: rhythm {(np.log2(1 - P[ok] + P[ok] * x) - np.log2(1 - pi + pi * x)).mean():.3f}, control {(np.log2(1 - Pc[ok] + Pc[ok] * x) - np.log2(1 - pi + pi * x)).mean():.3f}')
grp, cand = e['grp'], e['cand']
ll = e['ll'].astype('f8'); ll -= ll.mean((1, 3), keepdims=True)
old = np.log(e['old'].astype('f8') + 1e-7)
Lt = L[tr[grp]]                                                                     # [group, trial]
def clue(Q):
    q = Q[:, cand].transpose(1, 2, 0)                                               # [group, candidate, pass]
    return np.log(q[:, :, None, :] * Lt[:, None, :, None] + 1 - q[:, :, None, :])
C, Cc = clue(P), clue(Pc)


def post(a, b, X, w):
    S = sum((b * ll + w * X)[:, :, k][:, :, PM[:, k]] for k in range(4))
    s = a * old + logsumexp(S, 2) - np.log(120)
    chars, col = np.unique(cand, return_inverse=True)
    D = np.tile((s.min(1) - 5)[:, None], (1, len(chars)))
    np.put_along_axis(D, col.reshape(cand.shape), s, 1)
    v = np.zeros(len(chars))
    for _ in range(60):
        u = -logsumexp(D + v, axis=1); v = np.minimum(-logsumexp(D + u[:, None], axis=0), 30)
    q = np.exp(D + u[:, None] + v)
    return chars, q / q.sum(1, keepdims=True)


for a, b in [tuple(map(float, q.split(','))) for q in opt.get('ab', '2,.3;1,.3;3,.3').split(';')]:
    for name, X, w in (('without', C, 0.), ('rhythm x .5', C, .5), ('rhythm', C, 1.), ('rhythm x 1.5', C, 1.5), ('control', Cc, 1.)):
        chars, q = post(a, b, X, w)
        line = f'  a {a} b {b} {name:12s} certainty of the {len(grp)} groups {q.max(1).mean():.4f}, expected wrong {(1 - q.max(1)).sum():.1f}'
        if js < 5:
            t = e['true']; pt = np.array([q[i, chars == c][0] if (chars == c).any() else 0 for i, c in enumerate(t)])
            line += f' | wrong {(chars[q.argmax(1)] != t).sum()}, log2 belief in the truth {np.log2(pt + 1e-4).mean():.4f}'
        print(line, flush=True)
