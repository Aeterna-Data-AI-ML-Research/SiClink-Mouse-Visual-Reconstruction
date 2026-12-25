"""EXP256: turn the links of links7.py into one sequence per pass: break closed loops at their weakest link, then join pieces by the best remaining evidence.
Joined links get the certainty of the choice among the remaining ends. usage: oneway.py evidence_file chain_in chain_out [scale]"""
import sys
import numpy as np
from nce import OUT
from passchain import G, P

ev, a, b = sys.argv[1:4]
scale = float(sys.argv[4]) if len(sys.argv) > 4 else 1.
L = np.load(OUT / ev, mmap_mode='r')
J = np.load(OUT / f'joint_{a}.npz')
p_, j_ = J['p'].copy(), J['j'].copy()
for p in range(P):
    nx = np.where(p_[p] > .5, j_[p], -1)
    S = np.asarray(L[p]) * scale
    seen, broke = np.zeros(G, bool), 0
    pv = np.full(G, -1)
    pv[nx[nx >= 0]] = np.where(nx >= 0)[0]
    for g in np.where(pv < 0)[0]:
        while g >= 0:
            seen[g] = True
            g = nx[g]
    for g in range(G):  # what is left are loops
        if not seen[g]:
            loop, c = [], g
            while not seen[c]:
                seen[c] = True
                loop.append(c)
                c = nx[c]
            loop = np.array(loop)
            w = loop[np.argmin(p_[p, loop] + 1e-3 * S[loop, nx[loop]])]
            pv[nx[w]], nx[w] = -1, -1
            broke += 1
    joins, conf = 0, []
    while True:
        e, s = np.where(nx < 0)[0], np.where(pv < 0)[0]
        if len(e) == 1:
            break
        head = np.empty(len(e), int)  # first element of the piece that ends in e
        at = {}
        for g in s:
            c = g
            while nx[c] >= 0:
                c = nx[c]
            at[c] = g
        head = np.array([at[c] for c in e])
        M = S[np.ix_(e, s)].copy()
        M[head[:, None] == s] = -99
        r = M - np.logaddexp.reduce(np.c_[M, np.zeros(len(e))], 1)[:, None]
        c = M - np.logaddexp.reduce(np.r_[M, np.zeros((1, len(s)))], 0)
        k, l = np.unravel_index(np.argmax(np.minimum(r, c)), M.shape)
        nx[e[k]], pv[s[l]] = s[l], e[k]
        p_[p, e[k]], j_[p, e[k]] = float(np.exp(min(r[k, l], c[k, l]))), s[l]
        conf.append(p_[p, e[k]])
        joins += 1
    p_[p, e[0]] = 0
    print(f'pass {p}: {broke} loops broken, {joins} joins, of these above one half {int((np.array(conf) > .5).sum())}')
if 't1' not in b:
    T = np.load(OUT / 'joint_t1.npz')
    t = T['p'] > .9
    for cut in (0., .5):
        ok = p_ > cut
        print('cut', cut, 'against t1: equal %.4f different %.4f missing %.4f' % ((ok & (j_ == T['j']) & t).sum() / t.sum(), (ok & (j_ != T['j']) & t).sum() / t.sum(), (~ok & t).sum() / t.sum()))
np.savez(OUT / f'joint_{b}.npz', p=p_, j=j_, names=J['names'], post=J['post'])
