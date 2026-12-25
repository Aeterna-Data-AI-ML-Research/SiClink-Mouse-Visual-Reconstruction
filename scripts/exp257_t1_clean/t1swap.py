"""EXP259: names of all 340 Task 1 groups at once. t1final.py and t1pick.py only choose the 40 rare characters again and take the names of the 300 known ones for granted.
Here every group may get any of the 1,714 candidates, one to one, and all 300 known characters must be used. Evidence: the third view (t1third.py), both mice.
Groups keep their number across recordings (the shared order), only their name changes. Rewrites t1_order.npz.      usage: t1swap.py [w1=.25 w2=.2]"""
import sys
import numpy as np
opt = dict(q.split('=') for q in sys.argv[1:])
sys.argv = [sys.argv[0]]
from gallery import *
Z = dict(np.load(OUT / 't1_order.npz'))
A = [np.load(OUT / f'third_{m}.npz')['L'].astype('f8') for m in M]
S = float(opt.get('w1', .25)) * A[0] + float(opt.get('w2', .2)) * A[1]
same = [c for c in range(300, C) if any((im[c] == im[k]).all() for k in range(300))]     # rare candidates that look exactly like a known character
S[:, same] = -1e6
gal = Z['gal']
J = S.copy()
J[:, :300] += 1e4                                              # all known characters must be used
r, c = lsa(-J)
assert set(range(300)) <= set(c)
print(f'left out as duplicates of known characters: {"".join(ch[q] for q in same)}')
new = np.empty(340, int)                                       # old number of a group -> new number
rare_ = iter(range(300, 340))
g2 = np.arange(340)
for i in range(340):
    if c[i] < 300:
        new[i] = c[i]
    else:
        new[i] = next(rare_)
    g2[new[i]] = c[i]
for i in range(340):
    if gal[i] != c[i]:
        print(f'   group {ch[gal[i]]} -> {ch[c[i]]}: better by {S[i, c[i]] - S[i, gal[i]]:.1f} (mouse 1 {A[0][i, c[i]] - A[0][i, gal[i]]:+.1f}, mouse 2 {A[1][i, c[i]] - A[1][i, gal[i]]:+.1f})')
top = new[Z['top']]
post = np.empty_like(Z['post'])
post[:, :, new] = Z['post']
assert all(sorted(t) == list(range(340)) for t in top) and len(set(g2)) == 340
Z.update(gal=g2, chars=np.array([ch[q] for q in g2]), top=top, post=post, images=(im[g2] >= 128).astype('u1') * 255)
np.savez(OUT / 't1_order.npz', **Z)
f = np.load(OUT / 't1_fused.npz')
a, b = Z['images'][top], f['images'][f['top']]
q = (a == b).all((2, 3)).mean(1)
print('same image as in the submitted answers', q.round(4), 'mean', q.mean().round(4))
