"""EXP259: which of the 300 known Task 1 characters do the views miss, and against which rival? Rows: groups by name in t1_order.npz.   usage: t1miss.py"""
import sys
import numpy as np
sys.argv = [sys.argv[0]]
from gallery import *
Z = np.load(OUT / 't1_order.npz')
A = {m: np.load(OUT / f'third_{m}.npz')['L'].astype('f8') for m in M}
s = np.arange(300)
S = .3 * A['mice1'] + .3 * A['mice2']
for name, X in (('mouse 1', A['mice1']), ('mouse 2', A['mice2']), ('both', S)):
    lead = X[s, s] - np.where(np.arange(C) == s[:, None], -1e9, X[:300]).max(1)
    print(name, 'missed', int((lead < 0).sum()))
    for c in np.argsort(lead)[:9]:
        r = int(np.where(np.arange(C) == c, -1e9, X[c]).argmax())
        l2 = [A[m][c, c] - A[m][c, r] for m in M]
        post = Z['post'][:, :, :]
        who = 'known' if r < 300 else ('chosen rare' if r in Z['gal'] else 'rare')
        print(f'   {ch[c]} against {ch[r]} ({who}): {lead[c]:.1f}; for the right one, mouse 1 {l2[0]:+.1f}, mouse 2 {l2[1]:+.1f}; pixels in common {float(((im[c] >= 128) & (im[r] >= 128)).sum() / max(((im[c] >= 128) | (im[r] >= 128)).sum(), 1)):.2f}')
