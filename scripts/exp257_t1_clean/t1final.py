"""EXP259: final Task 1 answers from the recovered presentation order.

The order (exp259_overnight/t1place.py) says which groups of the eight recordings show the same character. Which picture that is: 300 characters are known to be there, the other 40 are chosen again among the
1,414 rare candidates, now from the responses of all eight recordings joined. Check: the 300 known characters, each scored by a fit that has not seen it, against all 1,714 candidates.
writes runs/exp257_t1_clean/t1_order.npz in the format of t1_fused.npz     usage (from scripts/exp257_t1_clean): t1final.py"""
import sys
import numpy as np
arg_ = dict(a.split('=') for a in sys.argv[1:])
sys.argv = [sys.argv[0], 'pool=1']
import gallery as g_
from gallery import *

E = R / 'runs/exp259_overnight'
REC = [(m, s) for m in M for s in range(4)]
f = np.load(OUT / 't1_fused.npz')
gal0 = f['gal']
Q = np.stack([np.load(E / f"{'t1loo' if m == 'mice2' else 't1place'}_{m}_{s+1}.npz")['Q'] for m, s in REC]).astype('f8')
name = np.stack([lsa(-np.log(q + 1e-9))[1] for q in Q])            # group -> place in gal0
print('certainty per recording', Q.max(2).mean(1).round(4), '| groups renamed against t1_fused', (name != f['top']).sum(1))
data = [recording(m, s) for m, s in REC]
say('responses loaded')
sure = np.arange(300)
gal = gal0.copy()
assert (gal[:300] == sure).all()
for it in range(6):
    lab = [gal[n] for n in name]
    pick = gal[300:]
    LL = []
    for r, v in enumerate(data):
        w = np.isin(lab[r], sure).astype(float)
        A, _ = temper(diag_ll(*v[0], lab[r], w), lab[r], w > .5)
        B, _ = temper(full_ll(*v[1], lab[r], w), lab[r], w > .5)
        LL.append(temper(A + B, lab[r], w > .5)[0])
    single = sum(L[np.argsort(n)] for L, n in zip(LL, name))          # [character, candidate], recordings added up
    FIT.clear()
    T = pooled(data, lab, None, pick)
    ok = np.arange(300)
    res = dict(added=(single[:300].argmax(1) == ok).mean())
    new = rare[lsa(-T[:, rare])[1]]
    new2 = rare[lsa(-single[300:][:, rare])[1]]
    changed = int((new != pick).sum())
    say(f'round {it}: replaced {changed}; known characters found among all 1,714 candidates: recordings added up {res["added"]:.3f}, each mouse and view joined {[x[1] for x in FIT]}; both ways choose the same for {int((new == new2).sum())} of 40')
    gal = np.r_[sure, new]
    if not changed:
        break
lead, lead2 = lead_of(T, rare, new), lead_of(single[300:], rare, new)
o = np.argsort(lead)
print('lead over the best rival (joined / added up), weakest first:', ' '.join(f'{ch[new[k]]} {lead[k]:.1f}/{lead2[k]:.1f}' for k in o[:14]))
old, now = set(gal0[300:]), set(new)
print('characters that left:', ''.join(ch[c] for c in old - now), '| new:', ''.join(ch[c] for c in now - old))
top = name
np.savez(OUT / 't1_order.npz', gal=gal, chars=np.array([ch[c] for c in gal]), post=Q.astype('f4'), top=top, images=(im[gal] >= 128).astype('u1') * 255)
b = f['images'][f['top']]
a = ((im[gal] >= 128).astype('u1') * 255)[top]
print('same image as in the submitted Task 1 answers, by recording', (a == b).all((2, 3)).mean(1).round(4), 'mean', (a == b).all((2, 3)).mean().round(4))
