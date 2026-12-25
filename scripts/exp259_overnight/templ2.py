"""EXP259: better estimates of a character's typical response than templ.py? Everything is chosen on the averages of the trials (repeats 0-2), judged on repeat 3.   usage: templ2.py mouse"""
import sys
import time
import numpy as np
sys.argv = [sys.argv[0], sys.argv[1]]
from templ import *
sys.path.insert(0, '../exp252_neuroclip_t3')
from ocf_table import pix
t1 = time.time()
print('--- more')
z = np.load(OUT / f't2_ad_{m}.npz')
o_ = np.load(OUT / f"t2_ad_{'mice1' if m == 'mice2' else 'mice2'}.npz")
x = (np.asarray(pix).reshape(G, 64, 64) > .5).astype('f4')
# oriented energy: gradients in 8 directions, pooled on a grid
gx, gy = np.gradient(x, axis=2), np.gradient(x, axis=1)
ori = []
for a in np.arange(8) * np.pi / 8:
    q = np.abs(gx * np.cos(a) + gy * np.sin(a))
    ori.append(q.reshape(G, 8, 8, 8, 8).mean((2, 4)).reshape(G, -1))
ori = np.sqrt(np.concatenate(ori, 1))
base = np.c_[st(V), st(k_)]
sets = {'both (as before)': base, '+ second set of embeddings Z': np.c_[base, st(z['Z'].astype('f8'))], "+ the other mouse's models": np.c_[base, st(o_['V'].astype('f8')), st(o_['k'].astype('f8'))],
        '+ oriented edges': np.c_[base, st(ori.astype('f8'))],
        'all': np.c_[base, st(z['Z'].astype('f8')), st(o_['V'].astype('f8')), st(o_['k'].astype('f8')), st(ori.astype('f8'))]}
res = {}


def krr(Kr, name, lams):
    s = np.trace(Kr) / G
    out = {}
    l_ = {}
    for lam in lams:
        Q = np.zeros_like(M)
        for f in range(8):
            q = fold == f
            Q[q] = Kr[np.ix_(q, ~q)] @ np.linalg.solve(Kr[np.ix_(~q, ~q)] + lam * s * np.eye(int((~q).sum())), M[~q])
        out[lam] = (((M - Q)**2).sum(1).mean(), Q)
    lam = min(out, key=lambda l: out[l][0])
    res[name] = out[lam]
    show(f'{name}, ridge {lam}', gain(out[lam][1]))


for name, F in sets.items():
    F = F - F.mean(0)
    krr(F @ F.T, name, (3., 10., 30.))
F = sets['all'] - sets['all'].mean(0)
d = ((F**2).sum(1)[:, None] + (F**2).sum(1) - 2 * F @ F.T).clip(0)
for w in (1., 3.):
    Kr = np.exp(-d / (w * np.median(d)))
    H = np.eye(G) - 1 / G
    krr(H @ Kr @ H, f'all, curved kernel, width {w}', (3., 10., 30.))
name = min(res, key=lambda k: res[k][0])
P = res[name][1]
print('best on the averages:', name)
U_, s_, Vt = np.linalg.svd(P, full_matrices=False)
for r in (10, 20, 40, 80, 160):
    show(f'  rank {r}', gain((U_[:, :r] * s_[:r]) @ Vt[:r]))
R = M - P
l, E_ = np.linalg.eigh(R.T @ R / G)
v = np.mean(1 / n)
edge = v * (1 + (D / G)**.5)**2
sig = np.where(l > edge, l - v, 0)
print(f'  leftover of the averages: {int((sig > 0).sum())} directions above the noise edge, signal in them {sig.sum()/2:.3f} nats')
for boost in (.5, 1.):
    g_ = boost * sig / (boost * sig + (1 / n)[:, None])
    T = P * 1.
    # the scale of the prediction is fitted by gain(); try some mixes
    for c in (1., 1.5, 2.):
        show(f'  prediction x {c} + leftover in those directions x {boost}', gain(c * P + ((R @ E_) * g_) @ E_.T))
np.savez(OUT.parent / f'exp259_overnight/templ2_{m}.npz', K=K, M=M, P=P, n=n)
print(f'{time.time()-t1:.0f}s')
