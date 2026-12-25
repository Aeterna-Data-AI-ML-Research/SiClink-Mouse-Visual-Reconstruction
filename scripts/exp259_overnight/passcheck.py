"""EXP259: how sure is the pass of every known trial, and what does an unsure or wrong pass cost?    usage: passcheck.py mouse decode"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp256_order_v2'))
from nce import OUT
G = 2748
m, dec = sys.argv[1:3]
P1, P2 = np.load(OUT / f'passes_n1h_{m}.npz'), np.load(OUT / f'passes_r3_{m}.npz')
J = np.load(OUT / 'joint_g3h.npz')
print('files', P1.files[:8], P1['post1'].shape)
nxt = np.where(J['p'] > .5, J['j'], -1).astype(int)
prv = np.full_like(nxt, -1)
for p in range(5):
    k = np.flatnonzero(nxt[p] >= 0)
    prv[p, nxt[p, k]] = k
print('order: share of links known', (nxt >= 0).mean().round(4))
rows = []
for j in range(1, 5):
    a, b = P1[f'post{j}'].astype('f8').copy(), P2[f'post{j}'].astype('f8')
    h = np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[:int(.2 * G)])
    kn = np.ones((G, 4), bool)
    kn[h, 3] = False
    f = a.max(2)[kn]
    print(f'recording {j}: known trials {kn.sum()}, belief in the best pass: mean {f.mean():.3f}; below .6: {(f < .6).mean():.3f}, .6-.9: {((f >= .6) & (f < .9)).mean():.3f}, above .9: {(f >= .9).mean():.3f}; expected wrong among placed {(1 - f[f >= .6]).mean():.3f}; same as the full run {(a.argmax(2) == b.argmax(2))[kn].mean():.3f}')
    k = np.where(a.max(2) > .6, a.argmax(2), -1)
    k[h, 3] = -1
    at = np.zeros((5, G), int)                    # 0 empty, 1 filled
    r, c = np.where(k >= 0)
    at[k[r, c], r] = 1
    z = np.load(OUT / f'ctx_{dec}_{m}_{j}.npy')[G:].astype('f4')
    right = z.argmax(1) == h
    true = b[h, 3].argmax(1)                       # pass of the hidden trial in the full run
    sure = b[h, 3].max(1)
    cap = 1 - a.sum(1)[h, true] + 0                # belief that the true place is open in the rehearsal
    cap = 1 - a[h][:, :3].sum(1)[np.arange(len(h)), true]
    n0, n1 = prv[true, h], nxt[true, h]
    st = [np.where(n >= 0, at[true, n.clip(0)], 0) for n in (n0, n1)]
    rows.append(np.stack([right, sure, cap, st[0] + st[1], f[:1].repeat(len(h))], 1))
R = np.concatenate(rows)
print(f'hidden trials: {len(R)}, named right {R[:, 0].mean():.3f}; pass of the hidden trial in the full run surer than .9: {(R[:, 1] > .9).mean():.3f}')
ok = R[:, 1] > .9
for lo, hi in ((-1, .3), (.3, .7), (.7, .95), (.95, 1.1)):
    q = ok & (R[:, 2] >= lo) & (R[:, 2] < hi)
    print(f'   belief that the true place is open {lo:.2f}-{hi:.2f}: {q.sum() / ok.sum():.3f} of the trials, named right {R[q, 0].mean():.3f}')
for n in range(3):
    q = ok & (R[:, 3] == n)
    print(f'   {n} neighbours placed: {q.sum() / ok.sum():.3f} of the trials, named right {R[q, 0].mean():.3f}')
