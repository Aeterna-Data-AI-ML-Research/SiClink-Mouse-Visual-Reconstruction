"""EXP263: does the rhythm of the cut stretches also tell which pass a KNOWN trial belongs to? Evidence of trial k at pass p: log(P[p, c] * L + 1 - P[p, c]), P without the place's own evidence (cuthmm.place_prob).
Added to the beliefs passes_t2 (rehearsal; the true place of a hidden trial, known from the full run r3, must come out as free). Control: P shifted by 7 places along the order.
usage: passcut.py mouse [passes=t2 truth=r3]"""
import itertools
import sys
import numpy as np
sys.path.insert(0, '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp263_clock')
import cuthmm as H
G, P = 2748, 5
m = sys.argv[1]
opt = dict(passes='t2', truth='r3'); opt.update(q.split('=') for q in sys.argv[2:])
O, T = np.load(H.R + f"passes_{opt['passes']}_{m}.npz"), np.load(H.R + f"passes_{opt['truth']}_{m}.npz")
PM = np.array(list(itertools.permutations(range(P), 4)))


def solve(j, X, hid):
    old = O[f'post{j}'].astype('f8')
    Y = np.log(old.clip(1e-4)) + X
    Y[hid] = 0
    s = sum(Y[:, k][:, PM[:, k]] for k in range(4))
    s = np.exp(s - s.max(1, keepdims=True)); s /= s.sum(1, keepdims=True)
    new = np.stack([np.stack([s[:, PM[:, k] == p].sum(1) for p in range(P)], 1) for k in range(4)], 1)
    new[hid] = 0
    return new


def judge(j, new, h):
    t = T[f'post{j}'][h, 3]
    free = 1 - new[h, :3].sum(1)
    ok = t.max(1) > .9
    return free[np.arange(len(h)), t.argmax(1)][ok]


R0, R1, RC = [], [], []
for j in range(1, 5):
    h = np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[:int(.2 * G)])
    nm = f'{m}_{j}'
    Pp = H.place_prob(nm, h)
    Pp = Pp[0] if isinstance(Pp, tuple) else Pp
    z = np.load(H.D_ + f'train/{m}/session{j}.npz')
    o = np.argsort(z['target'], kind='stable').reshape(G, 4)
    known = np.ones(4 * G, bool); known[o[h, 3]] = False
    L, pi = H.ratio(*H.evidence(z), fit=known)
    hid = np.zeros((G, 4), bool); hid[h, 3] = True
    lo = L[o]
    X = np.log(Pp.T[:, None, :] * lo[..., None] + 1 - Pp.T[:, None, :])
    back = np.full((P, G), -1)
    for p, q in H.chains:
        back[p, q] = np.roll(q, 7)
    Pc = np.take_along_axis(Pp, back, 1)
    Xc = np.log(Pc.T[:, None, :] * lo[..., None] + 1 - Pc.T[:, None, :])
    a, b, c = (judge(j, solve(j, x, hid), h) for x in (0 * X, X, Xc))
    R0.append(a); R1.append(b); RC.append(c)
    f = lambda v: f'{np.log2(v.clip(1e-3)).mean():.4f} (<.5: {(v < .5).mean():.4f}, <.95: {(v < .95).mean():.4f})'
    print(f'{nm} log2 belief that the true place is free: now {f(a)} | with rhythm {f(b)} | control {f(c)}', flush=True)
R0, R1, RC = map(np.concatenate, (R0, R1, RC))
d, e = np.log2(R1.clip(1e-3)) - np.log2(R0.clip(1e-3)), np.log2(RC.clip(1e-3)) - np.log2(R0.clip(1e-3))
print(f'{m}: gain {d.mean():+.4f} +- {d.std() / len(d)**.5:.4f} bits per hidden trial, control {e.mean():+.4f}; upper limit {-np.log2(R0.clip(1e-3)).mean():.4f}')
