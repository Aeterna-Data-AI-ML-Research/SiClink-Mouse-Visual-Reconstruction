"""EXP272, Dec 29: do the 300 new Task 4 shapes of a mouse form a GRID (a few first parts x a few second parts, every pair once)? Asked of the recordings alone, no response model, no candidate pictures.
If shapes share parts, their mean responses fall into groups: k group means then explain a large share of the repeatable signal, much more than for 300 real characters.
Measure, cross-validated over repeats: shape means from the odd and the even repeats (A, B); groups by k-means on A in the space of the repeatable signal; the group mean of the OTHER shapes of a group (from A)
is the prediction for a shape; share = sum <prediction, B> / sum <A, B> (both centred). Control: 300 random training characters of the same session, 4 of their 5 repeats (2 + 2), 20 draws;
and the new shapes with 2 + 2 repeats for a like-for-like reading. Second factor: the same on the rest after the group means are taken out.
Uses the unlabelled Task 4 test recordings (hosts' FAQ of Dec 28). Runs on this computer only.      usage: grid.py mouse"""
import sys
import numpy as np
m = sys.argv[1]; z = np.load(f'/tmp/siclink260/f_{m}_6.npz'); tr, te = z['tr'].astype('f8'), z['te'].astype('f8'); rng = np.random.default_rng(0)
sd = tr.reshape(-1, tr.shape[-1]).std(0) + 1e-6; tr, te = tr / sd, te / sd


def halves(x, ia, ib):
    a, b = x[:, ia].mean(1), x[:, ib].mean(1); return a - a.mean(0), b - b.mean(0)


def space(a, b, d):
    c = a.T @ b; c = (c + c.T) / 2; w, v = np.linalg.eigh(c); return v[:, np.argsort(-w)[:d]]


def kmeans(x, k, seed, it=60):
    r = np.random.default_rng(seed); c = x[r.choice(len(x), k, replace=False)]
    for _ in range(it):
        lab = ((x[:, None] - c[None]) ** 2).sum(-1).argmin(1)
        c = np.stack([x[lab == j].mean(0) if (lab == j).any() else x[r.integers(len(x))] for j in range(k)])
    return lab


def share(a, b, lab):
    """cross-validated share of the repeatable signal that the group means of the OTHER members explain"""
    pred = np.zeros_like(a)
    for j in np.unique(lab):
        i = np.flatnonzero(lab == j)
        if len(i) > 1: pred[i] = (a[i].sum(0) - a[i]) / (len(i) - 1)
    return float((pred * b).sum() / (a * b).sum()), pred


def run(x, ia, ib, ks, d=40, seeds=3):
    a, b = halves(x, ia, ib); v = space(a, b, d); pa = a @ v; out = {}
    for k in ks:
        best = max((share(a, b, kmeans(pa, k, s))[0], s) for s in range(seeds)); lab = kmeans(pa, k, best[1]); s1, pred = share(a, b, lab)
        ra, rb = a - pred, b - pred; pv = space(ra, rb, d); lab2 = kmeans(ra @ pv, k, 0); s2 = float((share(ra, rb, lab2)[1] * rb).sum() / (a * b).sum())
        sz = np.sort(np.bincount(lab, minlength=k))[::-1]; out[k] = (s1, s2, sz)
    return out


ks = (6, 10, 15, 20, 25, 30, 40, 60)
full = run(te, np.arange(0, 20, 2), np.arange(1, 20, 2), ks)
few = [run(te[:, rng.permutation(20)[:4]], [0, 1], [2, 3], ks) for _ in range(10)]
ctl = [run(tr[rng.choice(len(tr), 300, replace=False)][:, rng.permutation(5)[:4]], [0, 1], [2, 3], ks) for _ in range(20)]
print(f'{m}: share of the repeatable signal explained by k group means of the other members (then a second grouping of the rest)')
print('   k | new shapes, 10 + 10 repeats | new shapes, 2 + 2 repeats | 300 training characters, 2 + 2 repeats (mean, sd over 20 draws) | largest groups (new shapes)')
for k in ks:
    f1 = np.array([q[k][0] for q in few]); f2 = np.array([q[k][1] for q in few]); c1 = np.array([q[k][0] for q in ctl]); c2 = np.array([q[k][1] for q in ctl])
    print(f'  {k:2d} | {full[k][0]:.3f} then {full[k][1]:+.3f} | {f1.mean():.3f} then {f2.mean():+.3f} | {c1.mean():.3f} +- {c1.std():.3f} then {c2.mean():+.3f} +- {c2.std():.3f} | {full[k][2][:8].tolist()}')
