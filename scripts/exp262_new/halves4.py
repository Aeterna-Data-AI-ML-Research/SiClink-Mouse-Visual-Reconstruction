"""EXP262: are the new Task 4 shapes halves of TRAINING characters put together in new pairs? A DIAGNOSIS on this computer: nothing goes back into a model, weight or drawing.
Predicted responses of 1.6 million such images (halves3.py, job92, six variants) against the measured responses of
  the 300 real shapes (20 repeats), and as a yardstick the check characters (343 training characters no model saw, 5 repeats, measured).
1. How much better than the best image of the old practice set does the best recombined image explain a shape? Real shapes against check characters (which are no recombinations; images that
   hold one of their own halves are left out), both at the error level of 5 repeats.
2. Can a half be named at all? Check characters with a clean cut are their own left half + right half; that exact image is not in the set, only images that share one half with it.
   How often is the own half the best explanation among all halves (summed over the partners)?
3. Do the real shapes reuse halves? Number of different best halves among 300 shapes against 300 shapes drawn at random from the model.
usage: halves4.py mouse cloud_dir"""
import sys
import time
import numpy as np
from pathlib import Path
from scipy.special import logsumexp
sys.path.insert(0, '/tmp/siclink262/scripts/exp260_task4')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp260_task4'))
from dec import T, data
import halves3
m, C, t0, TEMP = sys.argv[1], Path(sys.argv[2]), time.time(), 3.5
d, k0 = data(m, 6, '_famb', 300, .5, None, 'oofu'), np.load(T / 'pool.npz')['kind']
P = [d['P']]
for f, e in (('fampool', '_fam'), ('fampool2', '_fam2'), ('fampool3', '_fam3')):
    P.append(np.load(T / f'e_{m}_6{e}.npz')['pred'][2748:].astype('f4') @ d['lin'] + d['off'])
P = np.concatenate(P)
ok = np.ones(len(P), bool)
held = d['held']
ok[held] = False
z = np.load(C / 'hv_index.npz')
var, ia, ib = z['variant'], z['a'], z['b']
kn = np.load(C / f'hvK_{m}.npy')
print(f'{m}: {len(var)} recombined images; the training characters predicted on the rented machine differ from this computer by {np.abs(kn - d["P"][:2748]).max():.4f} (spread {d["P"][:2748].std():.2f})', flush=True)
files = sorted(C.glob(f'hvP_{m}_?.npy'))
nav = sum(len(np.load(f, mmap_mode='r')) for f in files)
if nav < len(var):                                                   # a first look while the rented machine is still working
    print(f'   only {nav} of {len(var)} images are here yet', flush=True)
    var, ia, ib = var[:nav], ia[:nav], ib[:nav]
HAVE = [v for v in range(6) if (var == v).sum() == {0: 465806, 1: 465806, 2: 92720, 3: 92720, 4: 250000, 5: 250000}[v]]
base = np.load('/tmp/siclink262/up_h/train2748.npz')['images']
names = ['left + right, cuts meet, centred', 'left + right, parts in place', 'upper + lower, cuts meet, centred', 'upper + lower, parts in place', 'left + right, cut at column 32', 'upper + lower, cut at row 32']
K5 = int(d['K'])
whit = lambda K: np.linalg.cholesky(np.linalg.inv((d['H'] @ d['H'].T + np.diag(d['noise']**2 / K)).astype('f8'))).astype('f4')
L20, L5 = whit(20), whit(K5)
rng = np.random.default_rng(0)


def run(Y, L, keep=(), own=None):
    """Y [n, 300] measured responses. Returns the best old image, per variant the best recombined image (value, index), and for the variants in `keep` all values [n, images of the variant].
    own [n]: training character of each shape; images that hold one of its halves do not count for 'best'"""
    y = Y @ L
    X = P @ L
    l = y @ X.T - .5 * (X**2).sum(1)
    l[:, ~ok] = -1e9
    old = l.max(1)
    bestv, besti = np.full((len(y), 6), -1e9, 'f4'), np.zeros((len(y), 6), int)
    keep = [v for v in keep if v in HAVE]
    full = {v: np.full((len(y), int((var == v).sum())), -1e9, 'f4') for v in keep}
    start = {v: int(np.flatnonzero(var == v)[0]) for v in range(6) if (var == v).any()}
    at = 0
    for f in files:
        Hf = np.load(f)
        for i in range(0, len(Hf), 50000):
            X = Hf[i:i + 50000].astype('f4') @ L
            l = y @ X.T - .5 * (X**2).sum(1)
            s = slice(at + i, at + i + len(X))
            for v in np.unique(var[s]):
                k = np.flatnonzero(var[s] == v)
                lv = l[:, k]
                if v in full:
                    full[v][:, at + i + k - start[v]] = lv
                if own is not None:
                    lv = np.where((ia[s][k][None] == own[0][:, None]) | (ib[s][k][None] == own[1][:, None]), -1e9, lv)
                j = lv.argmax(1)
                better = lv[np.arange(len(y)), j] > bestv[:, v]
                bestv[better, v], besti[better, v] = lv[better, j[better]], at + i + k[j[better]]
        at += len(Hf)
    return old, bestv, besti, full


def table(name, old, bestv):
    print(f'{name}: gain of the best recombined image over the best old image, in nats (mean | share above 0 / 5 / 15)')
    for v in HAVE:
        g = bestv[:, v] - old
        print(f'      {names[v]:34s} {g.mean():+7.2f} | {np.mean(g > 0):5.1%} / {np.mean(g > 5):5.1%} / {np.mean(g > 15):5.1%}')
    g = bestv.max(1) - old
    print(f'      {"all six together":34s} {g.mean():+7.2f} | {np.mean(g > 0):5.1%} / {np.mean(g > 5):5.1%} / {np.mean(g > 15):5.1%}', flush=True)
    return g


# 1. gains
oR, bR, iR, fR = run(d['Q'], L20, keep=(0, 2))
gR = table('real shapes, 20 repeats', oR, bR)
oR5, bR5, _, _ = run(d['Q'], L5)
table(f'real shapes at the error level of {K5} repeats', oR5, bR5)
oC, bC, _, fC = run(d['Y'][held], L5, keep=(0, 2), own=(held, held))
table(f'check characters ({K5} repeats, measured)', oC, bC)
print(f'   {time.time() - t0:.0f}s', flush=True)

# 2. and 3. halves
for v, axis, word in ((0, 1, ('left', 'right')), (2, 0, ('upper', 'lower'))):
    if v not in HAVE:
        continue
    pos, ink = halves3.cut(base, axis)
    cl = np.flatnonzero(ink <= 2)
    n = len(cl)
    idx = {c: i for i, c in enumerate(cl)}
    s = np.flatnonzero(var == v)
    ra, rb = np.array([idx[c] for c in ia[s]]), np.array([idx[c] for c in ib[s]])

    def marg(F):
        M = np.full((len(F), n, n), -np.inf, 'f4')
        M[:, ra, rb] = F
        return TEMP * logsumexp(M / TEMP, 2), TEMP * logsumexp(M / TEMP, 1)                   # evidence of every first half, of every second half
    # control: check characters with a clean cut
    hc = np.array([i for i, c in enumerate(held) if c in idx])
    A, B = marg(fC[v][hc])
    own = np.array([idx[held[i]] for i in hc])
    ra_, rb_ = (A > A[np.arange(len(hc)), own][:, None]).sum(1), (B > B[np.arange(len(hc)), own][:, None]).sum(1)
    print(f'{names[v]}: {n} training characters with a clean cut. Control, {len(hc)} check characters ({K5} repeats, their own whole image not in the set): own {word[0]} half first {np.mean(ra_ == 0):.0%}, among the first 5 {np.mean(ra_ < 5):.0%}, 20 {np.mean(ra_ < 20):.0%} | '
          f'own {word[1]} half first {np.mean(rb_ == 0):.0%}, first 5 {np.mean(rb_ < 5):.0%}, 20 {np.mean(rb_ < 20):.0%} (chance for the first: {1 / n:.1%})')
    A, B = marg(fR[v])
    ta, tb = A.argmax(1), B.argmax(1)
    lead = lambda Z: np.median(np.sort(Z, 1)[:, -1] - np.sort(Z, 1)[:, -2])
    # what 300 random recombinations would give: simulated from the model (image + noise of the error model)
    pick = rng.choice(len(s), 300, replace=False)
    Hs = np.concatenate([np.load(f, mmap_mode='r') for f in files[:1]])[:0]
    rows, at = [], 0
    for f in files:
        Hf = np.load(f, mmap_mode='r')
        k = s[pick][(s[pick] >= at) & (s[pick] < at + len(Hf))] - at
        rows.append((np.asarray(Hf[np.sort(k)]).astype('f4'), np.sort(k) + at))
        at += len(Hf)
    Ysim, isim = np.concatenate([r[0] for r in rows]), np.concatenate([r[1] for r in rows])
    Ysim = Ysim + rng.normal(size=Ysim.shape).astype('f4') @ np.linalg.inv(L20)
    oS, bS, _, fS = run(Ysim, L20, keep=(v,))
    oS2, bS2, _, _ = run(Ysim, L20, own=(ia[isim], ib[isim]))
    gi, go = bS[:, v] - oS, bS2[:, v] - oS2
    print(f'   yardstick from the model, 300 simulated recombinations of this variant, 20 repeats: gain with their own image in the set {gi.mean():+.2f} (above 0 / 5 / 15: {np.mean(gi > 0):.0%} / {np.mean(gi > 5):.0%} / {np.mean(gi > 15):.0%}); '
          f'with every image that holds one of their halves taken out {go.mean():+.2f} ({np.mean(go > 0):.0%} / {np.mean(go > 5):.0%} / {np.mean(go > 15):.0%})', flush=True)
    As, Bs = marg(fS[v])
    sa, sb = As.argmax(1), Bs.argmax(1)
    tra, trb = np.array([idx[c] for c in ia[isim]]), np.array([idx[c] for c in ib[isim]])
    cnt = lambda t: (len(set(t.tolist())), int(np.sum(np.bincount(t, minlength=n) >= 3)), int(np.bincount(t, minlength=n).max()))
    print(f'   best {word[0]} / {word[1]} half of the 300 real shapes: different ones {cnt(ta)[0]} / {cnt(tb)[0]}, halves chosen by 3 or more shapes {cnt(ta)[1]} / {cnt(tb)[1]}, most often chosen {cnt(ta)[2]} / {cnt(tb)[2]} times; '
          f'lead of the best half over the second {lead(A):.1f} / {lead(B):.1f} nats (median)')
    print(f'   the same for 300 random recombinations simulated from the model (own image in the set): different {cnt(sa)[0]} / {cnt(sb)[0]}, chosen by 3 or more {cnt(sa)[1]} / {cnt(sb)[1]}, most often {cnt(sa)[2]} / {cnt(sb)[2]}; '
          f'true half found {np.mean(sa == tra):.0%} / {np.mean(sb == trb):.0%}; lead {lead(As):.1f} / {lead(Bs):.1f}; truly different halves {len(set(tra.tolist()))} / {len(set(trb.tolist()))}', flush=True)
    np.savez(f'/tmp/siclink262/halves_{m}_{v}.npz', A=A, B=B, clean=cl, ta=ta, tb=tb)
np.savez(f'/tmp/siclink262/halves_{m}.npz', gain=gR, best=iR, bestv=bR, old=oR)
print(f'   {time.time() - t0:.0f}s')
