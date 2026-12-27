"""EXP263: the response that repeats at the SAME PLACE of the order in the other recordings, as a plain matched filter in the final Task 3 decode (rehearsal). Spikes and training labels only.
The order is the same in all recordings, so the place (pass, character) of recording k has known trials in the other three recordings (about 2.4 of them). What is left of those trials after
their character mean (the "rest") is summed: a template of what is special to this place (this character after exactly these characters before it).
For a hidden rehearsal trial and each of its 160 listed places: rest of the trial if it showed the place's character, times the template, per feature scaled by a regression fitted on the
known trials of the even characters. Added to the log of the decode's final probability with a weight chosen on three recordings and judged on the fourth.
Controls: (a) the template of ANOTHER pass of the same character (is it the place, or only the character?), (b) the rest of another hidden trial (keeps the places, breaks the tie to the trial).
A DIAGNOSIS on this computer; nothing is fed back.      usage: place.py mouse [tag=b21] [nbin=5]"""
import sys
import time
import numpy as np
t0, m = time.time(), sys.argv[1]
tag = sys.argv[2] if len(sys.argv) > 2 else 'b21'
NBIN = int(sys.argv[3]) if len(sys.argv) > 3 else 5
G = 2748
R = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2/'
J = np.load(R + 'joint_g3r.npz')
names = [str(x) for x in J['names']]
LAM = [0, .1, .2, .35, .5, .75, 1, 1.5, 2.5]
Xall, POST = [], []
for j in range(1, 5):
    d = np.load(f'/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/train/{m}/session{j}.npz')
    tp, u, s, tg = d['trial_ptr'], d['unit_index'].astype('i8'), d['spike_samples'].astype('i8'), d['target']
    nt, nu = len(tp) - 1, int(u.max()) + 1
    X = np.zeros((nt, nu * NBIN), 'f4')
    np.add.at(X, (np.repeat(np.arange(nt), np.diff(tp)), u * NBIN + np.minimum(s * NBIN // 7500, NBIN - 1)), 1)
    Xall.append(np.sqrt(X)[np.argsort(tg, kind='stable')].reshape(G, 4, -1))
    POST.append(J['post'][names.index(f'{m}_{j}')])
F = Xall[0].shape[2]


def rests(Xc, post, kn):
    """rest of every known trial at its place [5, G, F], whether the place has one [5, G], and the character means"""
    nk = kn.sum(1)
    tot = (Xc * kn[:, :, None]).sum(1)
    loo = Xc - (tot[:, None, :] - Xc) / (nk[:, None, None] - 1)
    ps, use = post.argmax(2), kn & (post.max(2) > .9)
    E = np.zeros((5, G, F), 'f4'); M = np.zeros((5, G), 'f4')
    cc, kk = np.nonzero(use)
    E[ps[cc, kk], cc] = loo[cc, kk]; M[ps[cc, kk], cc] = 1
    return E, M, tot / nk[:, None], loo[use].var(0) + 1e-6


full = [rests(Xall[i], POST[i], np.ones((G, 4), bool)) for i in range(4)]
print(f'{m}: {nu} units, {F} features | {time.time() - t0:.0f}s', flush=True)
even = np.arange(G) % 2 == 0
res = {}
for j in range(4):
    z = np.load(R + f'gaps_{tag}_{m}_{j + 1}.npz')
    gap, pr = z['gap'].astype(int)[G:], z['p'].astype('f8')[G:]
    n = len(gap)
    h = np.sort(np.random.default_rng(10 * int(m[-1]) + j + 1).permutation(G)[:n])
    kn = np.ones((G, 4), bool); kn[h, 3] = False
    E, M, mean, v = rests(Xall[j], POST[j], kn)
    oth = [i for i in range(4) if i != j]
    T = sum(full[i][0] for i in oth)                                        # [5, G, F] sum of the rests at the same place in the other recordings
    nT = sum(full[i][1] for i in oth)
    roll = np.random.default_rng(100 + j).integers(1, 5, G)
    Tc = np.stack([T[(p + roll) % 5, np.arange(G)] for p in range(5)])      # control: another pass of the same character
    out = {}
    for nm, TT in (('place', T), ('other pass', Tc)):
        tr = (M > 0) & even[None, :]
        coef = np.clip((TT[tr] * E[tr]).sum(0) / ((TT[tr]**2).sum(0) + 1e-9), 0, None)
        te = (M > 0) & ~even[None, :]
        r2 = 1 - ((E[te] - coef * TT[te])**2).sum() / (E[te]**2).sum()
        out[nm] = (TT * coef, r2, float(np.median(coef)))
    xt = Xall[j][h, 3]
    cg, pg = gap % G, gap // G
    base = np.log(pr / pr.sum(1, keepdims=True) + 1e-12)
    rr = xt[:, None, :] - mean[cg]
    perm = np.random.default_rng(j).permutation(n)
    for nm in out:
        sy = out[nm][0][pg, cg]
        clue = ((rr * sy - sy**2 / 2) / v).sum(2)
        cl2 = ((rr[perm] * sy - sy**2 / 2) / v).sum(2)
        for lam in LAM:
            res[(j, nm, lam)] = np.mean(gap[np.arange(n), (base + lam * clue).argmax(1)] % G == h)
            res[(j, nm + ', other trial', lam)] = np.mean(gap[np.arange(n), (base + lam * cl2).argmax(1)] % G == h)
    print(f'{m} recording {j + 1}: known trials at the same place in the other recordings {nT.mean():.2f}; the template explains {out["place"][1]:+.4f} of the rest of a known trial (other pass of the character: {out["other pass"][1]:+.4f})'
          f' | named right {res[(j, "place", 0)]:.3f}; with the clue by weight ' + ' '.join(f'{l}: {res[(j, "place", l)]:.3f}' for l in LAM[1:]) + ' | other pass ' + ' '.join(f'{res[(j, "other pass", l)]:.3f}' for l in LAM[1:]), flush=True)
for nm in ('place', 'other pass', 'place, other trial'):
    fair = []
    for j in range(4):
        b = max(LAM, key=lambda l: np.mean([res[(i, nm, l)] for i in range(4) if i != j]))
        fair.append((res[(j, nm, b)], b))
    print(f'{m}, {nm}: weight chosen on three recordings, judged on the fourth: ' + ' '.join(f'{a:.3f} (weight {b})' for a, b in fair) + f'; mean {np.mean([f[0] for f in fair]):.4f} against {np.mean([res[(j, nm, 0)] for j in range(4)]):.4f} without')
print(f'   {time.time() - t0:.0f}s')
