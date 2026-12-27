"""EXP263: the slow state of the units around a place as a clue for WHERE a hidden trial sits (Task 3, rehearsal). Spikes and training labels only.
What is left of a known trial after the mean response of its character (square roots of the unit counts in NBIN parts of the window) is compared along the chains of the order:
  1. how alike are the rests of two known trials d places apart (mean over features, and of the mean over all units);
  2. a state for every place = weighted mean of the rests of the known trials around it (weight exp(-d / tau), the place itself left out), scaled per feature by a regression fitted on
     characters with an even number; on the odd ones: how many bits a trial's rest tells about its place (true place against 400 random places);
  3. the same clue added to the final rehearsal decode (as timeterm.py): weight and tau chosen on three recordings, judged on the fourth; control = the clue of another trial.
A DIAGNOSIS on this computer; nothing is fed back.      usage: state.py mouse [tag=b21] [nbin=2]"""
import sys
import numpy as np
from scipy.ndimage import convolve1d
m = sys.argv[1]
tag = sys.argv[2] if len(sys.argv) > 2 else 'b21'
NBIN = int(sys.argv[3]) if len(sys.argv) > 3 else 2
G = 2748
R = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2/'
J = np.load(R + 'joint_g3r.npz')
names = [str(x) for x in J['names']]
nxt = np.where(J['p'] > .5, J['j'], -1).astype(int)                       # [5, G] next character in the pass
TAUS = [1, 2, 4, 8, 16, 40, 120]
LAM = [0, .1, .2, .35, .5, .75, 1, 1.5]
LAGS = [1, 2, 3, 5, 10, 20, 50, 100, 300, 1000]
# chains: seq[i] = (pass, character) in order of time inside the chain
chains = []
for p in range(5):
    has_prev = np.zeros(G, bool); has_prev[nxt[p][nxt[p] >= 0]] = True
    seen = np.zeros(G, bool)
    for s in np.flatnonzero(~has_prev):
        c, ch = s, []
        while c >= 0 and not seen[c]:
            seen[c] = True; ch.append(c); c = nxt[p, c]
        chains.append((p, np.array(ch)))
print(f'{m}: chains of the order: ' + ', '.join(f'pass {p}: {len(c)}' for p, c in chains if len(c) > 20) + f'; places in chains {sum(len(c) for _, c in chains)} of {5 * G}', flush=True)
rng = np.random.default_rng(0)
res = {}
for j in range(1, 5):
    z = np.load(R + f'gaps_{tag}_{m}_{j}.npz')
    gap, pr = z['gap'].astype(int)[G:], z['p'].astype('f8')[G:]
    n = len(gap)
    h = np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[:n])
    post = J['post'][names.index(f'{m}_{j}')]
    d = np.load(f'/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/train/{m}/session{j}.npz')
    tp, u, s, tg = d['trial_ptr'], d['unit_index'].astype('i8'), d['spike_samples'].astype('i8'), d['target']
    nt, nu = len(tp) - 1, int(u.max()) + 1
    X = np.zeros((nt, nu * NBIN), 'f4')
    np.add.at(X, (np.repeat(np.arange(nt), np.diff(tp)), u * NBIN + np.minimum(s * NBIN // 7500, NBIN - 1)), 1)
    X = np.sqrt(X)
    F = X.shape[1]
    Xc = X[np.argsort(tg, kind='stable')].reshape(G, 4, F)
    hid = np.zeros(G, bool); hid[h] = True
    kn = np.ones((G, 4), bool); kn[h, 3] = False                           # trials the rehearsal may know
    nk = kn.sum(1)
    tot = (Xc * kn[:, :, None]).sum(1)
    mean = tot / nk[:, None]
    loo = Xc - (tot[:, None, :] - Xc) / (nk[:, None, None] - 1)            # a known trial against the other known trials of its character
    ps, sure = post.argmax(2), post.max(2) > .9
    use = kn & sure
    E = np.zeros((5, G, F), 'f4'); M = np.zeros((5, G), 'f4')
    cc, kk = np.nonzero(use)
    E[ps[cc, kk], cc] = loo[cc, kk]; M[ps[cc, kk], cc] = 1
    sdv = loo[use].std(0) + 1e-6
    # 1. likeness of the rests d places apart
    if j == 1:
        num = {L: [] for L in LAGS}
        for p, ch in chains:
            e, k = E[p, ch] / sdv, M[p, ch] > 0
            for L in LAGS:
                if len(ch) > L + 5:
                    b = k[:-L] & k[L:]
                    num[L].append((e[:-L][b] * e[L:][b]))
        line = []
        for L in LAGS:
            a = np.concatenate(num[L]) if num[L] else np.zeros((0, F))
            line.append(f'{L}: {a.mean():+.4f}')
        print(f'{m} session {j}: likeness of the rests of two known trials d places apart (mean over {F} features; 1 = the same): ' + ', '.join(line), flush=True)
        # the same for the mean over all features (common level)
        line = []
        for L in LAGS:
            v = []
            for p, ch in chains:
                e, k = (E[p, ch] / sdv).mean(1), M[p, ch] > 0
                if len(ch) > L + 5:
                    b = k[:-L] & k[L:]
                    v.append(np.c_[e[:-L][b], e[L:][b]])
            v = np.concatenate(v)
            line.append(f'{L}: {np.corrcoef(v.T)[0, 1]:+.3f}')
        print(f'{m} session {j}: the same for the level common to all units (correlation): ' + ', '.join(line), flush=True)
    # 2. state of every place for each tau
    even = (np.arange(G) % 2 == 0)
    S = {}
    for tau in TAUS:
        K = int(min(5 * tau, 600))
        w = np.exp(-np.abs(np.arange(-K, K + 1)) / tau); w[K] = 0
        St = np.zeros((5, G, F), 'f4'); Dn = np.zeros((5, G), 'f4')
        for p, ch in chains:
            if len(ch) < 3:
                continue
            a = convolve1d(E[p, ch], w, axis=0, mode='constant'); b = convolve1d(M[p, ch], w, mode='constant')
            St[p, ch] = a / np.maximum(b, 1e-6)[:, None] * (b > 0)[:, None]; Dn[p, ch] = b
        tr = (M > 0) & even[None, :]
        coef = (St[tr] * E[tr]).sum(0) / ((St[tr]**2).sum(0) + 1e-9)       # per feature: rest = coef * state
        St *= np.clip(coef, 0, None)
        te = np.nonzero((M > 0) & ~even[None, :])
        v = (E[te] - St[te]).var(0) + 1e-6
        r2 = 1 - ((E[te] - St[te])**2).sum() / (E[te]**2).sum()
        # bits about the place: true place against 400 random places with a state
        pick = rng.choice(len(te[0]), min(1500, len(te[0])), replace=False)
        allp = np.nonzero(Dn > 0)
        bits = []
        for i in pick:
            r = E[te[0][i], te[1][i]]
            y = rng.choice(len(allp[0]), 400, replace=False)
            sy = np.concatenate([St[te[0][i], te[1][i]][None], St[allp[0][y], allp[1][y]]])
            c = ((r * sy - sy**2 / 2) / v).sum(1)
            bits.append((c[0] - (np.log(np.mean(np.exp(c - c.max()))) + c.max())) / np.log(2))
        S[tau] = (St, v, r2, float(np.mean(bits)), float(np.std(bits) / len(bits)**.5))
    print(f'{m} session {j}: state from the neighbours, by tau: ' + ', '.join(f'{t}: explains {S[t][2]:+.4f} of the rest, {S[t][3]:+.3f} +- {S[t][4]:.3f} bits about the place' for t in TAUS), flush=True)
    # 3. the clue in the final rehearsal decode
    xt = Xc[h, 3]
    cg, pg = gap % G, gap // G
    base = np.log(pr / pr.sum(1, keepdims=True) + 1e-12)
    perm = np.random.default_rng(j).permutation(n)
    rr = xt[:, None, :] - mean[cg]                                          # [trial, 160, F] rest of the hidden trial if it showed the character of the place
    for tau in TAUS:
        St, v = S[tau][0], S[tau][1]
        sy = St[pg, cg]
        clue = ((rr * sy - sy**2 / 2) / v).sum(2)
        cl2 = ((rr[perm] * sy - sy**2 / 2) / v).sum(2)                    # control: the rest of another hidden trial at these places (keeps the places, breaks the tie to the trial)
        for lam in LAM:
            a = np.mean(gap[np.arange(n), (base + lam * clue).argmax(1)] % G == h)
            b = np.mean(gap[np.arange(n), (base + lam * cl2).argmax(1)] % G == h)
            res[(j, tau, lam)] = (a, b)
    print(f'{m} session {j}: named right {res[(j, TAUS[0], 0)][0]:.3f}; with the clue, best weight per tau: ' + ', '.join(f'{t}: {max(res[(j, t, l)][0] for l in LAM):.3f}' for t in TAUS), flush=True)
grid = [(t, l) for t in TAUS for l in LAM]
fair = []
for j in range(1, 5):
    oth = [i for i in range(1, 5) if i != j]
    b = max(grid, key=lambda g: np.mean([res[(i, g[0], g[1])][0] for i in oth]))
    fair.append((res[(j, b[0], b[1])][0], res[(j, TAUS[0], 0)][0], res[(j, b[0], b[1])][1], b))
print(f'{m}: tau and weight chosen on three recordings, judged on the fourth: ' + ' '.join(f'{a:.3f} (was {b:.3f}, control {c:.3f}, tau {g[0]} weight {g[1]})' for a, b, c, g in fair)
      + f'; mean {np.mean([f[0] for f in fair]):.4f} against {np.mean([f[1] for f in fair]):.4f}, control {np.mean([f[2] for f in fair]):.4f}')
