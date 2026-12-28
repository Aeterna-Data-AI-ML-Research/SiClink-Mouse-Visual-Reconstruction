"""EXP263: does a plain "which pass is this trial from" clue add to the final Task 3 decode? (rehearsal, hidden labelled trials treated like Task 3)
For every hidden rehearsal trial and each of its 160 listed places: the trial's unit counts minus the mean of the known trials of the place's character -> a linear classifier of the pass
(trained on known trials of characters that are NOT hidden in the rehearsal) -> log probability of the place's pass. Added with weight lam to the log of the decode's final probability.
The weight is chosen on three recordings and judged on the fourth. Control: the clue of another, random trial.
usage: timeterm.py mouse [tag=b21]"""
import sys
import numpy as np
m = sys.argv[1]
tag = sys.argv[2] if len(sys.argv) > 2 else 'b21'
G = 2748
R = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2/'
J = np.load(R + 'joint_g3r.npz')
names = [str(x) for x in J['names']]
LAM = [0, .15, .3, .5, .75, 1, 1.5]
res = []
for j in range(1, 5):
    z = np.load(R + f'gaps_{tag}_{m}_{j}.npz')
    gap, p = z['gap'].astype(int)[G:], z['p'].astype('f8')[G:]
    n = len(gap)
    h = np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[:n])
    post = J['post'][names.index(f'{m}_{j}')]
    d = np.load(f'/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/train/{m}/session{j}.npz')
    tp, u, s, tg = d['trial_ptr'], d['unit_index'].astype('i8'), d['spike_samples'].astype('i8'), d['target']
    nt, nu = len(tp) - 1, int(u.max()) + 1
    NBIN = 2                                                                # two halves of the window per unit
    X = np.zeros((nt, nu * NBIN), 'f4')
    np.add.at(X, (np.repeat(np.arange(nt), np.diff(tp)), u * NBIN + np.minimum(s * NBIN // 7500, NBIN - 1)), 1)
    X = np.sqrt(X)
    o = np.argsort(tg, kind='stable')
    Xc = X[o].reshape(G, 4, -1)
    hid = np.zeros(G, bool); hid[h] = True
    mean = np.where(hid[:, None], Xc[:, :3].mean(1), Xc.mean(1))            # what the decode may know of a character: its known trials (3 if one is hidden in the rehearsal)
    loo = Xc - (Xc.sum(1, keepdims=True) - Xc) / 3                          # training residuals: a trial against the other three of its character
    ps, sure = post.argmax(2), post.max(2) > .9
    trn = sure & ~hid[:, None]
    F, y = loo[trn], ps[trn]
    mu, sd = F.mean(0), F.std(0) + 1e-6
    A = np.c_[(F - mu) / sd, np.ones(len(F))]
    Y = np.eye(5)[y]
    W = np.zeros((A.shape[1], 5))
    for _ in range(400):
        S = A @ W; S -= S.max(1, keepdims=True); Pr = np.exp(S); Pr /= Pr.sum(1, keepdims=True)
        W -= .5 * (A.T @ (Pr - Y) / len(A) + 2e-3 * W)
    xt = Xc[h, 3]                                                           # the hidden trials
    truep = post[h, 3].argmax(1)
    cg, pg = gap % G, gap // G
    r = (xt[:, None, :] - mean[cg] - mu) / sd                               # [trial, 160, features]
    S = r @ W[:-1] + W[-1]
    S -= S.max(2, keepdims=True)
    lp = S - np.log(np.exp(S).sum(2, keepdims=True))
    clue = np.take_along_axis(lp, pg[:, :, None], 2)[:, :, 0]               # log P(pass of the place | trial, character of the place)
    base = np.log(p / p.sum(1, keepdims=True) + 1e-12)
    perm = np.random.default_rng(j).permutation(n)
    out, ctl = [], []
    for lam in LAM:
        for store, c in ((out, clue), (ctl, clue[perm])):
            sc = base + lam * c
            top = gap[np.arange(n), sc.argmax(1)]
            store.append(np.mean(top % G == h))
    # the clue alone at the true place: how often is the true pass the likeliest for the true character?
    k = (cg == h[:, None]) & (pg == truep[:, None])
    has = k.any(1)
    alone = np.mean(lp[np.flatnonzero(has), k[has].argmax(1)].argmax(1) == truep[has])
    res.append((out, ctl))
    print(f'{m} session {j}: {n} hidden trials; pass clue alone right at the true character {alone:.3f}; named right by weight ' + ' '.join(f'{l}: {v:.3f}' for l, v in zip(LAM, out)) + ' | control ' + ' '.join(f'{v:.3f}' for v in ctl), flush=True)
O = np.array([r[0] for r in res]); C = np.array([r[1] for r in res])
fair = []
for j in range(4):
    oth = [i for i in range(4) if i != j]
    b = O[oth].mean(0).argmax()
    fair.append((O[j, b], O[j, 0], LAM[b]))
print(f'{m}: weight chosen on three recordings, judged on the fourth: ' + ' '.join(f'{a:.3f} (was {b:.3f}, weight {l})' for a, b, l in fair) + f'; mean {np.mean([f[0] for f in fair]):.4f} against {np.mean([f[1] for f in fair]):.4f}; control at the same weights {np.mean([C[j, LAM.index(fair[j][2])] for j in range(4)]):.4f}')
