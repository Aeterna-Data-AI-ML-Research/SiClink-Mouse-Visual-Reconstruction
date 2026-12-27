"""EXP263: is the TIME of a trial in the session (from slow drift) used up by the final Task 3 decode of mouse 2?
1. Rehearsal decode b21 (hidden labelled trials): when a trial is named wrong, is the chosen place in the same pass as the true one (chance .2)? If the errors ignore time, a time clue could remove them.
2. How well does ONE trial tell its pass? Known trials, unit counts with the character's mean taken off (mean of the character's other known trials), multinomial logistic, 5 folds of characters.
   Also the place inside pass 4 (one unbroken chain of 2,748): ridge on the same counts, error in places.
A DIAGNOSIS on training trials.     usage: driftpos.py mouse"""
import sys
import numpy as np
m = sys.argv[1]
G = 2748
R = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2/'
J = np.load(R + 'joint_g3r.npz')
names = [str(x) for x in J['names']]
nx = np.where(J['p'] > .5, J['j'], -1)
hp = np.zeros(G, bool); hp[nx[4][nx[4] >= 0]] = True
c0 = np.flatnonzero(~hp)
q4 = []
c = c0[0]
while c >= 0 and len(q4) < G:
    q4.append(c); c = nx[4, c]
pos4 = np.full(G, -1); pos4[q4] = np.arange(len(q4))
rng = np.random.default_rng(0)
for j in range(1, 5):
    z = np.load(R + f'gaps_b21_{m}_{j}.npz')
    gap, p = z['gap'].astype(int), z['p']
    n = len(gap)
    h = np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[:n - G])
    post = J['post'][names.index(f'{m}_{j}')]
    truep = post[h, 3].argmax(1)                                            # pass of the hidden known trial (the fourth of its character)
    top = gap[G:][np.arange(n - G), p[G:].argmax(1)]
    right = top % G == h
    samep = (top // G) == truep
    inlist = ((gap[G:] % G == h[:, None]) & (gap[G:] // G == truep[:, None])).any(1)
    # known trials: counts, residual to the character mean of the other known trials
    d = np.load(f'/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/train/{m}/session{j}.npz')
    tp, u, tg = d['trial_ptr'], d['unit_index'].astype('i8'), d['target']
    nt, nu = len(tp) - 1, int(u.max()) + 1
    X = np.zeros((nt, nu), 'f4')
    np.add.at(X, (np.repeat(np.arange(nt), np.diff(tp)), u), 1)
    X = np.sqrt(X)
    o = np.argsort(tg, kind='stable')
    Xc = X[o].reshape(G, 4, nu)
    res = Xc - (Xc.sum(1, keepdims=True) - Xc) / 3                          # each trial minus the mean of the other three of its character
    ps, sure = post.argmax(2), post.max(2) > .9
    F = res.reshape(-1, nu); y = ps.reshape(-1); ok = sure.reshape(-1)
    F = (F - F[ok].mean(0)) / (F[ok].std(0) + 1e-6)
    ch = np.repeat(np.arange(G), 4)
    fold = rng.integers(0, 5, G)[ch]
    P = np.zeros((len(F), 5))
    for f in range(5):
        tr_ = ok & (fold != f)
        A = np.c_[F[tr_], np.ones(tr_.sum())]
        Y = np.eye(5)[y[tr_]]
        W = np.zeros((A.shape[1], 5))
        for _ in range(300):                                                # plain gradient steps
            S = A @ W; S -= S.max(1, keepdims=True); Pr = np.exp(S); Pr /= Pr.sum(1, keepdims=True)
            W -= .5 * (A.T @ (Pr - Y) / len(A) + 1e-3 * W)
        te = fold == f
        S = np.c_[F[te], np.ones(te.sum())] @ W; S -= S.max(1, keepdims=True); Pr = np.exp(S); P[te] = Pr / Pr.sum(1, keepdims=True)
    acc = np.mean(P[ok].argmax(1) == y[ok])
    bits = np.log2(5) + np.mean(np.log2(np.clip(P[ok, y[ok]], 1e-9, 1)))
    # place inside pass 4
    in4 = ok & (y == 4) & (pos4[ch] >= 0)
    t4 = pos4[ch][in4].astype('f8')
    A = np.c_[F[in4], np.ones(in4.sum())]
    pred = np.zeros(in4.sum())
    f4 = fold[in4]
    for f in range(5):
        tr_ = f4 != f
        w = np.linalg.solve(A[tr_].T @ A[tr_] + 50 * np.eye(A.shape[1]), A[tr_].T @ t4[tr_])
        pred[f4 == f] = A[f4 == f] @ w
    rm = np.sqrt(np.mean((pred - t4) ** 2))
    print(f'{m} session {j}: rehearsal {len(h)} hidden trials, named right {right.mean():.3f}; of the wrong ones in the pass of the true place {samep[~right].mean():.3f} (chance .2); true place in the list of 160: {inlist.mean():.3f}'
          f' | one trial tells its pass: {acc:.3f} right (chance .2), {bits:+.3f} bits of 2.32 | place inside pass 4: error {rm:.0f} places (793 = knows nothing), correlation {np.corrcoef(pred, t4)[0, 1]:+.2f}', flush=True)
