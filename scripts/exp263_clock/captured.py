"""EXP263: how much of the REPEATABLE response to a character do the Task 3 networks predict?  Mouse 2 (and 1), known training trials only.
Total: sum over unit x part cells of the covariance between two trials of the same character in different passes, in the units of dumpfit4.py (2 sqrt(n + .375): one Poisson count has variance 1). Unbiased: noise and slow state are independent
between passes. It leaves out what depends on the previous character, so the true total is a little larger.
Captured by a network at random places: share^2 x size = .771^2 x 40.5 = 24.1 (k8f), .773^2 x 40.1 = 24.0 (k9f), previous character included.         usage: captured.py mouse [parts=5]"""
import sys
import numpy as np
m, NB = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 5
G = 2748
tot = []
for j in range(1, 5):
    d = np.load(f'/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/train/{m}/session{j}.npz')
    tp, u, s, tg = d['trial_ptr'], d['unit_index'].astype('i8'), d['spike_samples'].astype('i8'), d['target']
    nt, nu = len(tp) - 1, int(u.max()) + 1
    X = np.zeros((nt, nu * NB), 'f4')
    np.add.at(X, (np.repeat(np.arange(nt), np.diff(tp)), u * NB + np.minimum(s * NB // 7500, NB - 1)), 1)
    X = 2 * np.sqrt(X + .375)
    X = X[np.argsort(tg, kind='stable')].reshape(G, 4, -1)
    X -= X.mean((0, 1))
    M, V = X.mean(1), X.var(1, ddof=1)                          # variance of the character means minus noise / 4 = signal
    per = M.var(0, ddof=1) - V.mean(0) / 4                      # biased by nothing: trials of a character are independent draws
    c = np.zeros(G)
    for a in range(4):
        for b in range(a):
            c += (X[:, a] * X[:, b]).sum(1) / 6
    se = c.std() / G**.5
    # the same after the common activity of all units in a part (one number per part) is taken away
    noise = V.mean(0).sum() / X.shape[2]
    tot.append((c.mean(), se, per.sum(), noise))
    pu = per.reshape(nu, NB).sum(1)
    print(f'{m} session {j}: {nu} units, repeatable signal {c.mean():.1f} +- {se:.1f} (by variances {per.sum():.1f}); noise per cell {noise:.2f}; share of the ten strongest units {np.sort(pu)[::-1][:10].sum() / pu.sum():.2f}', flush=True)
print(f'{m}, {NB} parts: mean repeatable signal {np.mean([t[0] for t in tot]):.1f}')
