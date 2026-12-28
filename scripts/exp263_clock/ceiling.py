"""EXP263: is mouse 2 limited by how well we know each character's response (the template), or by what one trial holds?
Known training trials only. A trial is named among all 2,748 characters by the nearest template (features: square roots of unit counts in NB parts of the window, scaled per recording;
plain distance, and distance after a projection onto the K strongest directions of the character means). Templates from n trials:
  same recording: 1, 2, 3 other known trials of the character;   other recordings: 4, 8, 12 trials;   all 15.
From the mean rank of the true character: d' = sqrt(2) * z(1 - rank share). 1 / d'^2 is close to a + b / n, so the line gives d' for a template without error (n = infinity).
The same decoder on mouse 1 gives the yardstick: which accuracy belongs to which d'.
A DIAGNOSIS on this computer; nothing is fed back.      usage: ceiling.py mouse [NB=10] [K=120]"""
import sys
import time
import numpy as np
from statistics import NormalDist
t0, m = time.time(), sys.argv[1]
NB = int(sys.argv[2]) if len(sys.argv) > 2 else 10
K = int(sys.argv[3]) if len(sys.argv) > 3 else 120
G = 2748
Xs = []
for j in range(1, 5):
    d = np.load(f'/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/train/{m}/session{j}.npz')
    tp, u, s, tg = d['trial_ptr'], d['unit_index'].astype('i8'), d['spike_samples'].astype('i8'), d['target']
    nt, nu = len(tp) - 1, int(u.max()) + 1
    X = np.zeros((nt, nu * NB), 'f4')
    np.add.at(X, (np.repeat(np.arange(nt), np.diff(tp)), u * NB + np.minimum(s * NB // 7500, NB - 1)), 1)
    X = np.sqrt(X)
    Xc = X[np.argsort(tg, kind='stable')].reshape(G, 4, -1)
    Xc = Xc - Xc.mean((0, 1))                                              # the recording's own level per feature
    within = (Xc - Xc.mean(1, keepdims=True)).reshape(-1, Xc.shape[2]).std(0) * (4 / 3)**.5 + 1e-3
    Xs.append(Xc / within)                                                 # in units of the trial noise of this recording
Xs = np.stack(Xs)                                                          # [4 recordings, G, 4 trials, F]
F = Xs.shape[3]
print(f'{m}: {nu} units, {F} features | {time.time() - t0:.0f}s', flush=True)
z = NormalDist().inv_cdf


def name(test, tmpl, P=None):
    if P is not None:
        test, tmpl = test @ P, tmpl @ P
    d2 = (tmpl**2).sum(1)[None, :] - 2 * test @ tmpl.T
    true = d2[np.arange(G), np.arange(G)]
    rank = (d2 < true[:, None]).sum(1)
    return np.mean(rank == 0), np.mean(rank) / (G - 1)


rows = {}
for j in range(4):
    oth = [i for i in range(4) if i != j]
    test = Xs[j, :, 3]
    sets = {('same', 1): Xs[j, :, 0], ('same', 2): Xs[j, :, :2].mean(1), ('same', 3): Xs[j, :, :3].mean(1),
            ('other', 4): Xs[oth[0]].mean(1), ('other', 8): Xs[oth[:2]].mean((0, 2)), ('other', 12): Xs[oth].mean((0, 2)),
            ('all', 15): (Xs[j, :, :3].sum(1) + Xs[oth].sum((0, 2))) / 15}
    # projection from the character means of everything but the test trials (so it holds no test trial)
    U = np.linalg.svd(sets[('all', 15)] - sets[('all', 15)].mean(0), full_matrices=False)[2][:K].T
    for k, T in sets.items():
        rows.setdefault(k, []).append(name(test, T) + name(test, T, U))
print(f'{m}: named right among 2,748 and d\' (plain distance | projection on {K} directions), mean of the four recordings:')
D = {}
for k, v in rows.items():
    a = np.mean(v, 0)
    D[k] = (2**.5 * z(1 - a[1]), 2**.5 * z(1 - a[3]), a[0], a[2])
    print(f'   templates from {k[1]:2d} trials ({k[0]:5s}): {a[0]:.3f}, d\' {D[k][0]:.2f} | {a[2]:.3f}, d\' {D[k][1]:.2f}')
for col, nm in ((0, 'plain'), (1, 'projection')):
    n = np.array([1, 2, 3]); y = np.array([1 / D[('same', i)][col]**2 for i in n])
    b, a = np.polyfit(1 / n, y, 1)
    n15 = 1 / (a + b / 15)**.5
    print(f'   {nm}: 1/d\'^2 = {a:.4f} + {b:.4f} / n from the same recording -> d\' with 15 trials as good as same-day ones {n15:.2f} (measured with all 15: {D[("all", 15)][col]:.2f}), '
          f'without template error {1 / max(a, 1e-9)**.5:.2f}; other recordings: 12 trials count as {b / max(1 / D[("other", 12)][col]**2 - a, 1e-9):.1f} same-day trials')
print(f'   {time.time() - t0:.0f}s')
