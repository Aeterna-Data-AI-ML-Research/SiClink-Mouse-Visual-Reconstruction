"""EXP257: do the 20 repeats of Task 1 follow a presentation order that the recordings share?
For each recording: how well the last 50 ms of a trial match the first 50 ms of another (whitened, linear). Per pair of characters: the strongest of the 400 trial pairs minus the
average, which removes everything that depends on the characters alone. Shared order -> the strong pairs are the same in different recordings."""
import json, numpy as np
from gallery import *
D = R / 'data/official_dataset'
z = np.load(OUT / 't1_clean.npz'); top = z['top']; ar = np.arange(340)
def views(path, U):
    with np.load(path) as q: ptr, t, u = q['trial_ptr'], q['spike_samples'], q['unit_index']
    n = len(ptr) - 1; tr = np.repeat(np.arange(n), np.diff(ptr)); f = lambda a, b: np.sqrt(np.bincount(tr[(t >= a) & (t < b)] * U + u[(t >= a) & (t < b)], minlength=n * U).reshape(n, U) + .375)
    return f(0, 1500), f(6000, 7500), int(t.max())
Ks = []; within = []
for r, (m, s) in enumerate([(m, s) for m in M for s in range(1, 5)]):
    U = dict(mice1=134, mice2=78)[m]; a, b, tm = views(D / f'test/task1/{m}/session{s}.npz', U)
    inv = np.argsort(top[r]); idx = (inv[:, None] * 20 + np.arange(20)).ravel(); a, b = a[idx].reshape(340, 20, U), b[idx].reshape(340, 20, U)
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True); g = lambda x: (x.reshape(-1, U) / x.reshape(-1, U).std(0)); a, b = g(a), g(b)
    S = b @ a.T / U; S = (S - S.mean(1, keepdims=True)) / S.std(1, keepdims=True); S = np.sort(S.reshape(340, 20, 340, 20).transpose(0, 2, 1, 3).reshape(340, 340, 400), 2)
    K = S[:, :, -1] - S.mean(2); K[ar, ar] = np.nan; K -= np.nanmean(K, 1, keepdims=True); K -= np.nanmean(K, 0, keepdims=True); Ks.append(np.nan_to_num(K)); within.append((round(float(S[:, :, -1].max()), 2), tm))
c = np.corrcoef([k.ravel() for k in Ks]); print('strongest score, last sample', within); print('correlation of the pair tables between recordings'); print(np.round(c, 3)); sh = np.corrcoef(Ks[0].ravel(), Ks[1][np.random.default_rng(0).permutation(340)].ravel())[0, 1]; print('shuffled', round(sh, 4), '| expected noise', round(1 / 340, 4))
