"""EXP272: does a new Task 4 shape always follow the SAME other picture? Characters follow each other without a gap, and the response starts 40 to 50 ms after a picture comes on,
so the first 30 ms of a window still belong to the picture BEFORE. If the 20 repeats of a shape share their forerunner, the population count in those first 30 ms differs reliably
between shapes; if the forerunner changes from repeat to repeat it does not. Per 10 ms bin: the repeatable part of the differences between shapes (covariance of the shape means of
two halves of the repeats, summed over units) as a share of the same quantity in the best bin. Training characters of the same session (5 repeats, 2 + 2) as the comparison.
Spikes only; uses the unlabelled Task 4 test recordings (hosts' FAQ of Dec 28). This computer only.      usage: early.py mouse"""
import sys
import numpy as np
m = sys.argv[1]; D = '/Volumes/pics/kaggle/SiClink/Untitled/data/raw/task4_release_2026-12-25/siclink_competition_files/siclink_chinese_character_decoding_dataset'; rng = np.random.default_rng(0)


def counts(f, B=25):
    z = np.load(f); tp, s, u = z['trial_ptr'], z['spike_samples'].astype('i8'), z['unit_index'].astype('i8'); n = len(tp) - 1; U = int(u.max()) + 1
    tr = np.repeat(np.arange(n), np.diff(tp)); b = np.clip(s // 300, 0, B - 1); x = np.zeros((n, B, U), 'f4'); np.add.at(x, (tr, b, u), 1); return x, z


def rel(x, ia, ib):
    """x [shapes, repeats, bins, units] -> repeatable between-shape variance per bin (sum over units)"""
    a, b = x[:, ia].mean(1), x[:, ib].mean(1); a, b = a - a.mean(0), b - b.mean(0); return (a * b).sum((0, 2)) / len(a)


x, z = counts(f'{D}/test/task4/{m}/session6.npz'); g = z['group_ptr']; assert (np.diff(g) == 20).all(); te = x.reshape(300, 20, *x.shape[1:])
xt, zt = counts(f'{D}/train/{m}/session6.npz'); lab = zt['target']
u, inv = np.unique(lab, return_inverse=True); order = np.argsort(inv, kind='stable'); nrep = np.bincount(inv); keep = np.flatnonzero(nrep >= 4)
first = np.concatenate([[0], np.cumsum(nrep)[:-1]]); trn = np.stack([xt[order[first[c]:first[c] + 4]] for c in keep])
full = rel(te, np.arange(0, 20, 2), np.arange(1, 20, 2)); few = np.mean([rel(te[:, rng.permutation(20)[:4]], [0, 1], [2, 3]) for _ in range(30)], 0); t4 = np.mean([rel(trn[:, rng.permutation(4)], [0, 1], [2, 3]) for _ in range(10)], 0)
se = np.std([rel(te[rng.permutation(300)[:150]], np.arange(0, 20, 2), np.arange(1, 20, 2)) for _ in range(40)], 0) / np.sqrt(2)
print(f'{m}: {te.shape[-1]} units; new shapes {te.shape[0]} x 20 repeats, training characters {len(keep)} x 4 repeats; mean spikes per 10 ms bin: new {te.mean((0, 1, 3)).sum() * te.shape[-1] / 25:.1f}')
print('   bin (ms) | new shapes, 10 + 10 (share of best bin, about +- se) | new shapes 2 + 2 | training characters 2 + 2')
for b in range(25): print(f'   {b * 10:3d}-{b * 10 + 10:3d} | {full[b] / full.max():+.3f} +- {se[b] / full.max():.3f} | {few[b] / few.max():+.3f} | {t4[b] / t4.max():+.3f}')
print(f'   first 30 ms as a share of the best 30 ms: new shapes {full[:3].sum() / max(full[i:i + 3].sum() for i in range(23)):+.3f}, training characters {t4[:3].sum() / max(t4[i:i + 3].sum() for i in range(23)):+.3f}')
