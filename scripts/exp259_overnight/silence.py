"""EXP259: trials in which all recorded neurons go quiet together (forum topic 769644): how many, are they shared by neighbours, and are hidden trials with a pause named worse?     usage: silence.py mouse decode"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp256_order_v2'))
from nce import OUT
G = 2748
m, dec = sys.argv[1:3]
A = []
for j in range(1, 5):
    e = np.load(OUT / f'ev_{m}_{j}.npz')
    t, kind, lab = e['t'].astype(int), e['kind'], e['label']
    x = np.where(t >= 0, t, 99999).astype(int)
    x.sort(1)
    n = (t >= 0).sum(1)
    x = np.concatenate([np.zeros((len(x), 1), int), np.minimum(x, 7500), np.full((len(x), 1), 7500)], 1)
    gap = np.diff(x, axis=1).max(1) / 30.
    # what the same number of spikes would give by chance: spikes of the same position in time taken from random trials
    rng = np.random.default_rng(j)
    ok = t >= 0
    allt = t[ok]
    s = np.full(t.shape, 99999)
    s[ok] = rng.permutation(allt)
    s.sort(1)
    s = np.concatenate([np.zeros((len(s), 1), int), np.minimum(s, 7500), np.full((len(s), 1), 7500)], 1)
    ch = np.diff(s, axis=1).max(1) / 30.
    print(f'{m} recording {j}: spikes per trial {n.mean():.0f}; longest common pause: median {np.median(gap):.0f} ms; 50 ms or more in {(gap >= 50).mean():.4f} of the trials (spikes shuffled between trials: {(ch >= 50).mean():.4f}); 30 ms or more {(gap >= 30).mean():.4f} ({(ch >= 30).mean():.4f})')
    i0 = np.flatnonzero(kind == 0)
    i0 = i0[np.argsort(lab[i0], kind='stable')].reshape(G, 4)
    h = np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[:int(.2 * G)])
    r = np.load(OUT / f'ctx_{dec}_{m}_{j}.npy')[G:].argmax(1) == h
    A.append(np.stack([gap[i0[h, 3]], r, n[i0[h, 3]]]))
g, r, n = np.concatenate(A, 1)
for lo, hi in ((0, 15), (15, 20), (20, 30), (30, 50), (50, 999)):
    q = (g >= lo) & (g < hi)
    print(f'   hidden trials with a longest pause of {lo}-{hi} ms: {q.mean():.3f}, named right {r[q].mean() if q.any() else float("nan"):.3f}')
