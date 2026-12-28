"""EXP268: do rhythms of the whole population run across the edge between two neighbouring trials? Cross-correlogram of all spikes in the last 120 ms of trial k with all spikes in the
first 120 ms of trial k+1 (true neighbours in the recovered order, windows are back to back), in 1 ms steps of the time between the two spikes, against the same for trials that are not neighbours.
A rhythm that keeps its phase across the edge shows as ripples in the ratio; a slow shared state only lifts it evenly.     usage: edgeccg.py mouse rec [pairs=3000]"""
import sys
import numpy as np
sys.path.insert(0, '../exp256_order_v2')
from nce import OUT
from passchain import G
from clues6 import CH
D = '/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/'; m, j = sys.argv[1], int(sys.argv[2]); NP = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
d = np.load(D + f'train/{m}/session{j}.npz'); tp, s, tg = d['trial_ptr'], d['spike_samples'].astype('i8'), d['target']
o = np.argsort(tg, kind='stable').reshape(G, 4); post = np.load(OUT / f'passes_t3_{m}.npz')[f'post{j}']; ps, sure = post.argmax(2), post.max(2) > .9
at = -np.ones(5 * G, int); c, r = np.nonzero(sure); at[ps[c, r] * G + c] = o[c, r]
seq = [at[p * G + ch] for p, ch in CH]; A, B = np.concatenate([q[:-1] for q in seq]), np.concatenate([q[1:] for q in seq]); ok = (A >= 0) & (B >= 0); A, B = A[ok], B[ok]
last = np.array([s[tp[i]:tp[i + 1]].max() if tp[i + 1] > tp[i] else 0 for i in range(len(tp) - 1)]); ok = last[A] >= 7421; A, B = A[ok], B[ok]          # first trial surely of full length
rng = np.random.default_rng(0); pick = rng.permutation(len(A))[:NP]; A, B = A[pick], B[pick]; W, L = 3600, 150 * 30
def ccg(A, B):
    h = np.zeros(300)
    for a, b in zip(A, B):
        x = s[tp[a]:tp[a + 1]]; x = x[x >= 7500 - W] - 7500; y = s[tp[b]:tp[b + 1]]; y = y[y < W]
        lag = (y[None, :] - x[:, None]).ravel(); h += np.bincount(lag[lag < 300 * 30] // 30, minlength=300)[:300]
    return h
t, f = ccg(A, B), ccg(A, np.roll(B, 7))
n = np.minimum(np.arange(300) + .5, 240 - np.arange(300) - .5).clip(0)                       # how many ms of overlap give this lag
ratio = t / np.maximum(f, 1); print(f'{m} recording {j}: {len(A)} pairs of true neighbours; spikes per ms-lag bin about {f[20:100].mean():.0f}')
print('ratio true neighbours / other trials by lag (ms):')
for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 5), (5, 8), (8, 12), (12, 20), (20, 30), (30, 50), (50, 80), (80, 120), (120, 180)): print(f'  {lo:3d}-{hi:3d} ms: {t[lo:hi].sum() / f[lo:hi].sum():.4f} +- {1 / np.sqrt(f[lo:hi].sum() / 2):.4f}')
x = ratio[3:150] - np.polyval(np.polyfit(np.arange(3, 150), ratio[3:150], 2), np.arange(3, 150)); sp = np.abs(np.fft.rfft(x * np.hanning(len(x))))**2; fr = np.fft.rfftfreq(len(x), .001)
se = (1 / np.sqrt(f[3:150] / 2)).mean(); k = np.argsort(-sp)[:5]
print(f'ripples of the ratio after taking out the smooth trend: standard deviation {x.std():.4f} (counting noise alone {se:.4f}); strongest frequencies {[(round(float(fr[i])), round(float(sp[i] / np.median(sp)), 1)) for i in k]} (Hz, power / median)')
