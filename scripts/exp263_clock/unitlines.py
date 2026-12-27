"""EXP263: steady rhythms in SINGLE neurons (spec.py and lines.py pooled all of them: a rhythm carried by one of 78 neurons would have been invisible).
Power spectrum of every neuron's spike train within a trial, 4 Hz steps up to 15 kHz, mean over trials minus the part locked to the stimulus, per spike (1 = random times). Reported: narrow lines, as height above the median of the
neighbouring 40 frequencies in units of the error. Known trials only, a diagnosis.     usage: unitlines.py mouse session [trials]"""
import sys
import time
import numpy as np
from scipy import fft
t0 = time.time()
m, ses, nt = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 5000
z = np.load(f'/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/train/{m}/session{ses}.npz')
tp, s, u = z['trial_ptr'], z['spike_samples'], z['unit_index']
U = int(u.max()) + 1
N = 7500
pick = np.sort(np.random.default_rng(0).choice(len(tp) - 1, min(nt, len(tp) - 1), replace=False))
F = N // 2 + 1
P, A, n = np.zeros((U + 1, F)), np.zeros((U + 1, F), complex), np.zeros(U + 1)
for a in range(0, len(pick), 8):
    X = np.zeros((8, U + 1, N), 'f4')
    for b, i in enumerate(pick[a:a + 8]):
        q = slice(tp[i], tp[i + 1])
        np.add.at(X[b], (u[q], np.minimum(s[q], N - 1)), 1)
    X[:, U] = X[:, :U].sum(1)
    n += X.sum((0, 2))
    Y = fft.rfft(X, axis=2, workers=2)
    P += (Y.real**2 + Y.imag**2).sum(0); A += Y.sum(0)
K = len(pick)
free = (P / K - np.abs(A / K)**2) / (n / K)[:, None]
err = 1 / np.sqrt(K)
f = np.arange(F) * 30000 / N
out = []
for c in range(U + 1):
    if n[c] / K < .3:
        continue
    y = free[c]
    pad = np.pad(y, 20, mode='reflect')
    med = np.median(np.lib.stride_tricks.sliding_window_view(pad, 41), axis=1)
    h = (y - med) / (err * np.maximum(med, .3))
    k = np.flatnonzero((h > 6) & (f > 20))
    out += [(round(float(h[i]), 1), int(f[i]), 'all' if c == U else c, round(float(y[i]), 2), round(float(med[i]), 2), round(float(n[c] / K), 1)) for i in k]
out.sort(reverse=True)
print(f'{m} {ses}: {K} trials, {U} neurons, {F} frequencies | narrow lines above 6 errors: {len(out)} (height, Hz, neuron, power, neighbours, spikes per trial) | {time.time() - t0:.0f}s')
print('   ', out[:24])
fr, ct = np.unique([o[1] for o in out], return_counts=True)
print('    frequencies seen in most neurons:', [(int(a), int(b)) for a, b in sorted(zip(fr, ct), key=lambda x: -x[1])[:12]], flush=True)
