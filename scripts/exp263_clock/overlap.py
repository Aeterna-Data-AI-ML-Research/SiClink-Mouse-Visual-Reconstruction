"""EXP263: do the 250 ms windows of consecutive trials OVERLAP by a few samples? The hosts cut every trial at a photodiode edge, and the patch under the photodiode changes polarity at every
transition, so rising and falling edges may be detected with different delays: every second window would then start early and share its first samples with the end of the trial before.
A spike in the shared samples is in both trials (same unit; place from the end of one = overlap - place from the start of the other). Such exact repeats would give the neighbour of a trial with certainty.
Test without any order: all pairs of trials, votes for (trial, other trial, overlap) from spikes in the last and first W samples; a real overlap shows as cells with several votes at ONE overlap value.
Raw training trials only; a DIAGNOSIS.      usage: overlap.py mouse session [W samples]"""
import sys
import time
import numpy as np
t0 = time.time()
m, ses = sys.argv[1], sys.argv[2]
W = int(sys.argv[3]) if len(sys.argv) > 3 else 150
z = np.load(f'/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/train/{m}/session{ses}.npz')
tp, s, u = z['trial_ptr'], z['spike_samples'].astype('i8'), z['unit_index'].astype('i8')
n = len(tp) - 1
tr = np.repeat(np.arange(n), np.diff(tp))
print(f'{m} session {ses}: {n} trials, {len(s)} spikes, largest sample {s.max()}, spikes at sample 0: {np.sum(s == 0)}, at 7499: {np.sum(s == 7499)}; in the first 30 samples {np.sum(s < 30)}, in the last 30 {np.sum(s >= 7470)} (a flat rate gives {len(s) * 30 / 7500:.0f})', flush=True)
h = np.bincount(s[s < 300] // 10, minlength=30); t = np.bincount((7499 - s[s >= 7200]) // 10, minlength=30)
print('   spikes per 10 samples from the start: ' + ' '.join(str(v) for v in h[:15]))
print('   spikes per 10 samples from the end:   ' + ' '.join(str(v) for v in t[:15]))
tail, head = s >= 7500 - W, s < W
ta, tt, tu = 7500 - s[tail], tr[tail], u[tail]                              # place from the end (1..W)
hb, ht, hu = s[head], tr[head], u[head]                                     # place from the start (0..W-1)
keys = []
for k in range(int(u.max()) + 1):
    a, b = np.flatnonzero(tu == k), np.flatnonzero(hu == k)
    if len(a) == 0 or len(b) == 0:
        continue
    D = ta[a][:, None] + hb[b][None]                                        # overlap that would make the two spikes one
    ok = (tt[a][:, None] != ht[b][None]) & (D <= W)
    i, j = np.nonzero(ok)
    keys.append((tt[a][i] * n + ht[b][j]) * (W + 1) + D[i, j])
keys = np.concatenate(keys)
print(f'   votes {len(keys)} | {time.time() - t0:.0f}s', flush=True)
uq, c = np.unique(keys, return_counts=True)
dl = uq % (W + 1)
for v in (1, 2, 3, 4, 5):
    print(f'   cells with {v}{"+" if v == 5 else ""} votes: {np.sum(c == v) if v < 5 else np.sum(c >= 5)}')
exp2 = len(keys)**2 / 2 / (n * n * W)
print(f'   by chance about {exp2:.0f} cells with two votes and {len(keys)**3 / 6 / (n * n * W)**2:.1f} with three')
for v in (2, 3):
    hh = np.bincount(dl[c >= v], minlength=W + 1)
    o = np.argsort(-hh)[:12]
    print(f'   overlap values with the most cells of {v}+ votes: ' + ', '.join(f'{i}: {hh[i]}' for i in sorted(o)) + f' (median over all values {np.median(hh[1:]):.0f})')
big = np.flatnonzero(c >= 3)
if len(big):
    pr = uq[big] // (W + 1)
    a, b = pr // n, pr % n
    print(f'   trials that are the first of a cell with 3+ votes: {len(set(a.tolist()))} of {n}; with more than one partner: {np.sum(np.bincount(a, minlength=n) > 1)}')
    np.savez(f'/tmp/siclink262/overlap_{m}_{ses}.npz', a=a, b=b, d=dl[big], c=c[big])
print(f'   {time.time() - t0:.0f}s')
