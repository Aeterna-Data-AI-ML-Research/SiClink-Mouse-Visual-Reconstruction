"""EXP263: silent stretches of the whole population INSIDE a trial. A spike sorter that works in fixed batches can leave a dead zone of fixed length at every batch border; it would show as
an edge in the histogram of silent stretches (as the edge at 79 samples for the end of a trial) and would sit at a place in the trial that moves slowly with time: a clock.
Raw training trials; a DIAGNOSIS.      usage: gaps.py mouse session"""
import sys
import numpy as np
m, ses = sys.argv[1], sys.argv[2]
z = np.load(f'/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/train/{m}/session{ses}.npz')
tp, s = z['trial_ptr'], z['spike_samples'].astype('i8')
n = len(tp) - 1
tr = np.repeat(np.arange(n), np.diff(tp))
same = tr[1:] == tr[:-1]
g = (s[1:] - s[:-1])[same]                                                  # silent stretch between two neighbouring spikes of a trial (any units)
st = s[:-1][same]
print(f'{m} session {ses}: {len(g)} stretches inside trials; mean {g.mean():.1f} samples')
h = np.bincount(np.clip(g, 0, 260), minlength=261)
print('   stretches per length, 60 to 130 samples: ' + ' '.join(str(v) for v in h[60:131]))
print('   ratio of each length to the one before, 150 to 170: ' + ' '.join(f'{h[i] / max(h[i - 1], 1):.2f}' for i in range(150, 171)))
r = np.log(h[40:200].clip(1))
k = np.arange(40, 200)
a, b = np.polyfit(k[:30], r[:30], 1)
print(f'   fall per sample fitted on 40 to 70: {a:.4f}; observed / fitted at 75, 79, 85, 100, 120, 158, 180: ' + ' '.join(f'{h[i] / np.exp(a * i + b):.2f}' for i in (75, 79, 85, 100, 120, 158, 180)))
big = g >= 79
hp = np.bincount(st[big] // 500, minlength=15)
al = np.bincount(st // 500, minlength=15)
print('   share of stretches of 79 or more by where they start in the trial (steps of 500 samples): ' + ' '.join(f'{a_ / max(b_, 1) * 1000:.1f}' for a_, b_ in zip(hp, al)) + '  (per 1000 stretches)')
first = np.array([s[tp[i]] if tp[i + 1] > tp[i] else 0 for i in range(n)])
hf = np.bincount(np.clip(first, 0, 200), minlength=201)
print('   trials per sample of the first spike, 60 to 110: ' + ' '.join(str(v) for v in hf[60:111]))
