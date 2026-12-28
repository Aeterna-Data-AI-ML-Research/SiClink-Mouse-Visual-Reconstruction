"""EXP263: a fine scan for narrow lines in the spike times of single trials: the screen's 144 Hz and its multiples, a backlight near 380 Hz, mains. Power of one trial at frequency f:
|sum over spikes of exp(-2 pi i f t)|^2 / number of spikes (1 = no structure), mean over trials, every 1 Hz. A line of depth m adds about N m^2 / 4 (N = 410 spikes: 1% -> +.01, 5% -> +.26).
Raw training trials; a DIAGNOSIS.     usage: lines.py mouse session [trials] [f0] [f1]"""
import sys
import numpy as np
m, ses = sys.argv[1], sys.argv[2]
nt = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
f0 = float(sys.argv[4]) if len(sys.argv) > 4 else 100
f1 = float(sys.argv[5]) if len(sys.argv) > 5 else 1000
z = np.load(f'/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/train/{m}/session{ses}.npz')
tp, s = z['trial_ptr'], z['spike_samples']
rng = np.random.default_rng(0)
pick = np.sort(rng.choice(len(tp) - 1, min(nt, len(tp) - 1), replace=False))
t = np.concatenate([s[tp[i]:tp[i + 1]] for i in pick]).astype('f8') / 30000
cnt = np.array([tp[i + 1] - tp[i] for i in pick])
ptr = np.concatenate([[0], np.cumsum(cnt)])[:-1]
fs = np.arange(f0, f1 + .5, 1.0)
P = np.zeros(len(fs)); C = np.zeros(len(fs))
for k, f in enumerate(fs):
    e = np.exp(-2j * np.pi * f * t)
    a = np.add.reduceat(e, ptr)
    P[k] = np.mean(np.abs(a) ** 2 / cnt)                                    # all power
    C[k] = np.abs(a.sum()) ** 2 / cnt.sum() / len(cnt)                      # the part with the same phase in every trial (locked to the start of the window), same units
base = np.array([np.median(P[max(0, k - 25):k + 26]) for k in range(len(fs))])
ex = P - base
print(f'{m} session {ses}: {len(pick)} trials, {cnt.mean():.0f} spikes a trial; error of a value about {1 / np.sqrt(len(pick)):.3f}')
print('   power at:    ' + '  '.join(f'{int(f)} Hz {P[np.abs(fs - f).argmin()]:.3f} (around {base[np.abs(fs - f).argmin()]:.3f}, locked {C[np.abs(fs - f).argmin()]:.3f})' for f in (144, 288, 380, 432, 576, 720, 760) if f0 <= f <= f1))
o = np.argsort(-ex)[:12]
print('   largest excess over the neighbourhood: ' + '  '.join(f'{int(fs[i])} Hz +{ex[i]:.3f}' for i in sorted(o)))
o = np.argsort(-C)[:8]
print('   largest locked part: ' + '  '.join(f'{int(fs[i])} Hz {C[i]:.3f}' for i in sorted(o)))
