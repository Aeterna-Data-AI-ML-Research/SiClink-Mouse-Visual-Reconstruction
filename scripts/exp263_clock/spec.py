"""EXP263: is there a clock in the spike times that is not locked to the stimulus? Any steady rhythm (mains hum, a camera or screen clock, breathing) whose period does not fit the 250 ms trial
advances by a fixed phase from trial to trial, so its phase would give the TIME ORDER of the trials. Per trial: the spectrum of all spikes together, A(f) = sum exp(-2 pi i f t).
Reported per frequency: power locked to the stimulus (|mean A|^2 / mean N) and power that is NOT locked (mean |A - mean A|^2 / N; 1 for spikes at random times).
Training trials only, raw recordings, a DIAGNOSIS.      usage: spec.py mouse session [trials] [fmax] [step]"""
import sys
import time
import numpy as np
t0 = time.time()
m, ses = sys.argv[1], sys.argv[2]
NT = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
FM = float(sys.argv[4]) if len(sys.argv) > 4 else 1000
ST = float(sys.argv[5]) if len(sys.argv) > 5 else 2
z = np.load(f'/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/train/{m}/session{ses}.npz')
tp, s = z['trial_ptr'], z['spike_samples'].astype('f4') / 30000
rng = np.random.default_rng(0)
tr = np.sort(rng.choice(len(tp) - 1, min(NT, len(tp) - 1), replace=False))
idx = np.concatenate([np.arange(tp[i], tp[i + 1]) for i in tr])
own = np.repeat(np.arange(len(tr)), [tp[i + 1] - tp[i] for i in tr])
n = np.bincount(own, minlength=len(tr)).astype('f4')
t = s[idx]
F = np.arange(ST, FM + ST / 2, ST)
lock, free = np.zeros(len(F)), np.zeros(len(F))
for a in range(0, len(F), 16):
    f = F[a:a + 16]
    ph = np.exp(-2j * np.pi * t[:, None] * f[None]).astype('c8')
    A = np.zeros((len(tr), len(f)), 'c8')
    np.add.at(A, own, ph)
    mu = A.mean(0)
    lock[a:a + 16] = np.abs(mu)**2 / n.mean()
    free[a:a + 16] = (np.abs(A - mu)**2 / n[:, None]).mean(0)
print(f'{m} session {ses}: {len(tr)} trials, {n.mean():.0f} spikes a trial, {len(F)} frequencies up to {FM:.0f} Hz | {time.time() - t0:.0f}s', flush=True)
base = np.array([np.median(free[max(0, i - 15):i + 16]) for i in range(len(F))])
ex = free - base
o = np.argsort(-ex)[:14]
print('   not locked, largest peaks above the neighbourhood (frequency: power, neighbourhood): ' + ', '.join(f'{F[i]:.0f}: {free[i]:.3f} ({base[i]:.3f})' for i in sorted(o)))
print('   not locked, by band: ' + ', '.join(f'{a}-{b} Hz {free[(F >= a) & (F < b)].mean():.3f}' for a, b in ((2, 10), (10, 30), (30, 48), (48, 52), (52, 58), (58, 62), (62, 98), (98, 102), (102, 118), (118, 122), (122, 300), (300, 1000)) if ((F >= a) & (F < b)).any()))
o = np.argsort(-lock)[:10]
print('   locked to the stimulus, largest: ' + ', '.join(f'{F[i]:.0f}: {lock[i]:.2f}' for i in sorted(o)))
np.savez(f'/tmp/siclink262/spec_{m}_{ses}.npz', F=F, lock=lock, free=free)
