"""EXP263: the last samples of the 250 ms window hold fewer spikes than the rest (overlap.py). Per trial: how far before the end is the last spike, how far after the start the first?
If some trials are cut short at a fixed place, the gap before the end piles up at one value.      usage: tail.py mouse session [split: train|test]"""
import sys
import numpy as np
m, ses = sys.argv[1], sys.argv[2]
sp = sys.argv[3] if len(sys.argv) > 3 else 'train'
D = '/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset'
z = np.load(f'{D}/train/{m}/session{ses}.npz' if sp == 'train' else f'{D}/test/{sp}/{m}/session{ses}.npz')
tp, s = z['trial_ptr'], z['spike_samples'].astype('i8')
n = len(tp) - 1
cnt = np.diff(tp)
ok = cnt > 0
last = np.array([s[tp[i + 1] - 1] if cnt[i] else -1 for i in range(n)])
first = np.array([s[tp[i]] if cnt[i] else -1 for i in range(n)])
L, F = 7499 - last[ok], first[ok]
print(f'{m} session {ses} {sp}: {n} trials, {cnt.mean():.0f} spikes a trial; mean gap between spikes {7500 / cnt.mean():.1f} samples')
for nm, x in (('gap before the end', L), ('gap after the start', F)):
    print(f'   {nm}: median {np.median(x):.0f}; share above 40 / 60 / 80 / 100 / 150 / 300 samples: ' + ' / '.join(f'{np.mean(x > v):.3f}' for v in (40, 60, 80, 100, 150, 300)))
    h = np.bincount(np.clip(x, 0, 199) // 5, minlength=40)
    print('      trials per 5 samples of gap, 0 to 200: ' + ' '.join(str(v) for v in h))
big = L > 70
print(f'   trials with more than 70 empty samples at the end: {big.sum()} ({big.mean():.1%}); their gap: 5% {np.quantile(L[big], .05):.0f}, 25% {np.quantile(L[big], .25):.0f}, median {np.median(L[big]):.0f}, 75% {np.quantile(L[big], .75):.0f}, 95% {np.quantile(L[big], .95):.0f}')
h = np.bincount(L[(L >= 60) & (L < 130)] - 60, minlength=70)
print('      trials per sample of gap, 60 to 129: ' + ' '.join(str(v) for v in h))
print(f'   spikes a trial: short trials {cnt[ok][big].mean():.0f}, the others {cnt[ok][~big].mean():.0f}; gap after the start of short trials: median {np.median(F[big]):.0f}, of the others {np.median(F[~big]):.0f}')
np.save(f'/tmp/siclink262/tail_{m}_{ses}_{sp}.npy', L)
