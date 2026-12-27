"""EXP262: raw spike counts in 10 ms steps: how much of the variation between characters REPEATS from trial to trial of the same character, step by step from the very start of the window? Light needs 30 to 40 ms to reach the cortex:
anything repeatable before that comes from the character before, so it can only repeat if the SAME character came before in (some of) the repeats. Recordings 1 to 4: five passes with different orders; recording 6: unknown.
Units with few spikes left out; repeatable covariance / noise, in 1000, and z = value / error over characters.  Diagnosis, nothing is fed back.      usage: pred6.py"""
import numpy as np
from pathlib import Path
U = Path('/Volumes/pics/kaggle/SiClink/Untitled/data'); S6 = U / 'raw/task4_release_2026-12-25/siclink_competition_files/siclink_chinese_character_decoding_dataset'; OUT = Path('/tmp/siclink262/diag')
def counts(f, n, step=300):
    z = np.load(f); names = z.files; t, u, off = (z[k] for k in KEY(names)); tr = np.repeat(np.arange(len(off) - 1), np.diff(off)); nt = len(off) - 1; b = np.minimum(t.astype('i8') // step, 24)
    C = np.zeros((nt, n * 25), 'f4'); np.add.at(C, (tr, u.astype('i8') * 25 + b), 1); return C.reshape(nt, n, 25), z
def KEY(n): return ['spike_samples', 'unit_index', 'trial_ptr']
if __name__ == '__main__':
    for m, nn in (('mice1', (134, 125)), ('mice2', (78, 68))):
        for r in (1, 2, 3, 4, 6):
            D = S6 if r == 6 else U / 'official_dataset'; n = nn[r == 6]
            for part, f in (('training', D / f'train/{m}/session{r}.npz'), ('test', D / f'test/task{4 if r == 6 else 1}/{m}/session{r}.npz')):
                C, z = counts(f, n); C = C.astype('f4'); K = 20 if part == 'test' else (5 if r == 6 else 4)
                if part == 'training': C = C[np.argsort(z['target'], kind='stable')]
                Y = C.reshape(-1, K, n, 25); np.save(OUT / f'c10_{m}_{r}_{part}.npy', Y.astype('u1')); sd = Y.reshape(-1, n, 25).std(0); ok = Y.mean((0, 1, 3)) > .02; Y = (Y - Y.mean((0, 1)))[:, :, ok] / np.maximum(Y[:, :, ok].std((0, 1, 3)), 1e-3)[None, None, :, None]
                s = Y.sum(1); c = ((s**2 - (Y**2).sum(1)) / (K * (K - 1))).sum(1); v = ((Y - Y.mean(1, keepdims=True))**2).sum(1).sum(1).mean(0) / (K - 1); q, e = c.mean(0), c.std(0) / len(c)**.5
                print(f'{m} rec {r} {part:8s} {ok.sum():3d} units | ' + ' '.join(f'{1000 * a / b:5.1f}' for a, b in zip(q[:12], v[:12])) + ' | z ' + ' '.join(f'{a / b:4.1f}' for a, b in zip(q[:6], e[:6])), flush=True)
