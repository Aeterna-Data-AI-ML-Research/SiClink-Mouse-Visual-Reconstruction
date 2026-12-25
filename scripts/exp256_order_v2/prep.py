"""EXP256: one padded spike-event file per recording, holding every trial of a session (training, Task 1, Task 3)."""
import sys; from pathlib import Path; import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp253_shared_time'))
from drift import load, N
OUT = Path(__file__).resolve().parents[2] / 'runs/exp256_order_v2'
if __name__ == '__main__':
    for m in ('mice1', 'mice2'):
        for s in range(1, 5):
            T, U, L, K = [], [], [], []
            for kind, (split, task) in enumerate((('train', None), ('test', 'task1'), ('test', 'task3'))):
                d, nu = load(m, f'session{s}', split, task); p = d['trial_ptr'].astype(np.int64); n = len(p) - 1
                lab = np.repeat(np.arange(len(d['group_ptr']) - 1), np.diff(d['group_ptr'])); assert len(lab) == n
                if kind == 0: lab = d['target'][lab] if len(d['target']) != n else d['target']
                T.append(d['spike_samples'].astype(np.int64)); U.append(d['unit_index'].astype(np.int64)); L.append(lab); K.append(np.diff(p))
                if s == 1: print(m, split, task, 'trials', n, 'samples', len(d['group_ptr']) - 1, 'spikes/trial', round(float(np.diff(p).mean()), 1), 'time range', T[-1].min(), T[-1].max())
            kind = np.repeat([0, 1, 2], [len(x) for x in L]); c = np.concatenate(K); t = np.concatenate(T); u = np.concatenate(U); n = len(c); E = int(c.max())
            tr = np.repeat(np.arange(n), c); o = np.lexsort((t, tr)); t, u = t[o], u[o]; pos = np.arange(len(t)) - np.repeat(np.r_[0, np.cumsum(c)[:-1]], c)
            A = np.full((n, E), -1, 'i2'); B = np.zeros((n, E), 'u1'); A[tr, pos] = t; B[tr, pos] = u
            np.savez(OUT / f'ev_{m}_{s}.npz', t=A, u=B, label=np.concatenate(L).astype('i4'), kind=kind.astype('u1'), units=nu); print(m, s, A.shape, flush=True)
            if s == 1:
                h = np.bincount(t, minlength=7500); print('  spikes per 10 samples: start', h[:60].reshape(-1, 10).sum(1), 'end', h[-60:].reshape(-1, 10).sum(1), 'middle', h[3000:3060].reshape(-1, 10).sum(1))
