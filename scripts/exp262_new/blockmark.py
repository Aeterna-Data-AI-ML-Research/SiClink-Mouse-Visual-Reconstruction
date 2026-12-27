"""EXP262, idea 4 of ideas_claude-fable-5-2.md: does the sorting program leave a mark (missing or doubled spikes) at the borders of its blocks? Labelled trials of recordings 1 to 4 with their places in the recovered order; no test recording is read.
  blockmark.py prep          (Mac) writes marks.npz: for every recording the longest unbroken stretch of the order: number of the trial in the stretch and time of every spike
  blockmark.py scan [ctl=1]  (graphics card) folds the times with candidate block lengths and trial lengths, looks for a narrow gap or peak; ctl=1: trials in random places"""
import sys
import time
from pathlib import Path
import numpy as np
T, t0, G, P = Path('/tmp/siclink260'), time.time(), 2748, 5
if sys.argv[1] == 'prep':
    O = Path('/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2')
    J = np.load(O / 'joint_g3r.npz')
    nx, out = np.where(J['p'] > .5, J['j'], -1), {}
    runs = []
    for p in range(P):
        start = np.setdiff1d(np.arange(G), nx[p][nx[p] >= 0])
        for s in start:
            c, k = [s], nx[p, s]
            while k >= 0 and len(c) <= G:
                c.append(k)
                k = nx[p, k]
            runs.append((p, np.array(c)))
    runs.sort(key=lambda r: -len(r[1]))
    print('longest stretches', [len(r[1]) for r in runs[:8]])
    for m in ('mice1', 'mice2'):
        Z = np.load(O / f'passes_t3_{m}.npz')
        for j in range(1, 5):
            e, f = np.load(O / f'ev_{m}_{j}.npz'), Z[f'post{j}']
            i = np.where(e['kind'] == 0)[0]
            full = i[np.argsort(e['label'][i], kind='stable')]
            k, sure = f.argmax(1), f.max(1)
            at = np.where(sure > .9, 4 * np.arange(G)[:, None] + k, -1).T
            for q, (p, c) in enumerate(runs[:5]):
                tr = at[p, c]
                ok = np.flatnonzero(tr >= 0)
                t = e['t'][full[tr[ok]]]
                r, h = np.nonzero(t >= 0)
                out[f'{m}_{j}_{q}_n'], out[f'{m}_{j}_{q}_t'] = ok[r].astype('i4'), t[r, h].astype('i4')
    np.savez_compressed(T / 'marks.npz', **out)
    print({k: len(v) for k, v in list(out.items())[:4]}, f'{time.time() - t0:.0f}s')
else:
    import torch
    dev, ctl = 'cuda', 'ctl=1' in sys.argv
    z = np.load(T / 'marks.npz')
    B, rng = 5, np.random.default_rng(1)                                # histogram steps of 5 samples (1/6 ms)
    only = [a[5:].split(',') for a in sys.argv if a.startswith('only=')]
    for key in only[0] if only else sorted(k[:-2] for k in z.files if k.endswith('_n')):
        n, t = z[key + '_n'], z[key + '_t']
        S = n.max() + 1
        if ctl:
            n = rng.permutation(S)[n]
        n, t = torch.as_tensor(n, device=dev, dtype=torch.float64), torch.as_tensor(t, device=dev, dtype=torch.float64)
        ps = torch.bincount((t / B).long(), minlength=7500 // B).float()                # usual response inside a trial, taken out by weights (else a block of 4 or 8 trials shows it)
        we = (ps.mean() / ps.clamp_min(1))[(t / B).long()]
        best = []
        for per in (65600, 65536, 60000, 65472, 131072, 32768, 30000):
            L = torch.arange(7490, 7530, 2.5 * B / S, device=dev, dtype=torch.float64)
            nb = per // B + 1
            lo, hi = (0, 0, 0), (0, 0, 0)
            for a in L.split(max(1, int(2.5e8 // len(n)))):
                ph = (torch.remainder(n[None] * a[:, None] + t[None], per) / B).long()
                h = torch.zeros(len(a), nb, device=dev).scatter_add_(1, ph, we.expand_as(ph))[:, :-1]
                mu = torch.nn.functional.avg_pool1d(torch.nn.functional.pad(h[:, None], (200, 200), mode='circular'), 401, 1)[:, 0]
                for w in (1, 2, 4, 8):
                    q = torch.nn.functional.avg_pool1d(torch.nn.functional.pad(h[:, None], (0, w - 1), mode='circular'), w, 1)[:, 0]
                    s = (q - mu) * w**.5 / mu.clamp_min(1e-3).sqrt()
                    for v, i, sign in ((s.min(), s.argmin(), -1), (s.max(), s.argmax(), 1)):
                        c = (float(v), round(float(a[i // s.shape[1]]), 4), w * B)
                        if sign < 0 and c[0] < lo[0]: lo = c
                        if sign > 0 and c[0] > hi[0]: hi = c
            best.append((per, lo, hi, round(float(mu.mean()), 1)))
        print(f'{key} {S} trials{" random places" if ctl else ""} | gap / peak z by block length: ' + ', '.join(f'{b[0]}: {b[1][0]:.1f} (L {b[1][1]:.2f}, {b[1][2]}) / {b[2][0]:.1f} (L {b[2][1]:.2f}, {b[2][2]})' for b in best) + f' | {time.time() - t0:.0f}s', flush=True)
