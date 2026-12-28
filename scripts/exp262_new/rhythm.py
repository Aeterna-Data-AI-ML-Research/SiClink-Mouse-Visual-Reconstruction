"""EXP262, research only: is there a regular rhythm in the spike recordings (mains hum, an artefact picked up by many units) whose phase could tie neighbouring trials together?
For every recording: spectrum of all spikes of a trial pooled, |sum over spikes of exp(-2 pi i f t)|^2 / number of spikes (1 = Poisson), averaged over trials,
once as it is and once after taking away what is locked to the stimulus onset (the average over trials). Narrow peaks far above the neighbouring frequencies are listed.
usage: rhythm.py folder_with_ev_files [trials=4000] [fmax=1200]"""
import sys
import numpy as np
import torch
from pathlib import Path
D = Path(sys.argv[1]); opt = dict(a.split('=') for a in sys.argv[2:])
NT, FMAX = int(opt.get('trials', 4000)), int(opt.get('fmax', 1200))
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
f = torch.arange(2., FMAX + 1, 2., device=dev)                        # Hz, the window of 250 ms resolves 4 Hz
for m in ('mice2', 'mice1'):
    for j in range(1, 6):
        e = np.load(D / f'ev_{m}_{j}.npz')
        t, u, U = e['t'], e['u'], int(e['units'])
        if j == 1 and m == 'mice2':
            v = t[t >= 0]
            print(f'times: dtype {t.dtype}, shape {t.shape}, min {v.min()}, max {v.max()}, first values {v[:6].tolist()}', flush=True)
        scale = 1 / 30000. if t.max() > 300 else 1e-3                 # samples at 30 kHz or milliseconds
        rng = np.random.default_rng(0)
        rows = np.sort(rng.choice(len(t), min(NT, len(t)), replace=False))
        T = torch.as_tensor(t[rows].astype(np.float32), device=dev)
        ok = T >= 0
        sec = T * scale
        X = torch.zeros(len(rows), len(f), dtype=torch.complex64, device=dev)
        for a in range(0, len(rows), 250):
            ph = -2 * np.pi * sec[a:a + 250, :, None] * f               # [trial, spike, f]
            X[a:a + 250] = (torch.polar(torch.ones_like(ph), ph) * ok[a:a + 250, :, None]).sum(1)
        n = ok.sum(1).float()
        tot = (X.abs()**2).mean(0) / n.mean()
        ind = ((X - X.mean(0))**2).abs().mean(0) / n.mean()
        tot, ind, fr = tot.cpu().numpy(), ind.cpu().numpy(), f.cpu().numpy()
        k = 10
        med = np.array([np.median(np.r_[ind[max(0, i - k):max(0, i - 2)], ind[i + 3:i + k + 1]]) for i in range(len(ind))])
        peak = np.argsort(-(ind / med))[:8]
        band = lambda a, b: float(ind[(fr >= a) & (fr < b)].mean())
        print(f'{m}_{j}: not locked to the onset, by band: 4-12 Hz {band(4, 12):.2f} | 12-30 {band(12, 30):.2f} | 30-45 {band(30, 45):.2f} | 45-55 {band(45, 55):.2f} | 55-65 {band(55, 65):.2f} | 65-95 {band(65, 95):.2f} | 95-105 {band(95, 105):.2f} | 105-300 {band(105, 300):.2f} | 300-1200 {band(300, FMAX + 1):.2f}', flush=True)
        print('         sharpest peaks (Hz: power / neighbours): ' + ', '.join(f'{fr[i]:.0f}: {ind[i]:.2f} / {med[i]:.2f}' for i in sorted(peak)), flush=True)
