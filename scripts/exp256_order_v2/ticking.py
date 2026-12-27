"""EXP264: units that fire so fast or so regularly that they could be a clock. For every unit and recording: rate, spread of the intervals (CV of the middle 80%), and the strongest narrow line in the spectrum of its spike train within a trial (power against the usual level; 1 = none)."""
import sys
import numpy as np
from clues6 import DATA
G = 2748; f = np.arange(20, 1000, 1.)
for m, nu in (('mice1', 134), ('mice2', 78)):
    out = []
    for j in range(1, 5):
        d = np.load(DATA + f'train/{m}/session{j}.npz'); tp, u, s = d['trial_ptr'], d['unit_index'].astype(int), d['spike_samples'].astype('f8') / 30000; nt = len(tp) - 1; t = np.repeat(np.arange(nt), np.diff(tp))
        for q in range(nu):
            k = u == q; n = k.sum()
            if n / nt / .25 < 15: continue
            tt, ss = t[k], s[k]; o = np.lexsort((ss, tt)); tt, ss = tt[o], ss[o]; isi = np.diff(ss)[tt[1:] == tt[:-1]]; lo, hi = np.quantile(isi, [.1, .9]); sel = tt < 1500; P = np.zeros(len(f))
            for a in range(0, len(f), 100): Z = np.exp(-2j * np.pi * ss[sel][:, None] * f[None, a:a + 100]); S = np.zeros((1500, Z.shape[1]), complex); np.add.at(S, tt[sel], Z); S -= S.mean(0); P[a:a + 100] = (np.abs(S)**2).mean(0) / (sel.sum() / 1500)
            med = np.array([np.median(P[max(0, i - 40):i + 40]) for i in range(len(f))]); r = P / med; i = r[60:].argmax() + 60; out.append((r[i], f'{m} rec {j} unit {q}: {n / nt / .25:.0f} Hz, intervals 10%/50%/90% {1000 * lo:.2f}/{1000 * np.median(isi):.2f}/{1000 * hi:.2f} ms, strongest line {f[i]:.0f} Hz ({r[i]:.1f} times the surroundings), power at low level {P[60:].min():.2f}'))
    out.sort(key=lambda q: -q[0]); print(f'{m}: {len(out)} unit recordings above 15 Hz'); print('\n'.join(q[1] for q in out[:9]), flush=True)
