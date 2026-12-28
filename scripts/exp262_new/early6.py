"""EXP262: does a character in recording 6 always follow the SAME character? The picture cannot act on the cortex in the first 30 to 40 ms of its window; what repeats there from trial to trial of one character must come from the character before.
Repeatable variation between characters per step of time (covariance between different trials of one character, summed over units), in units of the trial noise.  Recordings 1 to 4 (order differs from pass to pass) are the control.
Training recordings; the Task 4 test recordings are only counted here, nothing is fed back.      usage: early6.py"""
import numpy as np
from pathlib import Path
T = Path('/tmp/siclink260')
def rep(Y):
    """[characters, trials, units, steps] -> repeatable variance and noise variance per step, with the error of the first (characters halved at random)"""
    Y = Y - Y.mean((0, 1)); K = Y.shape[1]; s = Y.sum(1); c = (s**2 - (Y**2).sum(1)) / (K * (K - 1)); n = ((Y - Y.mean(1, keepdims=True))**2).sum(1) / (K - 1); e = c.sum(1); return c.sum(1).mean(0), n.sum(1).mean(0), e.std(0) / len(e)**.5
for m, u in (('mice1', (134, 125)), ('mice2', (78, 68))):
    for r in (1, 2, 3, 4, 6):
        z = np.load(T / f'f_{m}_{r}.npz'); n = u[r == 6]
        for part in ('tr', 'te'):
            Y = z[part].astype('f4'); Y = Y.reshape(*Y.shape[:2], n, -1); k = Y.std((0, 1)).mean(1); Y = Y[:, :, k > 1e-6] / k[k > 1e-6][None, None, :, None]; s, v, e = rep(Y)
            print(f'{m} recording {r} {"training" if part == "tr" else "test    "} {Y.shape}: repeatable / noise per step, in 1000: ' + ' '.join(f'{1000 * a / b:6.1f}' for a, b in zip(s, v)) + ' | error ' + ' '.join(f'{1000 * a / b:.1f}' for a, b in zip(e[:3], v[:3])), flush=True)
