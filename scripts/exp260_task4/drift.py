"""EXP260: were the test shapes shown in a block of their own, or mixed with the training characters? Uses only the spikes, no order and no names of test samples.
Drift moves the responses slowly. If the 20 repeats of a shape lie in one block, they share the state of that block: (1) the spread between repeats is smaller than for training characters
in the directions of the drift, (2) the average over all test shapes is displaced along these directions.
Directions of the drift: the pre-stimulus-free estimate from the training trials, principal axes of (spread between repeats) relative to the spread expected from spike noise (neighbouring time steps).
usage: drift.py"""
from pathlib import Path
import numpy as np
T = Path('/tmp/siclink260')
for m, j in (('mice1', 1), ('mice2', 1), ('mice1', 6), ('mice2', 6)):
    z = np.load(T / f'f_{m}_{j}.npz')
    tr, te = z['tr'], z['te']
    U = tr.shape[2] // 12
    # one number per unit and trial: the mean over the 12 steps (slow states change the whole rate)
    a, b = tr.reshape(*tr.shape[:2], U, 12).mean(3), te.reshape(*te.shape[:2], U, 12).mean(3)
    ra, rb = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    K, L = a.shape[1], b.shape[1]
    Ca = np.einsum('nki,nkj->ij', ra, ra) / (len(a) * (K - 1))
    Cb = np.einsum('nki,nkj->ij', rb, rb) / (len(b) * (L - 1))
    ev, V = np.linalg.eigh(Ca)
    V = V[:, ::-1][:, :8]
    na, nb = np.diag(V.T @ Ca @ V), np.diag(V.T @ Cb @ V)
    ma, mb = a.mean((0, 1)) @ V, b.mean((0, 1)) @ V
    # spread of the shape averages beyond noise = signal; the displacement is given in units of the signal spread of the training characters
    sa = np.sqrt((np.var(a.mean(1) @ V, 0) - na / K).clip(1e-6))
    print(f'{m} recording {j}: spread between repeats, test / training, in the 8 widest shared directions {(nb / na).round(2)}, all units {np.trace(Cb) / np.trace(Ca):.3f}')
    print(f'      displacement of the test average, in trial spreads {((mb - ma) / np.sqrt(na)).round(2)}; units moved by more than 4 standard errors: '
          f"{np.mean(np.abs(b.mean((0, 1)) - a.mean((0, 1))) > 4 * np.sqrt(np.diag(Ca) / (len(b) * L) + np.var(b.mean(1), 0) / len(b))):.2f}")
