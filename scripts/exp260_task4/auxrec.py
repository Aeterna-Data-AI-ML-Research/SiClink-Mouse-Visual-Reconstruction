"""EXP262: training trials of recordings 1-4 (16 repeats of every character) in whitened coordinates, first 400 directions of the repeatable response, as extra material for the matching networks (clip7.py). No test trials.
usage: auxrec.py  -> /tmp/siclink262/up_aux/aux_{mouse}.npz  Y [2748, 16, 400]"""
import time
from pathlib import Path
import numpy as np
import torch
from resp import T, E
out, t0 = Path('/tmp/siclink262/up_aux'), time.time()
out.mkdir(exist_ok=True)
for m in ('mice2', 'mice1'):
    Z = []
    for j in (1, 2, 3, 4):
        a = np.load(T / f'f_{m}_{j}.npz')['tr']
        r = a - a.mean(1, keepdims=True)
        W = E.compute_whitener(r.reshape(-1, a.shape[2]) * np.sqrt(4 / 3), alpha=.45)
        W = W.cpu().numpy() if torch.is_tensor(W) else W
        z = a @ W.astype('f4')
        Z.append(z - z.mean((0, 1)))
    Z = np.concatenate(Z, 1)
    s = Z.sum(1).astype('f8')
    C = (s.T @ s - sum((Z[:, k].T.astype('f8') @ Z[:, k]) for k in range(16))) / (len(Z) * 16 * 15)
    ev, V = np.linalg.eigh((C + C.T) / 2)
    Y = Z @ V[:, ::-1][:, :400].astype('f4').copy()
    np.savez(out / f'aux_{m}.npz', Y=Y.astype('f2'))
    print(m, Y.shape, 'repeatable variance', ev[::-1][:5].round(2), f'{time.time() - t0:.0f}s', flush=True)
