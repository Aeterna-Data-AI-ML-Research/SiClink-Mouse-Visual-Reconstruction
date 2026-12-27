"""EXP262: a test on all 2,748 training characters instead of 343. Part k (0-7) is predicted by models that never saw it: r_k (kind u) and q_k (kind v); part 0: u1 and v1.
Needs e_{mouse}_6_R{k}.npz and _Q{k}.npz from predict.py (all images of the pool). Writes e_.._E{k}.npz (average), oofR, oofQ, oofE_{mouse}.npz (honest predictions of all characters) and bad{k}.npy:
recombined practice images that contain a half of a character of part k (as pool2.py finds them), left out when part k is scored.      usage: folds.py"""
import numpy as np
import torch
from pathlib import Path
T, dev = Path('/tmp/siclink260'), 'cuda'
p = np.load(T / 'pool.npz')
img, kind = p['images'], p['kind']
parts = np.array_split(np.random.default_rng(9).permutation(2748), 8)
parts[0] = np.random.default_rng(9).permutation(2748)[:343]
k2 = np.flatnonzero(kind == 2)
X = torch.tensor(img[k2] >= 128, device=dev).float()
with torch.no_grad():
    for k, held in enumerate(parts):
        H, bad = torch.tensor(img[held] >= 128, device=dev).float(), torch.zeros(len(X), dtype=torch.bool, device=dev)
        for ax in (0, 1):
            for half in (slice(0, 26), slice(38, 64)):
                a = (X[:, half] if ax == 0 else X[:, :, half]).reshape(len(X), -1)
                for s in range(-3, 4):
                    h = torch.roll(H, s, 1 + ax)
                    h = (h[:, half] if ax == 0 else h[:, :, half]).reshape(len(H), -1)
                    i = a @ h.T
                    bad |= ((i / (a.sum(1)[:, None] + h.sum(1)[None] - i).clamp_min(1) > .97) & (h.sum(1)[None] > 60)).any(1)
        np.save(T / f'bad{k}.npy', k2[bad.cpu().numpy()])
        print(f'part {k}: {len(held)} characters, {int(bad.sum())} recombined images left out', flush=True)
for m in ('mice1', 'mice2'):
    O = {}
    for k in range(8):
        e = {v: np.load(T / f'e_{m}_6_{v}{k}.npz') for v in 'RQ'}
        assert (e['R']['held'] == e['Q']['held']).all() and set(e['R']['held']) == set(parts[k])
        P = {v: e[v]['pred'].astype('f4') for v in 'RQ'}
        P['E'] = (P['R'] + P['Q']) / 2
        np.savez(T / f'e_{m}_6_E{k}.npz', pred=P['E'].astype('f2'), held=e['R']['held'], W=e['R']['W'])
        for v in 'RQE':
            O.setdefault(v, np.zeros((2748, P['E'].shape[1]), 'f4'))[parts[k]] = P[v][parts[k]]
    for v in 'RQE':
        i = np.sort(np.concatenate(parts))                             # one character is in no part (344 + 3 x 344 + 4 x 343, part 0 without its last)
        assert len(set(i)) == len(i) == 2747
        np.savez(T / f'oof{v}_{m}.npz', ids=i, pred=O[v][i])
    print(m, 'honest predictions of all characters saved', flush=True)
