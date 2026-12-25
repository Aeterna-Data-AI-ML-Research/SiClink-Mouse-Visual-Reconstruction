"""EXP252: confirm that our earlier Task 3 posterior and NeuroCLIP decode the very same trial (repeat 3)."""
import json, numpy as np
from pathlib import Path
from siclink.exp121_core.common import fold_ctx
D = Path('data/official_dataset'); N = 2748; cat = json.loads((D / 'catalog.json').read_text())
R = Path(__file__).resolve().parents[2] / 'runs/exp252_neuroclip_t3'
for m in ('mice1', 'mice2'):
    x = np.load(f'runs/exp228_whitened_v1_cnn/counts_{m}_5bin.npy', mmap_mode='r'); print(m, 'cached counts', x.shape)
    for s in (0, 3):
        b = [b for b in cat['blocks'] if b['split'] == 'train' and b['mouse'] == m and b['session'] == f'session{s+1}'][0]
        z = np.load(D / b['path']); o = np.argsort(z['target'], kind='stable').reshape(N, 4); n = len(z['trial_ptr']) - 1; U = b['n_units']
        tr = np.repeat(np.arange(n), np.diff(z['trial_ptr'])); c = np.bincount(tr * U + z['unit_index'], minlength=n * U).reshape(n, U)[o].astype('f8')
        q = np.asarray(x[s]); q = q.reshape(N, 4, U, -1).sum(-1).astype('f8'); q -= q.mean((0, 1)); c -= c.mean((0, 1))
        r = np.array([[(q[:, a] * c[:, k]).sum() / np.sqrt((q[:, a]**2).sum() * (c[:, k]**2).sum()) for k in range(4)] for a in range(4)])
        print(' session', s + 1, 'match of cached repeat (row) to mine (column)', r.round(2).tolist())
# behavioural check: agreement of the two decoders' errors on the same query, against a different query of the same glyph set
c = fold_ctx(0); ids = np.asarray(c['ids'])
P = np.log(np.load('.cache_tmp/exp216_220/outer_ref_f0_mice1_s0.npy') + 1e-12); Q = np.load(R / 'll_mice1_anscombe_sd0.npy')[:, ids][:, :, ids]
P -= P.mean(1, keepdims=True); P -= P.mean(0); np.fill_diagonal(P, 0)
for s in range(4):
    q = Q[s] - Q[s].mean(1, keepdims=True); q -= q.mean(0); np.fill_diagonal(q, 0); print('error agreement, our session 1 query vs NeuroCLIP session', s + 1, round(float((P * q).sum() / np.sqrt((P**2).sum() * (q**2).sum())), 3))
