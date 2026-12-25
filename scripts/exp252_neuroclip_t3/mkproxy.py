"""EXP252: output images a v10-like decoder would have produced on held-out trials, from its posterior alone (no labels).

The most confident trials get the best glyph, the rest the generated image. The generated share per recording follows the v10 test images.
  python mkproxy.py OUT POSTNAME SYNTHFILE        writes pics_{OUT}_{mouse}_{j}.npz; generated images keep their gray levels, as in v10
"""
import sys, numpy as np
from nc import N, OUT, pictures
from final import ids_of
name, post, syn = sys.argv[1:4]; pix = (pictures()[0] >= 128).astype('u1') * 255; u = np.load(OUT / 'table2.npy').astype('f4'); img = np.load(OUT / f'{syn}.npz')['images'].reshape(2, 4, N, 64, 64); gen = ~np.load(OUT / 'v10_t3_kind.npz')['glyph']
for a, m in enumerate(('mice1', 'mice2')):
    for j in range(4):
        P = np.load(OUT / f'post_{post}_{m}_{j}.npy').astype('f4'); mx = P.max(1); share = gen[[int(s.split('pic')[1]) for s in ids_of(m, j)]].mean(); use = mx < np.quantile(mx, share); x = pix[(P @ u.T).argmax(1)]; x[use] = img[a, j][use]
        np.savez(OUT / f'pics_{name}_{m}_{j}.npz', images=x, other=use); print(m, j, 'generated share', round(float(use.mean()), 3), 'cut', round(float(np.quantile(mx, share)), 4), 'ink', (x / 255.).mean().round(3))
