"""EXP252: Apple-GPU scorer against the official CPU scorer on generated gray images (earlier checks used glyph pairs only)."""
import sys, multiprocessing as mp
import numpy as np
from nc import OUT, N
from ocf_table import pix, gpu
from score_actions import cpu_images
if __name__ == '__main__':
    x = np.load(OUT / f'{sys.argv[1]}.npz')['images']; r = np.random.default_rng(3).permutation(len(x))[:int(sys.argv[2])]; q, t = x[r].astype('f4') / 255, pix[r % N]
    g = np.concatenate([gpu.score_batch(q[i:i+64], t[i:i+64], 'mps') for i in range(0, len(r), 64)])
    with mp.get_context('spawn').Pool(4) as p: c = np.concatenate(p.map(cpu_images, [(q[i:i+16], t[i:i+16]) for i in range(0, len(r), 16)], chunksize=1))
    e = np.abs(g - c); print(len(r), 'images: GPU mean', g.mean().round(4), 'official mean', c.mean().round(4), '| abs error mean', e.mean().round(5), 'max', e.max().round(4))
