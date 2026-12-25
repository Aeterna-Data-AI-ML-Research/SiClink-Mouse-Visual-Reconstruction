"""EXP252: untouched official CPU scorer on a random subset of held-out generated images, next to the GPU scores of the same images."""
import sys, multiprocessing as mp
import numpy as np
from nc import OUT, N
from ocf_table import pix
from score_actions import cpu_images
if __name__ == '__main__':
    name, sd, n = sys.argv[1], sys.argv[2], int(sys.argv[3]); x = np.load(OUT / f'synth_{name}_sd{sd}.npz')['images']; q = np.load(OUT / f'synth_{name}_sd{sd}_scores.npz'); r = np.sort(np.random.default_rng(11).permutation(len(x))[:n])
    with mp.get_context('spawn').Pool(4) as p: c = np.concatenate(p.map(cpu_images, [(x[k].astype('f4') / 255, pix[k % N]) for k in np.array_split(r, n // 16)], chunksize=1))
    g, s = q['g'][r], q['s'][r]; d = c - g; print(n, 'trials: official', c.mean().round(3), 'GPU', s.mean().round(3), 'max difference', np.abs(c - s).max().round(5), '| best glyph', g.mean().round(3), 'gain', d.mean().round(3), 'z', (d.mean() / d.std() * n**.5).round(1), '| both mice', [round(float(c[(r // N) // 4 == m].mean()), 2) for m in (0, 1)])
