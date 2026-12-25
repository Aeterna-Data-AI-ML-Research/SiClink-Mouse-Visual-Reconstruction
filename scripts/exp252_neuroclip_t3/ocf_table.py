"""EXP252: exact [prediction, truth] OCF table for all 2748 training glyphs on the Apple GPU.

The official GPU scorer needs float64, which MPS lacks. Its source is loaded unmodified and the float64 sums are
switched to float32 in memory. This table only guides output choice; every reported score uses the official CPU scorer.
  python ocf_table.py check          compare with officially scored pairs
  python ocf_table.py build          resumable
"""
import sys, time, types
from functools import lru_cache
import numpy as np, torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d
from nc import REPO, OUT, N, pictures
sys.path.insert(0, str(REPO / 'sources/participant_package_en'))
src = (REPO / 'sources/participant_package_en/src/ocf/ocf_cuda.py').read_text()
assert src.count('torch.float64') == 5, src.count('torch.float64')
gpu = types.ModuleType('ocf_mps')
exec(compile(src.replace('torch.float64', 'torch.float32'), 'ocf_mps', 'exec'), gpu.__dict__)
def direct_fields(image, sigma, orders):
    """Same zero-padded truncated kernels as the official code, as separable convolutions instead of FFTs."""
    lead = image.shape[:-2]; x = image.reshape(-1, 1, *image.shape[-2:]); r = int(4 * sigma + .5); out = []
    for dy, dx in orders:
        ky, kx = (kernel(sigma, o) for o in (dy, dx))
        y = F.conv2d(F.conv2d(x, ky[None, None, :, None], padding=(r, 0)), kx[None, None, None], padding=(0, r))
        out.append(y.reshape(*lead, *image.shape[-2:]))
    return out

@lru_cache(maxsize=None)
def kernel(sigma, order):
    r = int(4 * sigma + .5); e = np.zeros(2 * r + 1, 'f4'); e[r] = 1
    return torch.as_tensor(gaussian_filter1d(e, sigma, order=order, mode='constant')[::-1].copy(), device='mps')

if '--fft' not in sys.argv:
    gpu.gaussian_fields = direct_fields
pix = (pictures()[0] >= 128).astype('f4')

def score(i, j, bs=256):
    return np.concatenate([gpu.score_batch(pix[i[a:a+bs]], pix[j[a:a+bs]], 'mps') for a in range(0, len(i), bs)])

def known():
    with np.load(REPO.parent / 'Untitled/runs/exp241_245/exact.npz') as z:
        return z['i'], z['j'], z['v']

if __name__ == '__main__':
    if sys.argv[1] == 'check':
        i, j, v = known(); k = np.flatnonzero(i != j)
        k = np.random.default_rng(0).choice(k, 4096, replace=False)
        score(i[k[:256]], j[k[:256]])
        for bs in (128, 512):
            t = time.time(); s = score(i[k], j[k], bs); dt = time.time() - t; e = abs(s - v[k])
            print(f'bs {bs}: {len(k)/dt:.0f} pairs/s, full table {N*N/len(k)*dt/3600:.1f} h | err mean {e.mean():.5f} p99 {np.quantile(e,.99):.4f} max {e.max():.3f} frac>.1 {(e>.1).mean():.4f} corr {np.corrcoef(s,v[k])[0,1]:.6f}', flush=True)
    if sys.argv[1] == 'build':
        # Rows are predictions, most useful first (order.npy if present); starts from the officially scored pairs.
        p = OUT / 'ocf_partial.npy'
        if not p.exists():
            T = np.full((N, N), np.nan, 'f4'); i, j, v = known(); T[i, j] = v; np.fill_diagonal(T, 100); np.save(p, T)
        T = np.load(p, mmap_mode='r+'); order = np.load(OUT / 'order.npy') if (OUT / 'order.npy').exists() else np.arange(N)
        assert sorted(order) == list(range(N)); limit = float(sys.argv[2]) * 3600 if len(sys.argv) > 2 else 1e9; t0 = time.time(); n = 0
        for c, i in enumerate(order):
            j = np.flatnonzero(np.isnan(T[i]))
            if len(j):
                T[i, j] = score(np.full(len(j), i), j, 128); T.flush(); n += len(j)
            if len(j) and c % 25 == 0:
                print(f'row {c}/{N} {n/(time.time()-t0):.0f} pairs/s {(time.time()-t0)/60:.0f} min', flush=True)
            if time.time() - t0 > limit: break
        print('missing pairs', int(np.isnan(T).sum()), flush=True)
        if not np.isnan(T).any(): np.save(OUT / 'ocf_exact.npy', np.asarray(T))
