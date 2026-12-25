"""One-minute look: full OCF of generated images against the best glyph on a fixed random subset of 400 glyphs (3,200 held-out trials)."""
import sys, numpy as np
from nc import OUT, N
from ocf_table import pix, gpu, known
from synth import M, posts
name, act, var = sys.argv[1:4]; sd = sys.argv[4] if len(sys.argv) > 4 else '0'
sub = np.sort(np.random.default_rng(5).permutation(N)[:400]); r = (np.arange(8)[:, None] * N + sub).ravel(); T = np.tile(sub, 8); z = np.load(OUT / act); A = np.concatenate([z[f'all_{m}_{j}_{var}'] for m in M for j in range(4)]).astype(int)[r]
img = np.load(OUT / f'synth_{name}_sd{sd}.npz')['images'][r]; sc = lambda a, b: np.concatenate([gpu.score_batch(a[i:i+128], b[i:i+128], 'mps') for i in range(0, len(a), 128)])
K = np.full((N, N), np.nan, 'f4'); i, j, v = known(); K[i, j] = v; np.fill_diagonal(K, 100); g = K[A, T]; k = np.isnan(g); g[k] = sc(pix[A[k]], pix[T[k]]); s = sc(img.astype('f4') / 255, pix[T]); mx = posts(name)[r].max(1).astype('f4')
d = (s - g).reshape(8, -1).mean(0); print('glyph', g.mean().round(3), 'generated', s.mean().round(3), 'diff', d.mean().round(3), 'se', (d.std() / 20).round(3), '| by mouse', [(g[a:a+1600].mean().round(2), s[a:a+1600].mean().round(2)) for a in (0, 1600)])
for lo, hi in ((0, .01), (.01, .02), (.02, .05), (.05, .1), (.1, .3), (.3, 1.1)):
    k = (mx >= lo) & (mx < hi); print(f'  max posterior {lo}-{hi}: {k.mean():.1%}, glyph {g[k].mean():.2f}, generated {s[k].mean():.2f}')
