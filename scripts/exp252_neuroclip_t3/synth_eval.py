"""EXP252: full OCF of generated images against the best glyph choice on held-out trials, plus a gate between them.

The gate picks per trial between glyph and generated image from posterior confidence. Its threshold is fit on the other sessions.
  python synth_eval.py POSTNAME ACTIONS.npz VARIANT [--sd 0] [--official]
"""
import sys, numpy as np
from nc import OUT, N, REPO
from ocf_table import pix, known, gpu
from synth import posts, M
name, act, var = sys.argv[1:4]; sd = sys.argv[sys.argv.index('--sd') + 1] if '--sd' in sys.argv else '0'
img = np.load(OUT / f'synth_{name}_sd{sd}.npz')['images']; z = np.load(OUT / act); A = np.concatenate([z[f'all_{m}_{j}_{var}'] for m in M for j in range(4)]).astype(int); T = np.tile(np.arange(N), 8)
def sc(a, b): return np.concatenate([gpu.score_batch(a[i:i+128], b[i:i+128], 'mps') for i in range(0, len(a), 128)])
def rows(f, x):
    return sc(x, pix[T]) if '--official' not in sys.argv else official(x)
def official(x):
    import multiprocessing as mp
    from score_actions import cpu_images
    with mp.get_context('spawn').Pool(4) as p: return np.concatenate(p.map(cpu_images, [(x[i:i+48], pix[T[i:i+48]]) for i in range(0, len(x), 48)], chunksize=1))
tag = '_official' if '--official' in sys.argv else ''; f = OUT / f'synth_{name}_sd{sd}_scores{tag}.npz'
if f.exists() and np.load(f)['a'].shape == A.shape and (np.load(f)['a'] == A).all(): q = np.load(f); g, s = q['g'], q['s']
else:
    s = rows('s', img.astype('f4') / 255); K = np.full((N, N), np.nan, 'f4'); i, j, v = known(); K[i, j] = v; np.fill_diagonal(K, 100); g = K[A, T]; k = np.isnan(g); g[k] = sc(pix[A[k]], pix[T[k]]); np.savez(f, g=g, s=s, a=A)
P = posts(name); mx = P.max(1).astype('f4'); b = np.arange(len(A)) // N; mouse = b // 4
cuts = np.r_[0, np.quantile(mx, np.linspace(.05, 1, 39)), 2]; use = np.zeros(len(A), bool); th = []
for k in range(8):
    o = (mouse == k // 4) & (b != k); gain = [np.where(mx[o] < c, s[o], g[o]).mean() for c in cuts]; c = cuts[int(np.argmax(gain))]; th.append(round(float(c), 4)); use[b == k] = mx[b == k] < c
def rep(x, label):
    d = (x - g).reshape(8, N).mean(0); r = np.random.default_rng(0).integers(0, N, (2000, N)); t = d[r].mean(1)
    print(f'{label:24s} OCF {x.mean():.3f} mice {[round(float(x[mouse == m].mean()), 3) for m in (0, 1)]} vs glyph {d.mean():+.3f} (95% {np.quantile(t, .025):+.3f} to {np.quantile(t, .975):+.3f})', flush=True)
rep(g, 'best glyph'); rep(s, 'generated image'); rep(np.where(use, s, g), f'gated ({use.mean():.0%} generated)'); rep(np.maximum(s, g), 'oracle of the two'); print('thresholds', th)
for lo, hi in ((0, .01), (.01, .02), (.02, .05), (.05, .1), (.1, .3), (.3, 1.1)):
    k = (mx >= lo) & (mx < hi); print(f'  max posterior {lo}-{hi}: {k.mean():.1%} of trials, glyph {g[k].mean():.2f}, generated {s[k].mean():.2f}')
