"""EXP187: Task-3 shared cross-mouse latent term fused into the shipped exp70 posterior.

Both mice saw the same training glyphs. Fit a regularised CCA between the two
mice's per-glyph mean responses (shipped 4-window sqrt features, per-session
z-scored as in exp69 `episodes`, averaged over 3 sessions x training repeats 1-3),
using the n=2408 fold-seen glyphs (training repeats only; held-out repeat 4 never
enters). Each mouse is PCA-whitened to K_PCA dims (ridge .1 on eigenvalues), the
cross-covariance SVD gives K_LAT canonical directions, latent dims are weighted
by their canonical correlation.

Term for a query of mouse A in session s: cosine in the latent between the query
and template_k = normalize(.5 * normalize(A's same-session template_k)
+ .5 * normalize(B's 3-session template_k)), i.e. templates from both mice's
training repeats (18 trials per glyph instead of 3).

Fusion/protocol: scripts/t3_term_fusion.py. Usage: python -m scripts.run_exp187_t3_cross_mouse
"""
import numpy as np
import torch

from scripts.exp66_visual_retrieval import neural_features
from scripts.exp70_union_reranker import RUNS
from scripts.t3_term_fusion import main, train_blocks

OUT = RUNS / 'exp187_t3_cross_mouse'
K_PCA, K_LAT = 160, 64
_cache = {}


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def session_feats(ctx, mouse):
    """Per session: z-scored training templates (n,D) and z-scored queries (n,D)."""
    key = (ctx['f'], mouse)
    if key not in _cache:
        train, queries = train_blocks(ctx, mouse)
        tm, qs = [], []
        for x, q in zip(train, queries):
            z = neural_features(x).astype(np.float64)              # (n,3,D)
            m, s = z.mean((0, 1)), np.maximum(z.std((0, 1)), .12)
            tm.append((z.mean(1) - m) / s)
            zq = neural_features(q[:, None])[:, 0].astype(np.float64)
            qs.append((zq - m) / s)
        _cache.clear()
        _cache[key] = (tm, qs)
    return _cache[key]


def whitener(X, k):
    Xc = X - X.mean(0)
    u, sv, vt = np.linalg.svd(Xc, full_matrices=False)
    ev = sv[:k] ** 2 / len(X)
    return X.mean(0), vt[:k].T / np.sqrt(ev + .1 * ev.mean())


def cca(XA, XB):
    ma, Wa = whitener(XA, K_PCA)
    mb, Wb = whitener(XB, K_PCA)
    A, B = (XA - ma) @ Wa, (XB - mb) @ Wb
    u, rho, vt = np.linalg.svd(A.T @ B / len(A))
    PA, PB = Wa @ u[:, :K_LAT], Wb @ vt[:K_LAT].T
    w = rho[:K_LAT]
    return (ma, PA * w), (mb, PB * w), rho[:K_LAT]


def term_fn(ctx, mouse):
    other = 'mice2' if mouse == 'mice1' else 'mice1'
    tB, _ = session_feats(ctx, other)
    tB = [t.copy() for t in tB]
    tA, qA = session_feats(ctx, mouse)
    XA, XB = np.mean(tA, 0), np.mean(tB, 0)
    (ma, PA), (mb, PB), rho = cca(XA, XB)
    print(f'  {mouse}: canonical corr top5 {np.round(rho[:5], 3).tolist()} mean{K_LAT} {rho.mean():.3f}',
          flush=True)
    LB = unit((XB - mb) @ PB)
    terms = []
    for t, q in zip(tA, qA):
        LA = unit((t - ma) @ PA)
        tmpl = unit(.5 * LA + .5 * LB)
        terms.append((unit((q - ma) @ PA) @ tmpl.T).astype(np.float32))
    return terms


if __name__ == '__main__':
    torch.set_num_threads(4)
    main('e187', OUT, term_fn)
