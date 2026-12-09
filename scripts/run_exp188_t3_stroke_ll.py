"""EXP188: Task-3 oriented-stroke component likelihood term fused into the shipped exp70 posterior.

Components: oriented-stroke energy maps of each glyph (binary 64x64 ink, Gaussian
blur sigma 1, |derivative-of-Gaussian| along 0/45/90/135 deg, pooled to 8x8 ->
256 features) + 8x8 ink density (64) = 320 component features, standardised.
(scripts/exp32_radicals.RadicalAtlas was the alternative; the stroke maps were chosen
because they are defined for every glyph without a radical lexicon.)

Per mouse x session: ridge regression of each feature of the same-session
training template (shipped 4-window sqrt features, repeats 1-3 mean) on the
component features; lambda by efficient LOO (RidgeCV over glyphs, training
repeats only). Term: diagonal-Gaussian log-likelihood of the held-out query
under the component-predicted rates, variance = mean squared single-trial
residual around the prediction (noise + model error).

Fusion/protocol: scripts/t3_term_fusion.py. Usage: python -m scripts.run_exp188_t3_stroke_ll
"""
import numpy as np
import torch
from scipy import ndimage
from sklearn.linear_model import RidgeCV

from scripts.exp66_visual_retrieval import neural_features
from scripts.exp70_union_reranker import RUNS
from scripts.t3_term_fusion import main, train_blocks

OUT = RUNS / 'exp188_t3_stroke_ll'
_comp = {}


def components(pix):
    img = (pix >= 128).astype(np.float64)
    out = []
    for im in img:
        b = ndimage.gaussian_filter(im, 1.0)
        gy, gx = ndimage.sobel(b, 0), ndimage.sobel(b, 1)
        maps = [np.abs(np.cos(t) * gx + np.sin(t) * gy) for t in np.deg2rad([0, 45, 90, 135])]
        maps.append(im)
        out.append(np.concatenate([m.reshape(8, 8, 8, 8).mean((1, 3)).ravel() for m in maps]))
    C = np.array(out)
    return (C - C.mean(0)) / np.maximum(C.std(0), 1e-6)


def term_fn(ctx, mouse):
    if ctx['f'] not in _comp:
        _comp.clear()
        _comp[ctx['f']] = components(ctx['pix'][ctx['ids']])
    C = _comp[ctx['f']]
    train, queries = train_blocks(ctx, mouse)
    terms = []
    for x, qraw in zip(train, queries):
        F = neural_features(x).astype(np.float64)                 # (n,3,D)
        mu = F.mean(1)
        rr = RidgeCV(alphas=np.logspace(0, 4, 9)).fit(C, mu)
        pred = rr.predict(C)
        var = ((F - pred[:, None]) ** 2).mean((0, 1))
        var = .8 * var + .2 * np.median(var) + 1e-3
        q = neural_features(qraw[:, None])[:, 0].astype(np.float64)
        q = q - q.mean(0) + mu.mean(0)
        w = pred / var
        terms.append((q @ w.T - .5 * (pred * w).sum(1)[None]).astype(np.float32))
        print(f'  {mouse}: ridge alpha {rr.alpha_:g} train R2 {rr.score(C, mu):.3f}', flush=True)
    return terms


if __name__ == '__main__':
    torch.set_num_threads(4)
    main('e188', OUT, term_fn)
