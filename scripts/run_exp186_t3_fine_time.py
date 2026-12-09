"""EXP186: Task-3 finer-time-bin Gaussian log-likelihood term fused into the shipped exp70 posterior.

New evidence: per-query diagonal-Gaussian log-likelihood of 10 x 20 ms windows
(bins 3-23 of the 10 ms raster, sqrt(c + 3/8)) against same-session templates
from the 3 training repeats, KRR-smoothed over glyph image features with the
exp66/exp69 recipe (template = .5 * signed_templates(mean) + .5 * mean). The
shipped features use 4 coarse windows (3-7, 7-11, 11-16, 16-23).

Noise variance per feature: pooled within-repeat variance, shrunk 30% to its
median. Query drift: query is re-centred on the training mean (all glyphs present
in every block, also on the Task3 test).

Fusion/protocol: scripts/t3_term_fusion.py (alpha grid on fold 0, fold 1 read once).
Usage: python -m scripts.run_exp186_t3_fine_time
"""
import numpy as np
import torch

from scripts.exp32_gaussian import signed_templates
from scripts.exp70_union_reranker import RUNS
from scripts.t3_term_fusion import main, train_blocks

OUT = RUNS / 'exp186_t3_fine_time'
WINDOWS = [(3 + 2 * i, 5 + 2 * i) for i in range(10)]


def fine(raw):
    c = np.stack([raw[..., a:b].sum(-1) for a, b in WINDOWS], axis=-1)
    return np.sqrt(c + .375).reshape(*raw.shape[:-2], -1).astype(np.float64)


def gauss_ll(q, tmpl, var):
    w = tmpl / var
    return q @ w.T - .5 * (tmpl * w).sum(1)[None]


def term_fn(ctx, mouse):
    train, queries = train_blocks(ctx, mouse)
    terms = []
    for x, qraw in zip(train, queries):
        F = fine(x)                                   # (n, 3, U*10)
        mu = F.mean(1)
        tmpl = .5 * signed_templates(mu, ctx['kernel'])[0] + .5 * mu
        var = ((F - mu[:, None]) ** 2).sum((0, 1)) / (F.shape[0] * (F.shape[1] - 1))
        var = .7 * var + .3 * np.median(var) + 1e-3
        q = fine(qraw)
        q = q - q.mean(0) + mu.mean(0)
        terms.append(gauss_ll(q, tmpl, var).astype(np.float32))
    return terms


if __name__ == '__main__':
    torch.set_num_threads(4)
    main('e186', OUT, term_fn)
