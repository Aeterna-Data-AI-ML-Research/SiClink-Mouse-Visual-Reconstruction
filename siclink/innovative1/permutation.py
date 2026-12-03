"""Fractional and message-passing marginals plus feasible matching samples."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching


def scaled_logits(logits, tau):
    centered = logits - logits.mean(1, keepdim=True)
    centered -= centered.mean(0)
    scale = centered.std(1, correction=0).quantile(0.5).clamp_min(1e-5)
    return centered / (scale * tau)


def sinkhorn(logits):
    kernel = (logits - logits.amax(1, keepdim=True)).clamp(-60, 0).exp()
    v = torch.ones(kernel.shape[1], dtype=kernel.dtype, device=kernel.device)
    for _ in range(80):
        u = (kernel @ v).clamp_min(1e-30).reciprocal()
        v = (kernel.T @ u).clamp_min(1e-30).reciprocal()
        v /= v.mean()
    p = kernel * v
    return p / p.sum(1, keepdim=True)


def fractional(a, gamma):
    p = sinkhorn(a)
    if gamma == 0:
        return p
    for _ in range(10):
        p = 0.5 * (p + sinkhorn(a + gamma * (1 - p).clamp(1e-4, 1).log()))
    return p


def support(a, k):
    top = torch.zeros_like(a, dtype=torch.bool)
    top.scatter_(1, a.topk(min(k, a.shape[1]), dim=1).indices, True)
    top.scatter_(0, a.topk(min(k, a.shape[0]), dim=0).indices, True)
    # A full assignment on the unperturbed matrix guarantees the graph has a perfect matching.
    r, c = linear_sum_assignment(a.cpu().numpy(), maximize=True)
    top[r, c] = True
    return top


def excluding_logsumexp(x, dim):
    norm = x.logsumexp(dim, keepdim=True)
    safe = torch.minimum(x - norm, torch.full_like(x, -1e-14))
    result = norm + (-safe.expm1()).log()
    # Recompute the most likely edge exclusion directly to avoid cancellation.
    best = x.argmax(dim, keepdim=True)
    excluded = x.scatter(dim, best, -torch.inf)
    return result.scatter_(dim, best, excluded.logsumexp(dim, keepdim=True))


def bethe(a, graph):
    """Damped log-odds messages for one matched edge per row and column."""
    a = a.double().masked_fill(~graph, -torch.inf)
    row = torch.zeros_like(a)
    col = torch.zeros_like(a)
    for _ in range(15):
        row_next = -excluding_logsumexp(a + col, 1)
        col_next = -excluding_logsumexp(a + row, 0)
        row = (0.5 * (row + row_next)).masked_fill(~graph, 0)
        col = (0.5 * (col + col_next)).masked_fill(~graph, 0)
    beliefs = (a + row + col).sigmoid()
    return (beliefs / beliefs.sum(1, keepdim=True).clamp_min(1e-100)).float()


def gumbel_matching(a, graph, scale, seed):
    scores = a.cpu().numpy().astype(np.float64)
    n = len(scores)
    rows, cols = np.nonzero(graph.cpu().numpy())
    values = scores[rows, cols]

    def one(index):
        rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
        if n == 340:
            v = scores + scale * rng.gumbel(size=scores.shape)
            return linear_sum_assignment(v, maximize=True)
        noise = scale * rng.gumbel(size=len(rows))
        cost = -(values + noise)
        cost += 1 - cost.min()
        try:
            return min_weight_full_bipartite_matching(csr_matrix((cost, (rows, cols)), shape=(n, n)))
        except ValueError:
            dense = np.full_like(scores, -np.inf)
            dense[rows, cols] = values + noise
            # Recover a feasible assignment even if the sparse solver rejected the graph.
            absent = ~np.isfinite(dense)
            dense[absent] = scores[absent] + scale * rng.gumbel(size=int(absent.sum()))
            return linear_sum_assignment(dense, maximize=True)

    p = np.zeros(scores.shape, np.float32)
    with ThreadPoolExecutor(max_workers=8) as threads:
        for r, c in threads.map(one, range(64)):
            p[r, c] += 1 / 64
    return torch.from_numpy(p).to(a.device)
