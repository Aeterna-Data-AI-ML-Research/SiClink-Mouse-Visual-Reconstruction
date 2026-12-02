"""Shared pairwise likelihood-ratio scorer over unit×window features."""
from __future__ import annotations

import numpy as np


WINDOWS = ((3, 7), (7, 11), (11, 16), (16, 23))


def unit_window_features(raw: np.ndarray) -> np.ndarray:
    """raw (..., U, T) → (..., U*W) sqrt counts in fixed windows."""
    parts = [raw[..., a:b].sum(-1) for a, b in WINDOWS]
    counts = np.stack(parts, axis=-1)
    return np.sqrt(counts + 0.375).reshape(*raw.shape[:-2], -1).astype(np.float32)


def fit_pairwise_weights(templates: np.ndarray, hard_pairs: np.ndarray, seed: int = 83) -> np.ndarray:
    """templates (G,D); hard_pairs (N,2) glyph indices. Returns nonneg dim weights (D,)."""
    rng = np.random.default_rng(seed)
    D = templates.shape[1]
    # Accumulate |Δμ| weighted by whether a query halfway prefers the true member — use template self as proxy
    acc = np.zeros(D, np.float64)
    for a, b in hard_pairs:
        delta = templates[a] - templates[b]
        acc += np.abs(delta)
    w = acc / (acc.sum() + 1e-8)
    # mild smoothing
    w = 0.85 * w + 0.15 / D
    return w.astype(np.float32)


def mine_hard_pairs(templates: np.ndarray, K: int = 5, seed: int = 83, n_pairs: int = 4000) -> np.ndarray:
    rng = np.random.default_rng(seed)
    G = len(templates)
    tn = templates / (np.linalg.norm(templates, axis=1, keepdims=True) + 1e-7)
    sim = tn @ tn.T
    np.fill_diagonal(sim, -np.inf)
    pairs = []
    for i in rng.choice(G, size=min(G, n_pairs // K), replace=False):
        nbrs = np.argpartition(sim[i], -K)[-K:]
        for j in nbrs:
            pairs.append((i, int(j)))
    return np.asarray(pairs, dtype=np.int64)


def pairwise_llr(query_feat: np.ndarray, mu_a: np.ndarray, mu_b: np.ndarray, weights: np.ndarray) -> float:
    """Positive → prefer a over b. query_feat/mu: (D,)."""
    mid = 0.5 * (mu_a + mu_b)
    direction = mu_a - mu_b
    return float(np.dot(weights * direction, query_feat - mid))


def resolve_shortlist(
    query_feats_repeats: np.ndarray,
    templates: np.ndarray,
    shortlist: np.ndarray,
    weights: np.ndarray,
    base_logits: np.ndarray,
    w_lr: float,
    mode: str = "pairwise_lr",
) -> np.ndarray:
    """Blend LR evidence into base logits on shortlist only.

    query_feats_repeats: (R, D) or (D,) for count-pooled
    shortlist: (K,) candidate indices into gallery
    base_logits: (G,)
    """
    out = base_logits.astype(np.float64).copy()
    if w_lr == 0.0 or len(shortlist) < 2:
        return out
    K = len(shortlist)
    if mode == "count_pooled":
        q = query_feats_repeats.mean(0) if query_feats_repeats.ndim == 2 else query_feats_repeats
        reps = [q]
    else:
        reps = list(query_feats_repeats) if query_feats_repeats.ndim == 2 else [query_feats_repeats]

    w_use = weights
    if mode == "shuffled_neuron":
        rng = np.random.default_rng(abs(hash(tuple(shortlist.tolist()))) % (2**31))
        w_use = rng.permutation(weights)

    evidence = np.zeros(K, np.float64)
    for q in reps:
        for i in range(K):
            for j in range(i + 1, K):
                a, b = int(shortlist[i]), int(shortlist[j])
                llr = pairwise_llr(q, templates[a], templates[b], w_use)
                evidence[i] += llr
                evidence[j] -= llr
    # normalize evidence and add to shortlist logits
    evidence = evidence - evidence.mean()
    scale = np.std(base_logits[shortlist]) + 1e-6
    out[shortlist] = out[shortlist] + w_lr * scale * evidence / (np.std(evidence) + 1e-6)
    return out
