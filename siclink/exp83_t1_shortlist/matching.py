"""High-precision posterior-space cross-session matching."""
from __future__ import annotations

import numpy as np


def mutual_best_links(posteriors: list[np.ndarray], p_min: float = 0.0) -> list[tuple[int, int, int, int, float]]:
    """posteriors: list of (N, G) session posteriors (same glyph bank).

    Returns links (s1, i1, s2, i2, confidence) that are mutual nearest in cosine of posterior rows.
    """
    S = len(posteriors)
    # L2-normalize rows
    norms = []
    for p in posteriors:
        n = p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-8)
        norms.append(n)
    links = []
    for s1 in range(S):
        for s2 in range(s1 + 1, S):
            sim = norms[s1] @ norms[s2].T  # (N,N)
            best12 = sim.argmax(1)
            best21 = sim.argmax(0)
            for i in range(len(sim)):
                j = int(best12[i])
                if int(best21[j]) != i:
                    continue
                conf = float(sim[i, j])
                if conf < p_min:
                    continue
                links.append((s1, i, s2, j, conf))
    return links


def pool_logits_with_links(
    logits: list[np.ndarray],
    links: list[tuple[int, int, int, int, float]],
    strength: float = 1.0,
) -> list[np.ndarray]:
    """Average z-row logits across mutual links; leave unlinked rows unchanged."""
    out = [l.astype(np.float64).copy() for l in logits]
    counts = [np.ones(len(l), np.float64) for l in logits]

    def zrow(x):
        return (x - x.mean()) / (x.std() + 1e-6)

    for s1, i1, s2, i2, conf in links:
        z1, z2 = zrow(logits[s1][i1]), zrow(logits[s2][i2])
        out[s1][i1] += strength * conf * z2
        out[s2][i2] += strength * conf * z1
        counts[s1][i1] += strength * conf
        counts[s2][i2] += strength * conf
    for s in range(len(out)):
        out[s] = out[s] / counts[s][:, None]
    return out


def shuffled_links(links: list[tuple[int, int, int, int, float]], n_rows: int, seed: int = 83):
    rng = np.random.default_rng(seed)
    out = []
    for s1, i1, s2, i2, conf in links:
        out.append((s1, int(rng.integers(n_rows)), s2, int(rng.integers(n_rows)), conf))
    return out


def link_precision(links, truth_rows: list[np.ndarray]) -> float:
    """truth_rows[s][i] = true local glyph index for session s row i."""
    if not links:
        return float("nan")
    ok = 0
    for s1, i1, s2, i2, _ in links:
        if truth_rows[s1][i1] == truth_rows[s2][i2]:
            ok += 1
    return ok / len(links)
