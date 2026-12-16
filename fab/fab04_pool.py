"""FAB-04: soft cross-session pooling of Task 1 posteriors through label-free neural links.

For a query q of session s and a candidate c,

    log P(c | q, other sessions) = log P_s[q, c] + lam * sum_t log( sum_q' W_st[q, q'] * P_t[q', c] )

`P_s` is the session's own doubly normalised posterior, `W_st[q, q']` the probability that query
q' of session t shows the same glyph as q, taken from neural similarity only. The result is made
doubly stochastic again. No hard chain is ever committed, so a wrong link costs little.
"""
from __future__ import annotations

import numpy as np

import fab.cleanroom  # noqa: F401


def unit(f):
    f = f - f.mean(1, keepdims=True)
    return f / np.linalg.norm(f, axis=1, keepdims=True)


def similarity(z):
    """Pairwise similarity of the sessions' query means. `z`: (S, Q, trials, D) z-scored trials.
    Features are weighted by the share of their variance across queries that is not trial noise."""
    S, Q, n, D = z.shape
    x = z.mean(2)
    x = x - x.mean(1, keepdims=True)
    noise = ((z - z.mean(2, keepdims=True)) ** 2).mean((1, 2)) / (n - 1)
    share = np.clip(x.var(1) - noise, 0, None) / np.maximum(x.var(1), 1e-12)        # a silent feature carries no weight
    out = [[None] * S for _ in range(S)]
    for s in range(S):
        for t in range(S):
            if s != t:
                w = np.sqrt(share[s] * share[t])
                out[s][t] = unit(x[s] * w) @ unit(x[t] * w).T
    return out


def balance(logp, iters=200):
    """Rows and columns of exp(logp) scaled to sum to one (rows exactly)."""
    k = np.exp(np.clip(logp - logp.max(1, keepdims=True), -60, 0))
    v = np.ones(k.shape[1])
    for _ in range(iters):
        u = 1.0 / np.maximum(k @ v, 1e-30)
        v = 1.0 / np.maximum(k.T @ u, 1e-30)
        v /= v.mean()
    p = k * v
    return p / p.sum(1, keepdims=True)


def soft_links(sim, accuracy):
    """Doubly stochastic link probabilities whose mean row maximum equals `accuracy`
    (the stated share of correct one-to-one links), found by bisection on the temperature."""
    x = sim - sim.mean(1, keepdims=True)
    x = x / x.std(1, keepdims=True)
    lo, hi = 0.01, 5.0
    for _ in range(30):
        mid = np.sqrt(lo * hi)
        conf = balance(x / mid).max(1).mean()
        lo, hi = (lo, mid) if conf < accuracy else (mid, hi)
    return balance(x / np.sqrt(lo * hi))


def pool(posteriors, sim, accuracy, rounds=2, lam=1.0, confidence=1.0, eps=1e-6):
    """Posteriors of each session after `rounds` of messages from the other sessions.
    `confidence` scales the stated link accuracy before the links are calibrated."""
    S = len(posteriors)
    W = [[None if s == t else soft_links(sim[s][t], accuracy * confidence) for t in range(S)] for s in range(S)]
    cur = posteriors
    for _ in range(rounds):
        nxt = []
        for s in range(S):
            lp = np.log(posteriors[s] + eps)
            for t in range(S):
                if t != s:
                    lp = lp + lam * np.log(W[s][t] @ cur[t] + eps)
            nxt.append(balance(lp))
        cur = nxt
    return cur
