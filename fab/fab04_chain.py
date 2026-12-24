"""FAB-04: label-free cross-session chains for Task 1.

Public Task 1 shows the same 340 glyphs in each of a mouse's four sessions, 20 trials each, in an
unknown order. A decoder that scores each session alone cannot add the four sessions up. Here the
queries of different sessions are linked directly in neural space (no candidate glyphs involved),
and the linked rows of decoder evidence are pooled.

Linking score: a two-covariance Gaussian model per pair of sessions. The signal cross-covariance
between sessions is estimated from the training glyphs (their trial noise is independent across
sessions), the total covariance of a query mean from signal plus noise / trials. The score is the
log-likelihood ratio "same glyph" vs "different glyphs" in the leading canonical directions.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

import fab.cleanroom  # noqa: F401


def hungarian(x):
    return linear_sum_assignment(x, maximize=True)[1]


def rowz(x):
    return (x - x.mean(-1, keepdims=True)) / x.std(-1, keepdims=True)


def _inv_sqrt(c, ridge):
    w, v = np.linalg.eigh(c + ridge * np.eye(len(c)) * np.trace(c) / len(c))
    return (v / np.sqrt(w)) @ v.T


class Linker:
    """Pairwise same-glyph log-likelihood ratios between sessions of one mouse."""

    def __init__(self, train, n_trials, k=40, ridge=0.1, seed=0):
        """`train`: (S, glyphs, repeats, D) z-scored training trials; `n_trials`: trials behind a query mean."""
        S, n, r, D = train.shape
        self.S, self.k = S, k
        mean = train.mean(2)
        self.center = mean.mean(1)                                          # (S, D)
        x = mean - self.center[:, None]
        resid = (train - mean[:, :, None]).reshape(S, -1, D)
        noise = np.einsum("snd,sne->sde", resid, resid) / (n * (r - 1))     # single-trial noise covariance
        signal = np.einsum("snd,sne->sde", x, x) / n - noise / r
        self.white = [_inv_sqrt(signal[s] + noise[s] / n_trials, ridge) for s in range(S)]
        half = np.random.default_rng(seed).permutation(n)
        folds = (half[: n // 2], half[n // 2:])
        self.pairs = {}
        for s in range(S):
            for t in range(S):
                if s == t:
                    continue
                views = []
                for a, b in (folds, folds[::-1]):                           # directions on one half, correlations on the other
                    ka = self.white[s] @ (x[s, a].T @ x[t, a] / len(a)) @ self.white[t]
                    kb = self.white[s] @ (x[s, b].T @ x[t, b] / len(b)) @ self.white[t]
                    u, _, vt = np.linalg.svd(ka)
                    u, v = u[:, :k], vt[:k].T
                    rho = np.clip(np.einsum("dk,de,ek->k", u, kb, v), 0.0, 0.95)
                    views.append((self.white[s] @ u, self.white[t] @ v, rho))
                self.pairs[s, t] = views

    def llr(self, xs, xt, s, t):
        """(len(xs), len(xt)) log-likelihood ratio that a query mean of session s and one of session t show the same glyph."""
        xs, xt = xs - xs.mean(0), xt - xt.mean(0)                           # remove the session's own offset on the queries
        out = 0.0
        for ps, pt, rho in self.pairs[s, t]:
            a, b = xs @ ps, xt @ pt
            g = rho ** 2 / (2 * (1 - rho ** 2))
            out = out + (a * (rho / (1 - rho ** 2))) @ b.T - (a ** 2 @ g)[:, None] - (b ** 2 @ g)[None] - 0.5 * np.log(1 - rho ** 2).sum()
        return out / len(self.pairs[s, t])


def chains(link, logp=None, weight=1.0, sweeps=12):
    """Link the queries of S sessions into one-per-session chains.

    `link[s][t]` is the (Q, Q) same-glyph score between sessions s and t. `logp[s]` (Q, C), when given,
    is each session's calibrated log-posterior over candidates; a chain then also has to agree on a
    candidate. Coordinate ascent: one session at a time is re-matched (Hungarian) to the chains formed
    by the other sessions. Returns `member` (S, Q): the query of each session in every chain."""
    S, Q = len(link), link[0][1].shape[0]
    member = [np.arange(Q)]
    for s in range(1, S):                                                    # initialise by matching each session to session 0
        score = link[s][0]
        if logp is not None:
            score = score + weight * (np.exp(logp[s]) @ np.exp(logp[0]).T)
        member.append(hungarian(score.T))                                    # chain (query of session 0) -> query of s
    member = np.stack(member)
    for _ in range(sweeps):
        changed = 0
        for s in range(S):
            score = sum(link[s][t][:, member[t]] for t in range(S) if t != s)                 # (query of s, chain)
            if logp is not None:
                pooled = sum(logp[t][member[t]] for t in range(S) if t != s)                  # (chain, candidate)
                pooled = pooled - np.logaddexp.reduce(pooled, axis=1, keepdims=True)
                score = score + weight * np.log(np.exp(logp[s]) @ np.exp(pooled).T + 1e-12)   # P(query and chain share a candidate)
            new = hungarian(score.T)
            changed += int((new != member[s]).sum())
            member[s] = new
        if not changed:
            break
    return member


def pooled_logits(logits, member):
    """Evidence of every chain: the mean of its members' rows. (chains, candidates)."""
    return np.mean([x[m] for x, m in zip(logits, member)], 0)
