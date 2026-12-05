"""Soft 8-block linear-probability biological synchronization."""
from __future__ import annotations

import numpy as np

from scripts.exp32_expected_ocf import posterior
from siclink.exp120_t1_biosync.affinity import cross_affinity, within_affinity


def rz(L: np.ndarray) -> np.ndarray:
    L = np.asarray(L, np.float64)
    x = L - L.mean(1, keepdims=True)
    x = x - x.mean(0, keepdims=True)
    s = np.median(x.std(1)) + 1e-8
    return (x / s).astype(np.float64)


def row_l2norm(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, np.float64)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


def sync_8block(
    L_init: list[np.ndarray] | None,
    X_blocks: list[np.ndarray],
    mouse_of: list[int],
    *,
    Z_blocks: list[np.ndarray] | None = None,
    tau_bio_same: float = 0.20,
    tau_bio_cross: float = 0.20,
    w_same: float = 1.0,
    w_cross: float = 1.0,
    n_iters: int = 2,
    tau_m: tuple[float, float] = (0.16, 0.12),
    standalone: str | None = None,
) -> list[np.ndarray]:
    """
    Soft sync over 8 blocks.
    standalone: None | 'same' | 'cross' — if set, return pure bio L (zero L_init).
    """
    B = len(X_blocks)
    assert B == 8 and len(mouse_of) == 8
    # affinities
    A_same = [[None] * B for _ in range(B)]
    A_cross = [[None] * B for _ in range(B)]
    for a in range(B):
        for b in range(B):
            if a == b:
                continue
            if mouse_of[a] == mouse_of[b]:
                raw = within_affinity(X_blocks[a], X_blocks[b])
                A_same[b][a] = posterior(raw.astype(np.float32), float(tau_bio_same))
            else:
                if Z_blocks is None:
                    continue
                raw = cross_affinity(Z_blocks[a], Z_blocks[b])
                A_cross[b][a] = posterior(raw.astype(np.float32), float(tau_bio_cross))

    # init posteriors
    if L_init is None or standalone in ("same", "cross"):
        # uniform start for standalone bio vote
        P = [np.full((X_blocks[b].shape[0], X_blocks[b].shape[0]), 1.0 / X_blocks[b].shape[0], np.float64) for b in range(B)]
        # for standalone, donors use identity-like from affinity applied to one-hot? 
        # Use: start from posterior of zero logits? Better: use affinity-transported uniform is useless.
        # STANDALONE means L_same/L_cross only — build from A @ I  (i.e. A itself as soft assignment to shared glyph index)
        # With aligned rows (same glyph order), A[b←a] already maps a-rows→b-rows; use A as P donor when labels aligned.
        # For shuffled CV, donors carry posterior over bank columns — need L_init columns.
        # Here we assume shared bank columns; P_t from L_init when available.
        if L_init is not None and standalone is None:
            P = [posterior(np.asarray(L_init[b], np.float32), float(tau_m[mouse_of[b]])) for b in range(B)]
        elif L_init is not None:
            P = [posterior(np.asarray(L_init[b], np.float32), float(tau_m[mouse_of[b]])) for b in range(B)]
        else:
            # pure bio Step0-style: treat affinity rows as correspondence; no column bank
            # return affinities as pseudo-L for evaluation elsewhere
            raise ValueError("L_init required for sync_8block scoring over bank columns")
    else:
        P = [posterior(np.asarray(L_init[b], np.float32), float(tau_m[mouse_of[b]])) for b in range(B)]

    L_out = [None] * B
    for _ in range(max(1, n_iters)):
        new_P = []
        for b in range(B):
            same_terms = []
            cross_terms = []
            for a in range(B):
                if a == b:
                    continue
                if mouse_of[a] == mouse_of[b] and A_same[b][a] is not None:
                    same_terms.append(A_same[b][a] @ P[a])
                if mouse_of[a] != mouse_of[b] and A_cross[b][a] is not None:
                    cross_terms.append(A_cross[b][a] @ P[a])
            if same_terms:
                P_same = np.mean(same_terms, 0)
                L_same = np.log(P_same + 1e-4)
            else:
                L_same = np.zeros_like(P[b])
            if cross_terms:
                P_cross = np.mean(cross_terms, 0)
                L_cross = np.log(P_cross + 1e-4)
            else:
                L_cross = np.zeros_like(P[b])

            if standalone == "same":
                L_sync = rz(L_same)
            elif standalone == "cross":
                L_sync = rz(L_cross)
            else:
                L0 = rz(L_init[b]) if L_init is not None else 0.0
                L_sync = L0 + w_same * rz(L_same) + w_cross * rz(L_cross)
            L_out[b] = L_sync
            Pb = posterior(L_sync.astype(np.float32), float(tau_m[mouse_of[b]]))
            new_P.append(0.5 * P[b] + 0.5 * Pb)
        P = new_P
    return L_out
