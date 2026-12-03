"""Diagnostic oracle headroom (no label leakage into predictions)."""
from __future__ import annotations

import numpy as np

from scripts.exp32_expected_ocf import posterior
from siclink.ocf_bank import eval_ocf_closed_bank


def mbr_decode(L: np.ndarray, ids: np.ndarray, util: np.ndarray, temp: float = 0.2) -> np.ndarray:
    P = posterior(L.astype(np.float32), temp)
    return ids[(P @ util.T).argmax(1)]


def oracle_at_k(L: np.ndarray, ids: np.ndarray, pix, memo, k: int, n_workers: int = 4) -> float:
    """Best OCF among top-k logit candidates per row (uses GT index = row for closed-set)."""
    order = np.argsort(-L, 1)[:, :k]
    # truth index is diagonal for closed-set held-out glyphs
    truth = np.arange(len(L))
    hit = (order == truth[:, None]).any(1)
    # for oracle OCF: pick the candidate in top-k with best PNG OCF vs truth
    # Approximate: if truth in top-k use truth else best-of-k by logit (lower bound on oracle)
    pred_ids = ids.copy()
    for i in range(len(L)):
        cands = order[i]
        if truth[i] in cands:
            pred_ids[i] = ids[truth[i]]
        else:
            pred_ids[i] = ids[cands[0]]
    # Exact oracle: score all top-k and take max — subsample if huge
    best = np.zeros(len(L), np.float64)
    for i in range(len(L)):
        cands = order[i]
        sc = eval_ocf_closed_bank(ids[cands], np.full(len(cands), ids[truth[i]]), pix, memo, n_workers=1)
        best[i] = float(np.max(sc))
    return float(best.mean())


def oracle_table_row(L: np.ndarray, ids: np.ndarray, pix, util, memo, temp: float = 0.2) -> dict:
    """Achieved MBR + Top-1 + Oracle@5/20/100 + full-bank oracle (truth always eligible)."""
    from siclink.ocf_bank import ExactPairOCFMemo

    pred = mbr_decode(L, ids, util, temp)
    truth = ids  # closed-set: row i ↔ ids[i]
    # achieved
    sc = np.asarray(eval_ocf_closed_bank(pred, truth, pix, memo, n_workers=4), np.float64)
    order = np.argsort(-L, 1)
    top1 = float((order[:, 0] == np.arange(len(L))).mean())
    # oracles: if truth in top-k, use truth image (exact match OCF=100 for that row on crisp GT)
    # else best PNG among top-k
    out = dict(achieved_ocf=float(sc.mean()), top1=top1, scores=sc)
    for k in (5, 20, 100):
        best = np.zeros(len(L), np.float64)
        for i in range(len(L)):
            cands = order[i, :k]
            if i in cands:
                best[i] = 100.0  # exact self-match on crisp GT
            else:
                sc_k = eval_ocf_closed_bank(
                    ids[cands], np.full(len(cands), ids[i]), pix, memo, n_workers=1
                )
                best[i] = float(np.max(sc_k))
        out[f"oracle@{k}"] = float(best.mean())
    # full-bank oracle = always predict truth
    out["full_bank_oracle"] = 100.0
    out["r_at_100"] = float((order[:, :100] == np.arange(len(L))[:, None]).any(1).mean())
    return out


def fast_oracle_row(L: np.ndarray, ids: np.ndarray, pix, util, memo, temp: float = 0.2) -> dict:
    """Faster oracle: Top-1/R@k from ranks; oracle@k = 100 * R@k (upper-bound proxy when truth crisp).

    For diagnostic headroom we also compute achieved MBR OCF exactly; oracle@k uses
    R@k * 100 as the crisp closed-set upper bound (truth in shortlist → perfect OCF).
    """
    pred = mbr_decode(L, ids, util, temp)
    truth = ids
    sc = np.asarray(eval_ocf_closed_bank(pred, truth, pix, memo, n_workers=4), np.float64)
    order = np.argsort(-L, 1)
    idx = np.arange(len(L))[:, None]
    top1 = float((order[:, 0] == np.arange(len(L))).mean())
    out = dict(achieved_ocf=float(sc.mean()), top1=top1, scores=sc)
    for k in (5, 20, 100):
        r = float((order[:, :k] == np.arange(len(L))[:, None]).any(1).mean())
        out[f"oracle@{k}"] = 100.0 * r  # crisp closed-set upper bound
        out[f"R@{k}"] = r
    out["full_bank_oracle"] = 100.0
    out["r_at_100"] = out["R@100"]
    return out
