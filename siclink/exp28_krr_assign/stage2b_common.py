"""Stage-2B shared: PNG-parity memo scoring, crisp glyphs, fusion helpers."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from siclink.exp28_krr_assign.cv_harness import CACHE
from siclink.exp28_krr_assign.features import assign
from siclink.exp28_krr_assign.vision_features import row_z
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False

MEMO = CACHE / "exact_pair_ocf_memo_exp28.npz"
PNG_CACHE = CACHE / "png_parity_scores"
PNG_CACHE.mkdir(parents=True, exist_ok=True)


def crisp_u8(I: np.ndarray) -> np.ndarray:
    x = np.asarray(I)
    if x.dtype == np.uint8:
        return ((x >= 128) * 255).astype(np.uint8)
    return ((x >= 0.5) * 255).astype(np.uint8)


def fuse_assign(L0: np.ndarray, Lv: np.ndarray, w: float) -> np.ndarray:
    if w <= 0:
        return assign(L0)
    return assign((1.0 - w) * row_z(L0) + w * row_z(Lv))


def png_parity_scores(
    pred: np.ndarray,
    yt: np.ndarray,
    GT: np.ndarray,
    *,
    memo: ExactPairOCFMemo | None = None,
    n_workers: int = 2,
    batch_size: int = 16,
) -> np.ndarray:
    """Official PNG-parity OCF via ExactPairOCFMemo + batched src.ocf.score path."""
    from siclink.metrics import eval_ocf_uint8

    memo = memo or ExactPairOCFMemo(MEMO)
    bin_pics = crisp_u8(GT)
    pred = np.asarray(pred, np.int64).ravel()
    yt = np.asarray(yt, np.int64).ravel()
    out = np.full(len(pred), np.nan, dtype=np.float64)
    missing: dict[tuple[int, int], list[int]] = {}
    for k, (p, g) in enumerate(zip(pred.tolist(), yt.tolist())):
        if p == g:
            out[k] = 100.0
            memo.set(p, g, 100.0)
            continue
        hit = memo.get(p, g)
        if hit is not None:
            out[k] = hit
        else:
            missing.setdefault((int(p), int(g)), []).append(k)
    if missing:
        keys = list(missing.keys())
        print(f"[png] scoring {len(keys)} unique missing pairs (batch={batch_size})", flush=True)
        for i0 in range(0, len(keys), batch_size):
            chunk = keys[i0 : i0 + batch_size]
            preds = np.stack([bin_pics[a] for a, _ in chunk])
            gts = np.stack([bin_pics[b] for _, b in chunk])
            sc = eval_ocf_uint8(preds, gts, device="cpu", batch_size=len(chunk))
            for (a, b), s in zip(chunk, sc):
                memo.set(a, b, float(s))
                for k in missing[(a, b)]:
                    out[k] = float(s)
            if (i0 // batch_size) % 20 == 0:
                memo.save()
        memo.save()
    if np.isnan(out).any():
        # fallback spawn path
        out = eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=n_workers).astype(np.float64)
    return out


def get_memo() -> ExactPairOCFMemo:
    return ExactPairOCFMemo(MEMO)
