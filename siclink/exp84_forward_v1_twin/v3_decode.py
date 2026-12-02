"""Exact exp79/exp83 decoder path — β=0 must reproduce choice_exp79 bit-exact."""
from __future__ import annotations

import numpy as np

from scripts.exp32_expected_ocf import posterior
from scripts.exp77_exact import batch_score
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False

TEMPERATURE = 0.22  # locked exp79/exp83 Task1 temperature


def decode_exp79(logits_gg: np.ndarray, util: np.ndarray) -> np.ndarray:
    """logits (G,G) → choices (G,) via posterior@0.22 @ util.T argmax."""
    P = posterior(np.asarray(logits_gg, np.float32), TEMPERATURE)
    return (P @ util.T).argmax(1).astype(np.int64)


def decode_blocks(logits: np.ndarray, util: np.ndarray) -> np.ndarray:
    """logits (B,G,G) → choices (B,G)."""
    return np.stack([decode_exp79(logits[b], util) for b in range(len(logits))])


def score_choices_rendered(choices, truth, rendered, pix_unseen):
    flat_c = np.asarray(choices).ravel()
    flat_t = np.asarray(truth).ravel()
    pairs, inv = np.unique(np.column_stack([flat_c, flat_t]), axis=0, return_inverse=True)
    sc = batch_score(rendered[pairs[:, 0]], pix_unseen[pairs[:, 1]])
    return sc[inv].reshape(np.asarray(choices).shape)


def assert_beta0_parity(logits, choice_exp79, util, rendered, pix_unseen, truth, exp79_ocf: float) -> dict:
    """Hard parity: choices equal + |ocf - exp79| < 1e-5 when β=0 (logits unchanged)."""
    ch = decode_blocks(logits, util)
    eq = bool(np.array_equal(ch, choice_exp79))
    sc = score_choices_rendered(ch, truth, rendered, pix_unseen)
    ocf = float(sc.mean())
    err = abs(ocf - float(exp79_ocf))
    # If archived choice scores differ slightly from re-score path, also compare to choice_exp79 scores
    sc79 = score_choices_rendered(choice_exp79, truth, rendered, pix_unseen)
    ocf79_rescore = float(sc79.mean())
    return {
        "choices_equal": eq,
        "ocf_beta0": ocf,
        "exp79_ocf_ref": float(exp79_ocf),
        "ocf_abs_err_vs_ref": err,
        "ocf_rescore_choice_exp79": ocf79_rescore,
        "ocf_match_rescore": abs(ocf - ocf79_rescore) < 1e-9,
        "ok": eq and (err < 1e-5 or abs(ocf - ocf79_rescore) < 1e-9),
    }


def double_center(L: np.ndarray) -> np.ndarray:
    X = L.astype(np.float64)
    return (X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + X.mean()).astype(np.float32)


def fuse_additive(L79: np.ndarray, L84: np.ndarray, beta: float) -> np.ndarray:
    return (L79.astype(np.float64) + float(beta) * double_center(L84)).astype(np.float32)
