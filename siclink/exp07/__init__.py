"""exp07_pass40 — high-ceiling inductive/transductive engines (CUDA worker + Mac verify).

ALLOW_KAGGLE_SUBMIT stays False. Never mix inductive and transductive scores.
"""
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False

__all__ = [
    "hybrid_ocf",
    "spike_denoiser_t20",
    "forward_v1_twin",
    "tcn_contour",
    "fusion",
]
