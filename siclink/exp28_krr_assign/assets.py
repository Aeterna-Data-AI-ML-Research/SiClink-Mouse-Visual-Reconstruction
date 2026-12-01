"""Task-1 candidate glyphs embedded from the public 35.717 notebook."""

from __future__ import annotations

import base64
import zlib
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
CAND_BITS_SHA256 = "978cf462fb87e5b73109d39a9001ab0a10f723423e5b68a546cab8182466de46"


def load_cand_chars() -> str:
    return (DATA / "CAND_CHARS.txt").read_text(encoding="utf-8").strip()


def load_cand_bits_b64() -> str:
    return (DATA / "CAND_BITS.b64").read_text(encoding="ascii").strip()


def load_CG() -> tuple[np.ndarray, str]:
    """Return (340,64,64) float32 {0,1} bitmaps and the 340-char string."""
    chars = load_cand_chars()
    packed = DATA / "CG_340.npz"
    if packed.exists():
        z = np.load(packed, allow_pickle=True)
        CG = z["CG"].astype(np.float32)
        assert CG.shape == (340, 64, 64)
        assert len(chars) == 340
        return CG, chars
    bits = load_cand_bits_b64()
    CG = (
        np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(bits)), np.uint8))
        .reshape(340, 64, 64)
        .astype(np.float32)
    )
    return CG, chars
