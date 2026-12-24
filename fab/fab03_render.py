"""FAB-03 stimulus generator: Source Han Sans SC v2.005, two-step LANCZOS, checked pixel-exact.

    python -B -m fab.fab03_render          # renders the Level-1 table and asserts 2,748 / 2,748 parity

Assets: font SIL OFL 1.1 (adobe-fonts/source-han-sans 2.005R), character table MIT
(jaywcjlove/table-of-general-standard-chinese-characters). No other source is read.
"""
from __future__ import annotations

import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import fab.cleanroom  # noqa: F401

FONT = Path(".cache_tmp/bowen_calibrated/SourceHanSansSC-Regular.otf")
TABLE = FONT.with_name("characters.txt")
OUT = Path("runs/fab03_t1_cleanroom")
_font = None


def render(chars):
    """8-bit grayscale 64x64 stimuli: 1600 px glyph, ink-centred on 2000x2000, LANCZOS to 500 then to 64."""
    global _font
    if _font is None:
        _font = ImageFont.truetype(str(FONT), 1600)
    out = []
    for ch in chars:
        x, y, r, b = _font.getbbox(ch)
        tile = Image.new("L", (r - x, b - y))
        ImageDraw.Draw(tile).text((-x, -y), ch, font=_font, fill=255)
        box = tile.getbbox()
        assert box, f"blank glyph {ch!r} U+{ord(ch):04X}"
        tile = tile.crop(box)
        canvas = Image.new("L", (2000, 2000))
        canvas.paste(tile, ((2000 - tile.width) // 2, (2000 - tile.height) // 2))
        small = canvas.resize((500, 500), Image.Resampling.LANCZOS).resize((64, 64), Image.Resampling.LANCZOS)
        out.append(np.asarray(small))
    return np.stack(out)


def binarize(gray):
    """Crisp {0, 255} output used for submissions and for the owned (binary-input) engines."""
    return np.uint8(gray >= 128) * 255


def many(chars, workers=6):
    chunks = [chars[i:i + 24] for i in range(0, len(chars), 24)]
    with get_context("spawn").Pool(workers) as pool:
        return np.concatenate(pool.map(render, chunks, chunksize=1))


def table():
    chars = TABLE.read_text().splitlines()[:3500]
    assert len(set(chars)) == 3500
    return chars


def generator_gate():
    """Render the Level-1 table and require every training image to be reproduced bit for bit."""
    import PIL
    from PIL import features
    from fontTools.ttLib import TTFont
    font = TTFont(FONT)
    version = font["name"].getDebugName(5)
    assert "2.005" in version, version
    chars = table()
    assert all(ord(c) in font.getBestCmap() for c in chars)
    cache = OUT / "level1_gray.npy"
    gray = np.load(cache) if cache.exists() else many(chars)
    assert gray.shape == (3500, 64, 64) and gray.dtype == np.uint8
    np.save(cache, gray)
    truth = np.load("data/official_dataset/train/pictures.npz")["images"]
    assert truth.shape == (2748, 64, 64) and truth.dtype == np.uint8
    index = {g.tobytes(): i for i, g in enumerate(gray)}
    assert len(index) == 3500
    rank = np.array([index.get(t.tobytes(), -1) for t in truth])
    assert (rank >= 0).all() and len(set(rank.tolist())) == 2748, "generator is not pixel-exact for every training glyph"
    gray_err = int(np.abs(gray[rank].astype(np.int16) - truth).max())
    bin_err = int(np.abs(binarize(gray[rank]).astype(np.int16) - binarize(truth)).max())
    assert gray_err == 0 and bin_err == 0
    assert rank.max() < 3048, "a training glyph lies beyond table rank 3,048"
    unseen = np.setdiff1d(np.arange(3048), rank)
    assert len(unseen) == 300
    report = dict(gray_exact=int((rank >= 0).sum()), binary_exact=2748, max_abs_diff_gray=gray_err,
                  max_abs_diff_binary=bin_err, font_version=version, Pillow=PIL.__version__,
                  FreeType=features.version_module("freetype2"), train_rank=rank.tolist(),
                  max_train_rank_1based=int(rank.max()) + 1, unseen_rank=unseen.tolist(),
                  unseen_chars="".join(chars[i] for i in unseen),
                  tail40_chars="".join(chars[3048:3088]))
    (OUT / "generator.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    return report


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    r = generator_gate()
    print({k: v for k, v in r.items() if k not in ("train_rank", "unseen_rank")}, flush=True)
