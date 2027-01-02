"""EXP280: how much official OCF a small rendering change costs on real pictures.

Task 4 answers score about 39. This asks whether that level can come from drawing
the right glyph in the wrong style. Each of the 343 check-character pictures is
changed in one way and scored against the unchanged picture with the official
scorer. No recording is read.

usage: styleceil.py
"""
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts/exp276_pairtrue"))
from ocfmp import ocf

held = np.load("/tmp/siclink262/up_bd/b_mice1.npz")["held"]
img = np.load("/tmp/siclink260/poolbd.npz")["images"][held]
assert img.shape == (343, 64, 64)


def shift(a, dy, dx):
    out = np.zeros_like(a)
    y0, y1 = max(0, dy), min(64, 64 + dy)
    x0, x1 = max(0, dx), min(64, 64 + dx)
    out[y0:y1, x0:x1] = a[y0 - dy : y1 - dy, x0 - dx : x1 - dx]
    return out


def morph(a, grow):
    # 3x3 max (grow) or min (shrink) on the grey picture
    p = np.pad(a, 1, mode="constant")
    stack = [p[i : i + 64, j : j + 64] for i in range(3) for j in range(3)]
    return np.max(stack, 0) if grow else np.min(stack, 0)


def scale_ink(a, f):
    return np.clip(np.rint(a.astype("f4") * f), 0, 255).astype("u1")


def zoom(a, f):
    # nearest zoom about the centre, zero outside
    yy, xx = np.mgrid[0:64, 0:64]
    ys = np.clip(np.rint((yy - 31.5) / f + 31.5), 0, 63).astype(int)
    xs = np.clip(np.rint((xx - 31.5) / f + 31.5), 0, 63).astype(int)
    out = a[ys, xs]
    # pixels whose source fell outside the picture stay as the clipped edge; mask them
    src_y = (yy - 31.5) / f + 31.5
    src_x = (xx - 31.5) / f + 31.5
    out = out.copy()
    out[(src_y < 0) | (src_y > 63) | (src_x < 0) | (src_x > 63)] = 0
    return out


variants = {
    "same picture": lambda a: a,
    "shift 1 px right": lambda a: shift(a, 0, 1),
    "shift 2 px right": lambda a: shift(a, 0, 2),
    "shift 3 px right": lambda a: shift(a, 0, 3),
    "grow stroke 1 px": lambda a: morph(a, True),
    "shrink stroke 1 px": lambda a: morph(a, False),
    "ink x0.8": lambda a: scale_ink(a, 0.8),
    "ink x1.2": lambda a: scale_ink(a, 1.2),
    "zoom 0.9": lambda a: zoom(a, 0.9),
    "zoom 1.1": lambda a: zoom(a, 1.1),
    "binarize 128": lambda a: np.where(a >= 128, 255, 0).astype("u1"),
}

print(f"check pictures {len(img)}  ink mean {(img > 0).mean():.3f}")
for name, fn in variants.items():
    pred = np.stack([fn(a) for a in img])
    s = ocf(pred, img, workers=2)
    print(f"  {name:22s}  OCF {s.mean():6.2f}  p10 {np.quantile(s, 0.1):5.1f}  p90 {np.quantile(s, 0.9):5.1f}", flush=True)
