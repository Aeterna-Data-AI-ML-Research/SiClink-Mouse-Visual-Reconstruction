#!/usr/bin/env python3
"""Gate A: visual-NN open-font fidelity vs train pictures (no Unicode map).

ALLOW_KAGGLE_SUBMIT=False. No training / no zip. $0 local.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("COPYFILE_DISABLE", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from siclink.features import load_pictures
from siclink.metrics import eval_ocf_uint8
from siclink.models.v1_forward import contour_maps_12
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root
from siclink.postprocess import binarize_glyphs
from siclink.validation import build_fold_protocol

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "font_visual_nn_probe"
OUT.mkdir(parents=True, exist_ok=True)
FONT_DIR = ROOT / ".cache_tmp" / "fonts"
CROP = (slice(11, 54), slice(15, 53))  # [11:54, 15:53]
N_BANK = 2500
N_QUERY = 200
PX_SIZES = (38, 40, 42)
SEED = 0

# Prefer open-license fonts already cached / downloadable.
CANDIDATES = [
    {
        "name": "NotoSansCJKsc-Regular",
        "license": "SIL OFL-1.1",
        "paths": [
            FONT_DIR / "NotoSansSC-Regular.otf",
            FONT_DIR / "NotoSansCJKsc-Regular.otf",
        ],
    },
    {
        "name": "FandolSong-Regular",
        "license": "GPL (Fandol)",
        "paths": [FONT_DIR / "FandolSong-Regular.otf"],
    },
    {
        "name": "FandolHei-Regular",
        "license": "GPL (Fandol)",
        "paths": [FONT_DIR / "FandolHei-Regular.otf"],
    },
    {
        "name": "WenQuanYi-MicroHei",
        "license": "GPL+FE / Apache-2.0 dual",
        "paths": [FONT_DIR / "wqy-microhei.ttc"],
    },
]


def gb2312_level1_chars(n: int = N_BANK) -> list[str]:
    """First n GB2312 Level-1 Simplified Chinese chars (qu/wei 16–55)."""
    out: list[str] = []
    for qu in range(16, 56):
        for wei in range(1, 95):
            try:
                ch = bytes([0xA0 + qu, 0xA0 + wei]).decode("gb2312")
            except UnicodeDecodeError:
                continue
            if ch.strip():
                out.append(ch)
            if len(out) >= n:
                return out
    return out[:n]


def render_char(font: ImageFont.FreeTypeFont, ch: str) -> np.ndarray:
    canvas = Image.new("L", (64, 64), 0)
    draw = ImageDraw.Draw(canvas)
    # Measure and center inside crop box
    bbox = draw.textbbox((0, 0), ch, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    y0, y1 = 11, 54
    x0, x1 = 15, 53
    cw, chh = x1 - x0, y1 - y0
    x = x0 + (cw - tw) // 2 - bbox[0]
    y = y0 + (chh - th) // 2 - bbox[1]
    draw.text((x, y), ch, fill=255, font=font)
    arr = np.asarray(canvas, dtype=np.uint8)
    # Crisp binary
    return np.where(arr >= 128, 255, 0).astype(np.uint8)


def render_bank(font_path: Path, px: int, chars: list[str]) -> np.ndarray:
    font = ImageFont.truetype(str(font_path), px)
    imgs = np.empty((len(chars), 64, 64), np.uint8)
    for i, ch in enumerate(chars):
        imgs[i] = render_char(font, ch)
    return imgs


def contour12_flat(bin_u8: np.ndarray, device: torch.device) -> np.ndarray:
    """(N, 12*H*W) L2-normalized oriented-contour features."""
    mag = contour_maps_12(bin_u8, device)  # (N,12,64,64)
    # Use crop region only for matching fidelity to glyph canvas
    mag = mag[:, :, CROP[0], CROP[1]]
    flat = mag.reshape(len(bin_u8), -1).astype(np.float32)
    flat /= np.linalg.norm(flat, axis=1, keepdims=True) + 1e-8
    return flat


def top1_nn(query: np.ndarray, bank: np.ndarray) -> np.ndarray:
    # cosine = dot for L2-normalized
    sims = query @ bank.T
    return np.argmax(sims, axis=1).astype(np.int64)


def resolve_fonts(max_fonts: int = 3) -> list[dict]:
    found = []
    for c in CANDIDATES:
        for p in c["paths"]:
            if p.exists() and p.stat().st_size > 1000:
                try:
                    ImageFont.truetype(str(p), 40)
                except Exception:
                    continue
                found.append({**c, "path": p})
                break
        if len(found) >= max_fonts:
            break
    return found


def main() -> int:
    t0 = time.perf_counter()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    fonts = resolve_fonts(3)
    if not fonts:
        print("NO_OPEN_FONTS_FOUND")
        return 2
    chars = gb2312_level1_chars(N_BANK)
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    pics = binarize_glyphs(load_pictures(root))  # already 0/255 binary-ish
    pics = np.where(pics >= 128, 255, 0).astype(np.uint8)
    proto = build_fold_protocol(root, fold=0, seed=0)
    # Fold-0 seen glyph ids from train_fit
    seen = sorted({int(it["target"]) for it in proto["train_fit"]})
    rng = np.random.default_rng(SEED)
    q_ids = rng.choice(seen, size=min(N_QUERY, len(seen)), replace=False)
    q_imgs = pics[q_ids]
    print(f"device={device} fonts={len(fonts)} bank={len(chars)} queries={len(q_ids)}", flush=True)

    q_feat = contour12_flat(q_imgs, device)
    rows = []
    for fmeta in fonts:
        for px in PX_SIZES:
            t1 = time.perf_counter()
            bank = render_bank(fmeta["path"], px, chars)
            # drop blank renders
            ink = (bank > 0).reshape(len(bank), -1).sum(1)
            keep = ink >= 8
            bank = bank[keep]
            if len(bank) < 100:
                print(f"SKIP {fmeta['name']} px={px} too few ink glyphs", flush=True)
                continue
            b_feat = contour12_flat(bank, device)
            nn = top1_nn(q_feat, b_feat)
            pred = bank[nn]
            # Official PNG-parity OCF (batched)
            scores = np.asarray(
                eval_ocf_uint8(pred, q_imgs, device="cpu", batch_size=16),
                dtype=np.float64,
            ).ravel()
            row = {
                "font_name": fmeta["name"],
                "license": fmeta["license"],
                "path": str(fmeta["path"]),
                "px_size": px,
                "n_bank": int(len(bank)),
                "n_query": int(len(q_ids)),
                "mean_nn_seen_ocf": float(scores.mean()),
                "p90_ocf": float(np.quantile(scores, 0.90)),
                "frac_ocf_ge_75": float((scores >= 75.0).mean()),
                "elapsed_s": time.perf_counter() - t1,
            }
            rows.append(row)
            print(
                f"{row['font_name']:28s} | {row['license']:22s} | {px:2d} | "
                f"{row['mean_nn_seen_ocf']:7.3f} | {row['p90_ocf']:7.3f} | {row['frac_ocf_ge_75']:.3f}",
                flush=True,
            )

    best = max(rows, key=lambda r: r["mean_nn_seen_ocf"]) if rows else None
    verdict = "PASS" if best and best["mean_nn_seen_ocf"] >= 72.0 else "HARD KILL"
    out = {
        "rows": rows,
        "best": best,
        "verdict": verdict,
        "threshold": 72.0,
        "elapsed_s": time.perf_counter() - t0,
        "allow_kaggle_submit": False,
    }
    (OUT / "gate_a_table.json").write_text(json.dumps(out, indent=2))
    print(f"VERDICT={verdict} best_mean={best['mean_nn_seen_ocf'] if best else None:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
