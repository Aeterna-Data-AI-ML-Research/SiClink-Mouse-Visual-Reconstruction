"""FAB-03 step 1. Refit the EXP228 / FAB-02 encoder on all 2,748 glyphs (local MPS, no submission).

Per mouse: 10 full encoders (all glyphs, 4 sessions, 4 repeats) and 2 proxy encoders that hold
out 340 glyphs for the likelihood calibration. Architecture, loss and schedule are FAB-02's.

    python -B -m fab.fab03_refit
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import fab.cleanroom  # noqa: F401  (clean-room guard first)
import fab.fab02_t1_shipped_fusion as B

OUT = Path("runs/fab03_t1_cleanroom")
CKPT = OUT / "checkpoints_2748"
MICE = ("mice1", "mice2")
FULL_SEEDS = tuple(range(22811, 22821))
PROXY_SEEDS = (22801, 22802)
N = 2748


def split():
    cal = np.sort(np.random.default_rng(22800).permutation(N)[:340])
    train = np.setdiff1d(np.arange(N), cal)
    assert len(train) == 2408 and set(train).isdisjoint(cal)
    return train, cal


def zscored(m):
    """(4 sessions, 2748 glyphs, 4 repeats, D) z-scored trials and the statistics used."""
    import scripts.exp228_whitened_v1_cnn as E
    raw = E.load_counts(m)
    assert raw.shape == (4, N, 4, E.UNITS[m] * E.BINS)
    train, _ = split()

    def z(glyphs):
        ref = raw[:, glyphs]
        mu, sd = ref.mean((1, 2), keepdims=True), ref.std((1, 2), keepdims=True).clip(0.05)
        return ((raw - mu) / sd).astype(np.float32), mu, sd
    z_full, mu, sd = z(np.arange(N))
    return z_full, z(train)[0], mu, sd


def images():
    import scripts.exp228_whitened_v1_cnn as E
    sys.path.insert(0, "sources/participant_package_en")
    from src.dataloader import load_images
    pics = load_images(Path("data/official_dataset"))
    assert pics.shape == (N, 64, 64) and pics.dtype == np.uint8 and ((pics > 0) & (pics < 255)).any()
    return E.tensor(pics[:, None].astype(np.float32) / 255.0)       # exact 8-bit grayscale / 255


def main():
    import torch
    import scripts.exp228_whitened_v1_cnn as E
    assert torch.backends.mps.is_available() and (E.PROXY_EPOCHS, E.FULL_EPOCHS) == (10, 12)
    CKPT.mkdir(parents=True, exist_ok=True)
    B.CKPT = CKPT
    train, _ = split()
    img = images()
    for m in MICE:
        z_full, z_proxy, _, _ = zscored(m)
        jobs = [("proxy", s, z_proxy, train, E.PROXY_EPOCHS) for s in PROXY_SEEDS]
        jobs += [("full", s, z_full, np.arange(N), E.FULL_EPOCHS) for s in FULL_SEEDS]
        for kind, seed, trials, idx, epochs in jobs:
            torch.manual_seed(seed)
            net = B.encoder(m)                                    # asserts >= 300k parameters
            assert len(idx) == (2408 if kind == "proxy" else N)   # no subsampling
            B.train_one(net, img, E.tensor(trials), idx, epochs, seed, f"{m}-{kind}{seed}")
            del net
            torch.mps.empty_cache()
    B.log("refit complete")


if __name__ == "__main__":
    main()
