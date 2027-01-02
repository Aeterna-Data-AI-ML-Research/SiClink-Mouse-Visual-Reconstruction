"""EXP280: does binarizing a Task 4 drawing raise official OCF?

The host scores a prediction as uint8/255 against the ground truth binarized at
128. Tasks 1 to 3 of the live package are already black and white. The Task 4
drawings are grey. Stored check-character drawings are scored here as they are
and after a cut at 128, with the official scorer and the PNG uint8 path.

The cut is the host's own ground-truth threshold, fixed before these scores.

usage: bincheck.py
"""
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts/exp276_pairtrue"))
from ocfmp import ocf

held = np.load("/tmp/siclink262/up_bd/b_mice1.npz")["held"]
truth = np.load("/tmp/siclink260/poolbd.npz")["images"][held]
assert truth.shape == (343, 64, 64)
assert np.array_equal(held, np.load("/tmp/siclink262/up_bd/b_mice2.npz")["held"])


def u8(a):
    a = np.asarray(a)
    if a.dtype == np.uint8:
        return a
    return np.clip(np.rint(a * 255.0), 0, 255).astype("u1")


def report(name, pred, gt):
    pred = u8(pred)
    grey = ocf(pred, gt, workers=2)
    hard = ocf(np.where(pred >= 128, 255, 0).astype("u1"), gt, workers=2)
    d = hard - grey
    print(
        f"{name}: n {len(pred)}  grey {grey.mean():.2f}  cut128 {hard.mean():.2f}  "
        f"delta {d.mean():+.2f} +- {d.std(ddof=1) / len(d) ** 0.5:.2f}  "
        f"better {(d > 0).mean():.3f}  grey mid-share {((pred > 0) & (pred < 255)).mean():.3f}",
        flush=True,
    )
    return grey, hard


for mouse in ("mice1", "mice2"):
    draw = np.load(f"/tmp/siclink262/up_e/d_{mouse}_6_w0.npz")["held"]
    report(f"{mouse} check drawings w0", draw, truth)

# pair-test drawings, truth index stored with the file
for mouse in ("mice1", "mice2"):
    p = Path(f"/tmp/siclink262/pairtest_check_{mouse}_21_rcg.npz")
    if not p.exists():
        print(f"{mouse} pair-test drawings missing")
        continue
    z = np.load(p)
    idx = z["h"]
    gt = np.load("/tmp/siclink260/poolbd.npz")["images"][held[idx]] if idx.max() < 343 else np.load("/tmp/siclink260/poolbd.npz")["images"][idx]
    report(f"{mouse} pair-test drawings", z["xx4"], gt)
print("done")
