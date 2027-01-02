"""EXP280: cut the mice2 x4 check drawing at 128 and rescore.

Same 343 check characters, seed 21. Truth is the held picture from the
belief store, binarized by the official scorer at 128. The cut is the
host ground-truth threshold, fixed before scoring.

The older mice2 w0 drawing gained a little from this cut. The harder
mice1 x4 drawing lost. This scores the mice2 x4 drawing, which was not
on disk for that check.

usage: binmice2x4.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts/exp276_pairtrue"))
from ocfmp import ocf

U = Path("/tmp/siclink262/up_bd")
SEED = 21
bits0 = np.load(U / "b_img.npz")["bits"]
held_all = np.load(U / "b_mice1.npz")["held"]
assert np.array_equal(held_all, np.load(U / "b_mice2.npz")["held"])
rng = np.random.default_rng(SEED)
order = rng.permutation(len(held_all))[:343]
h = held_all[order]
truth = np.unpackbits(bits0[h], axis=1).reshape(-1, 64, 64).astype("u1") * np.uint8(255)

bp = Path("/tmp/siclink262/pairtest_check_mice2_21_rcg.npz")
assert np.array_equal(np.load(bp)["h"], h)
gray_img = np.load(bp)["xx4"]
cut_img = np.where(gray_img >= 128, 255, 0).astype("u1")
gray = ocf(gray_img, truth, workers=2)
hard = ocf(cut_img, truth, workers=2)
assert abs(float(gray.mean()) - 24.591375536760633) < 1e-6
dlt = hard - gray
se = float(dlt.std(ddof=1) / len(dlt) ** 0.5)
wins = int((hard > gray).sum())
losses = int((hard < gray).sum())
ties = int(np.isclose(hard, gray).sum())
nz = dlt[~np.isclose(dlt, 0)]
wp = float(wilcoxon(nz, alternative="greater").pvalue) if len(nz) else 1.0
sp = float(binomtest(wins, wins + losses, 0.5, alternative="greater").pvalue) if wins + losses else 1.0
keep = wp < 0.05 and sp < 0.05 and losses <= wins
print(f"mice2 x4 drawing official OCF {gray.mean():.2f}", flush=True)
print(
    f"cut at 128 official OCF {hard.mean():.2f}  delta {dlt.mean():+.2f} +- {se:.2f}  z {dlt.mean() / se:.2f}  win/loss/tie {wins}/{losses}/{ties}  Wilcoxon p {wp:.4f}  sign p {sp:.4f}  {'KEEP' if keep else 'KILL'}",
    flush=True,
)
np.savez("/tmp/siclink280/binmice2x4.npz", h=h, gray=gray, hard=hard)
print("done", flush=True)
