"""EXP280: keep the mice1 gray drawing unless repeats prefer the band picture.

Same bench as fusemap.py. Band pictures and repeat gaps come from the
saved temperature-3.5 fused band consensus.

Rule, fixed before scoring:
- repeat score is the sum of each mouse's mean correlation between the
  whitened prediction and that mouse's 5 whitened repeats
- emit the band picture only when its repeat score is strictly higher
  than the stored mice1 drawing; otherwise keep the drawing

This is the repeat half of the repeat-veto gate, scored on its own.
The drawing is not re-optimized. Official OCF after the gate.

usage: fusebandrep.py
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

band = np.load("/tmp/siclink280/fusebandmice1.npz")
veto = np.load("/tmp/siclink280/fusebandrepveto.npz")
assert np.array_equal(band["h"], h) and np.array_equal(veto["h"], h)
bp = Path("/tmp/siclink262/pairtest_check_mice1_21_rcg.npz")
assert np.array_equal(np.load(bp)["h"], h)
draw_img = np.load(bp)["xx4"]
gray = band["gray"]
band_img = band["band_img"]

take = veto["rep_gap"] > 0
out = draw_img.copy()
out[take] = band_img[take]
scores = ocf(out, truth, workers=2)
dlt = scores - gray
se = float(dlt.std(ddof=1) / len(dlt) ** 0.5)
wins = int((scores > gray).sum())
losses = int((scores < gray).sum())
ties = int(np.isclose(scores, gray).sum())
nz = dlt[~np.isclose(dlt, 0)]
wp = float(wilcoxon(nz, alternative="greater").pvalue)
sp = float(binomtest(wins, wins + losses, 0.5, alternative="greater").pvalue)
print(f"mice1 gray drawing official OCF {gray.mean():.2f}", flush=True)
print(
    f"repeat-only band gate official OCF {scores.mean():.2f}  minus drawing {dlt.mean():+.2f} +- {se:.2f}  z {dlt.mean() / se:.2f}  switched {take.mean():.3f}  beats drawing {(scores > gray).mean():.3f}  ties {ties}  Wilcoxon p {wp:.4f}  sign {wins}/{losses}/{ties}  sign p {sp:.4f}",
    flush=True,
)
np.savez("/tmp/siclink280/fusebandrep.npz", h=h, gray=gray, gate=scores, take=take, rep_gap=veto["rep_gap"])
print("done", flush=True)
