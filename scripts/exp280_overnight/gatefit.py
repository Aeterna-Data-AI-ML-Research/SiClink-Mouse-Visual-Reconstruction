"""EXP280: keep the gray drawing unless the band MBR picture fits better.

Rule, fixed before the official scores of the gated output:
- fit is the same whitened response fit used by the belief
- use the band MBR crisp picture only when its fit is strictly higher than
  the fit of the stored gray drawing
- otherwise keep the gray drawing
- report official OCF of the gated output against always using the drawing

usage: gatefit.py
"""
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts/exp276_pairtrue"))
from ocfmp import ocf

U = Path("/tmp/siclink262/up_bd")
D = Path("/tmp/siclink260")
m = "mice1"
pool = np.load(D / "exp280gate.npz")
h = pool["h"]
images = pool["images"]
gray = images[2748:2748 + 343]
mbr = images[2748 + 343 :]
assert len(gray) == 343 and len(mbr) == 343

d = np.load(U / f"b_{m}.npz")
lin = np.load(U / f"lin_{m}.npz")
held_all = d["held"]
rng = np.random.default_rng(21)
order = rng.permutation(len(held_all))[:343]
assert np.array_equal(held_all[order], h)
Yraw = d["one"][order].astype("f4")
H, noise = d["H"].astype("f8"), d["noise"].astype("f8")
Lw = np.linalg.cholesky(np.linalg.inv(H @ H.T + np.diag(noise**2 / 5))).astype("f4")
Y = Yraw @ Lw

pred = np.load(D / f"e_{m}_6_e280gate.npz")["pred"].astype("f4")
assert len(pred) == len(images)
P = ((pred @ lin["lin"] + lin["off"]) @ Lw).astype("f4")
fit_gray = (P[2748:2748 + 343] * Y).sum(1) - 0.5 * (P[2748:2748 + 343] ** 2).sum(1)
fit_mbr = (P[2748 + 343 :] * Y).sum(1) - 0.5 * (P[2748 + 343 :] ** 2).sum(1)
take = fit_mbr > fit_gray
out = np.where(take[:, None, None], mbr, gray)

bits = np.load(U / "b_img.npz")["bits"]
truth = np.unpackbits(bits[h], axis=1).reshape(-1, 64, 64).astype("u1") * np.uint8(255)
gray_s = ocf(gray, truth, workers=2)
mbr_s = ocf(mbr, truth, workers=2)
gate_s = ocf(out, truth, workers=2)


def se(a):
    return float(a.std(ddof=1) / len(a) ** 0.5)


print(f"{m} gray drawing official OCF {gray_s.mean():.2f}", flush=True)
print(f"{m} band MBR official OCF {mbr_s.mean():.2f}", flush=True)
print(f"{m} fit gate takes band MBR on {take.mean():.3f} of shapes", flush=True)
print(
    f"{m} fit gate official OCF {gate_s.mean():.2f}  minus drawing {(gate_s - gray_s).mean():+.2f} +- {se(gate_s - gray_s):.2f}",
    flush=True,
)
print(
    f"{m} fit of band MBR minus fit of drawing: mean {(fit_mbr - fit_gray).mean():+.2f}",
    flush=True,
)
np.savez("/tmp/siclink280/gatefit_mice1.npz", h=h, gray=gray_s, mbr=mbr_s, gate=gate_s, take=take)
print("done", flush=True)
