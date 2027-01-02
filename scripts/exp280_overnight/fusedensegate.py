"""EXP280: keep the mice1 drawing unless the dense-pool fused MAP fits better.

Same bench as fusedense.py. The dense-pool fused MAP scored 32.04.

Rule, fixed before scoring:
- keep the stored mice1 drawing unless the summed two-mouse whitened fit
  of the dense-pool MAP picture is strictly higher

Official OCF against the mice1 drawing.

usage: fusedensegate.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts/exp276_pairtrue"))
from ocfmp import ocf

U = Path("/tmp/siclink262/up_bd")
D = Path("/tmp/siclink260")
SEED = 21
MICE = ("mice1", "mice2")

bits0 = np.load(U / "b_img.npz")["bits"]
held_all = np.load(U / "b_mice1.npz")["held"]
rng = np.random.default_rng(SEED)
order = rng.permutation(len(held_all))[:343]
h = held_all[order]
truth = np.unpackbits(bits0[h], axis=1).reshape(-1, 64, 64).astype("u1") * np.uint8(255)

saved = np.load("/tmp/siclink280/fusedense.npz")
assert np.array_equal(saved["h"], h)
n_nk = len(np.load(D / "poolnk.npz")["images"][2748:])
local = saved["pick"] - (len(bits0) + n_nk)
dense_bits = np.packbits(
    (np.load(D / "pooldn.npz")["images"][2748:] >= 128).reshape(-1, 4096), axis=1
)
pic = np.unpackbits(dense_bits[local], axis=1).reshape(len(h), 64, 64).astype("u1") * np.uint8(255)

fit_gap = np.zeros(len(h), "f8")
for m in MICE:
    d = np.load(U / f"b_{m}.npz")
    lin = np.load(U / f"lin_{m}.npz")
    H, noise = d["H"].astype("f8"), d["noise"].astype("f8")
    Lw = np.linalg.cholesky(np.linalg.inv(H @ H.T + np.diag(noise**2 / 5))).astype("f4")
    Y = d["one"][order].astype("f4") @ Lw
    pred = np.load(D / f"e_{m}_6_dn.npz")["pred"][2748:].astype("f4")
    white = ((pred[local] @ lin["lin"] + lin["off"]) @ Lw).astype("f4")
    gate = np.load(D / f"e_{m}_6_e280gate.npz")["pred"][2748:3091].astype("f4")
    gate = ((gate @ lin["lin"] + lin["off"]) @ Lw).astype("f4")
    fit_gap += ((white * Y).sum(1) - 0.5 * (white * white).sum(1)) - (
        (gate * Y).sum(1) - 0.5 * (gate * gate).sum(1)
    )

draw = np.load("/tmp/siclink262/pairtest_check_mice1_21_rcg.npz")["xx4"]
gray = saved["gray1"]
take = fit_gap > 0
out = draw.copy()
out[take] = pic[take]
scores = ocf(out, truth, workers=2)
map_s = saved["scores"]
dlt = scores - gray
se = float(dlt.std(ddof=1) / len(dlt) ** 0.5)
wins = int((scores > gray).sum())
losses = int((scores < gray).sum())
ties = int(np.isclose(scores, gray).sum())
nz = dlt[~np.isclose(dlt, 0)]
wp = float(wilcoxon(nz, alternative="greater").pvalue) if len(nz) else 1.0
sp = float(binomtest(wins, wins + losses, 0.5, alternative="greater").pvalue) if wins + losses else 1.0
keep = wp < 0.05 and sp < 0.05 and losses <= wins
print(f"mice1 drawing official OCF {gray.mean():.2f}  dense MAP {map_s.mean():.2f}  fit prefers MAP {take.mean():.3f}", flush=True)
print(
    f"dense MAP fit gate official OCF {scores.mean():.2f}  delta {dlt.mean():+.2f} +- {se:.2f}  z {dlt.mean() / se:.2f}  win/loss/tie {wins}/{losses}/{ties}  Wilcoxon p {wp:.4f}  sign p {sp:.4f}  {'KEEP' if keep else 'KILL'}",
    flush=True,
)
np.savez("/tmp/siclink280/fusedensegate.npz", h=h, gray=gray, gate=scores, take=take, fit_gap=fit_gap)
print("done", flush=True)
