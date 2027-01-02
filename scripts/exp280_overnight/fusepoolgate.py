"""EXP280: keep the mice1 drawing unless a pool fused MAP fits better.

Same bench as fusepool.py. The new-kind pool MAP scored 29.54 and the
pair-pool MAP scored 23.70.

Rule, fixed before scoring:
- keep the stored mice1 drawing unless the summed two-mouse whitened fit
  of that pool MAP picture is strictly higher

Official OCF against the mice1 drawing and the mice2 drawing.
A gain against the mice2 drawing is not a mice1 KEEP.

usage: fusepoolgate.py nk|pr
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
POOL = {"nk": "poolnk", "pr": "poolpr"}

tag = sys.argv[1]
fname = POOL[tag]
held_all = np.load(U / "b_mice1.npz")["held"]
rng = np.random.default_rng(SEED)
order = rng.permutation(len(held_all))[:343]
h = held_all[order]
bits0 = np.load(U / "b_img.npz")["bits"]
truth = np.unpackbits(bits0[h], axis=1).reshape(-1, 64, 64).astype("u1") * np.uint8(255)

saved = np.load(f"/tmp/siclink280/fusepool_{tag}.npz")
assert np.array_equal(saved["h"], h)
pick = saved["pick"]
img = np.load(D / f"{fname}.npz")["images"][2748:]
pic = (img[pick] >= 128).astype("u1") * np.uint8(255)

fit_gap = np.zeros(len(h), "f8")
for m in MICE:
    d = np.load(U / f"b_{m}.npz")
    lin = np.load(U / f"lin_{m}.npz")
    H, noise = d["H"].astype("f8"), d["noise"].astype("f8")
    Lw = np.linalg.cholesky(np.linalg.inv(H @ H.T + np.diag(noise**2 / 5))).astype("f4")
    Y = d["one"][order].astype("f4") @ Lw
    pred = np.load(D / f"e_{m}_6_{tag}.npz")["pred"][2748:].astype("f4")
    white = ((pred[pick] @ lin["lin"] + lin["off"]) @ Lw).astype("f4")
    gate = np.load(D / f"e_{m}_6_e280gate.npz")["pred"][2748:3091].astype("f4")
    gate = ((gate @ lin["lin"] + lin["off"]) @ Lw).astype("f4")
    fit_gap += ((white * Y).sum(1) - 0.5 * (white * white).sum(1)) - (
        (gate * Y).sum(1) - 0.5 * (gate * gate).sum(1)
    )

draw = np.load("/tmp/siclink262/pairtest_check_mice1_21_rcg.npz")["xx4"]
gray1 = saved["gray1"]
gray2 = saved["gray2"]
take = fit_gap > 0
out = draw.copy()
out[take] = pic[take]
scores = ocf(out, truth, workers=2)


def report(name, base):
    dlt = scores - base
    se = float(dlt.std(ddof=1) / len(dlt) ** 0.5)
    wins = int((scores > base).sum())
    losses = int((scores < base).sum())
    ties = int(np.isclose(scores, base).sum())
    nz = dlt[~np.isclose(dlt, 0)]
    wp = float(wilcoxon(nz, alternative="greater").pvalue) if len(nz) else 1.0
    sp = float(binomtest(wins, wins + losses, 0.5, alternative="greater").pvalue) if wins + losses else 1.0
    keep = wp < 0.05 and sp < 0.05 and losses <= wins
    print(
        f"{name} official OCF {scores.mean():.2f}  delta {dlt.mean():+.2f} +- {se:.2f}  z {dlt.mean() / se:.2f}  win/loss/tie {wins}/{losses}/{ties}  Wilcoxon p {wp:.4f}  sign p {sp:.4f}  {'KEEP' if keep else 'KILL'}",
        flush=True,
    )


print(
    f"mice1 drawing official OCF {gray1.mean():.2f}  {fname} MAP {saved['scores'].mean():.2f}  fit prefers MAP {take.mean():.3f}",
    flush=True,
)
report(f"{fname} MAP fit gate vs mice1 drawing", gray1)
report(f"{fname} MAP fit gate vs mice2 drawing", gray2)
np.savez(f"/tmp/siclink280/fusepoolgate_{tag}.npz", h=h, gray1=gray1, gray2=gray2, gate=scores, take=take, fit_gap=fit_gap)
print("done", flush=True)
