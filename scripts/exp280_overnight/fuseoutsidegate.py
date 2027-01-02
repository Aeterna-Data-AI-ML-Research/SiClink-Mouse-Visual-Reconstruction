"""EXP280: keep the mice1 drawing unless the outside-usual fused MAP fits better.

Same bench as fuseoutside.py. The outside-usual fused MAP scored 32.93.
That restriction was written after the pool breakdown on this check set.

Rule, fixed before this scoring:
- keep the stored mice1 drawing unless the summed two-mouse whitened fit
  of the outside-usual MAP picture is strictly higher

Official OCF against the mice1 drawing and the mice2 drawing.
A gain against the mice2 drawing is not a mice1 KEEP.

usage: fuseoutsidegate.py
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
BASE_FAMS = ("known", "font", "halves", "strokes", "rare", "24 families")
ADD = (("poolnk", "nk"), ("pooldn", "dn"), ("poolpr", "pr"))
MICE = ("mice1", "mice2")

z = np.load(U / "b_img.npz")
bits0, lab, fam = z["bits"], z["lab"].astype(int), [str(x) for x in z["fam"]]
held_all = np.load(U / "b_mice1.npz")["held"]
rng = np.random.default_rng(SEED)
order = rng.permutation(len(held_all))[:343]
h = held_all[order]
truth = np.unpackbits(bits0[h], axis=1).reshape(-1, 64, 64).astype("u1") * np.uint8(255)

parts = [bits0]
for fname, tag in ADD:
    img = np.load(D / f"{fname}.npz")["images"][2748:]
    parts.append(np.packbits((img >= 128).reshape(len(img), -1), axis=1))
    del img
BT = np.concatenate(parts)
assert len(BT) == 1006829
usual = np.isin(lab, [fam.index(f) for f in BASE_FAMS if f in fam])

saved = np.load("/tmp/siclink280/fuseoutside.npz")
assert np.array_equal(saved["h"], h)
pick = saved["pick"]
assert ((pick >= len(bits0)) | ~usual[np.minimum(pick, len(bits0) - 1)]).all()
pic = np.unpackbits(BT[pick], axis=1).reshape(len(h), 64, 64).astype("u1") * np.uint8(255)


def white_at(m, ix):
    d = np.load(U / f"b_{m}.npz")
    lin = np.load(U / f"lin_{m}.npz")
    H, noise = d["H"].astype("f8"), d["noise"].astype("f8")
    Lw = np.linalg.cholesky(np.linalg.inv(H @ H.T + np.diag(noise**2 / 5))).astype("f4")
    Y = d["one"][order].astype("f4") @ Lw
    P0 = d["P"].astype("f4") @ Lw
    extra = []
    cuts = [0, len(P0)]
    n = len(P0)
    for fname, tag in ADD:
        pred = np.load(D / f"e_{m}_6_{tag}.npz")["pred"][2748:].astype("f4")
        extra.append(((pred @ lin["lin"] + lin["off"]) @ Lw).astype("f2"))
        n += len(extra[-1])
        cuts.append(n)
        del pred
    white = np.empty((len(ix), P0.shape[1]), "f4")
    for row, j in enumerate(ix):
        j = int(j)
        placed = False
        for lo, hi, src in zip(cuts[:-1], cuts[1:], [P0, *extra]):
            if lo <= j < hi:
                white[row] = src[j - lo].astype("f4")
                placed = True
                break
        if not placed:
            raise RuntimeError(j)
    gate = np.load(D / f"e_{m}_6_e280gate.npz")["pred"][2748:3091].astype("f4")
    gate = ((gate @ lin["lin"] + lin["off"]) @ Lw).astype("f4")
    return Y, white, gate


fit_gap = np.zeros(len(h), "f8")
for m in MICE:
    Y, white, gate = white_at(m, pick)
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
    f"mice1 drawing official OCF {gray1.mean():.2f}  outside MAP {saved['outside'].mean():.2f}  fit prefers MAP {take.mean():.3f}",
    flush=True,
)
report("outside MAP fit gate vs mice1 drawing", gray1)
report("outside MAP fit gate vs mice2 drawing", gray2)
np.savez("/tmp/siclink280/fuseoutsidegate.npz", h=h, gray1=gray1, gray2=gray2, gate=scores, take=take, fit_gap=fit_gap)
print("done", flush=True)
