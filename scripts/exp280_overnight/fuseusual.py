"""EXP280: fused temperature-3.5 MAP restricted to the usual families.

Same bench as fusemap.py. The dense-pool MAP scored 32.04 and the
broad-set MAP scored 32.45. Both lost to the mice1 drawing. The usual
families are the complementary base pool: known, font, halves, strokes,
rare, and 24 families. 150,490 pictures.

Rule, fixed before scoring:
- candidates: base pictures whose family is one of the usual families
- fused logit is the sum of the two mice's logits, fit/3.5 plus the
  usual-family prior log weight; the prior is added once per mouse
- strike the check character and near relatives, ink overlap above 0.5
- emit the highest fused logit picture
- report official OCF against the mice1 drawing and the mice2 drawing

A gain against the mice2 drawing is not a mice1 KEEP.

usage: fuseusual.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts/exp276_pairtrue"))
from ocfmp import ocf

U = Path("/tmp/siclink262/up_bd")
SEED, TEMP = 21, 3.5
MICE = ("mice1", "mice2")
BASE_FAMS = ("known", "font", "halves", "strokes", "rare", "24 families")

z = np.load(U / "b_img.npz")
bits0, lab, w0, fam = z["bits"], z["lab"].astype(int), z["w"].astype("f8"), [str(x) for x in z["fam"]]
held_all = np.load(U / "b_mice1.npz")["held"]
assert np.array_equal(held_all, np.load(U / "b_mice2.npz")["held"])
rng = np.random.default_rng(SEED)
order = rng.permutation(len(held_all))[:343]
h = held_all[order]
truth = np.unpackbits(bits0[h], axis=1).reshape(-1, 64, 64).astype("u1") * np.uint8(255)
tb = (truth >= 128).reshape(len(h), -1)
tink = tb.sum(1)
usual = np.flatnonzero(np.isin(lab, [fam.index(f) for f in BASE_FAMS if f in fam]))
assert len(usual) == 150490, len(usual)
logw = np.log(np.clip(w0, 1e-300, None)).astype("f4")
print(f"usual pictures {len(usual)}", flush=True)

mice = {}
for m in MICE:
    d = np.load(U / f"b_{m}.npz")
    H, noise = d["H"].astype("f8"), d["noise"].astype("f8")
    Lw = np.linalg.cholesky(np.linalg.inv(H @ H.T + np.diag(noise**2 / 5))).astype("f4")
    Y = d["one"][order].astype("f4") @ Lw
    P = (d["P"].astype("f4") @ Lw).astype("f2")
    mice[m] = (Y, P)

best = np.full(len(h), -1e9, "f4")
pick = np.full(len(h), -1, "i4")
CH = 16384
for a in range(0, len(usual), CH):
    ix = usual[a : a + CH]
    pics = np.unpackbits(bits0[ix], axis=1).astype("f4")
    ink_n = pics.sum(1)
    inter = tb @ pics.T
    iou = inter / (tink[:, None] + ink_n - inter + 1e-9)
    fused = np.zeros((len(h), len(ix)), "f4")
    for m in MICE:
        Y, P = mice[m]
        Pc = P[ix].astype("f4")
        fused += (Y @ Pc.T - 0.5 * (Pc * Pc).sum(1)) / TEMP + logw[ix]
    fused[iou > 0.5] = -1e9
    fused[:, np.isin(ix, held_all)] = -1e9
    local = fused.argmax(1)
    val = fused[np.arange(len(h)), local]
    take = val > best
    best[take] = val[take]
    pick[take] = ix[local[take]]
    if a % (CH * 8) == 0:
        print(f"usual fit {min(a + CH, len(usual))}/{len(usual)}", flush=True)

assert (pick >= 0).all()
assert np.isin(pick, usual).all()
pic = np.unpackbits(bits0[pick], axis=1).reshape(len(h), 64, 64).astype("u1") * np.uint8(255)
scores = ocf(pic, truth, workers=2)
gray1 = ocf(np.load("/tmp/siclink262/pairtest_check_mice1_21_rcg.npz")["xx4"], truth, workers=2)
gray2 = np.load("/tmp/siclink280/mice2bandgate.npz")["gray"]
assert abs(float(gray1.mean()) - 32.81197916917345) < 1e-4
assert abs(float(gray2.mean()) - 24.591375536760633) < 1e-6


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


report("usual fused MAP vs mice1 drawing", gray1)
report("usual fused MAP vs mice2 drawing", gray2)
np.savez("/tmp/siclink280/fuseusual.npz", h=h, scores=scores, pick=pick, gray1=gray1, gray2=gray2)
print("done", flush=True)
