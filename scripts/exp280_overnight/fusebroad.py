"""EXP280: fused temperature-3.5 MAP restricted to the broad set.

Same bench as fusemap.py. The mice1 check drawing places 0.30 of its
belief on the broad set, the pictures outside the usual families.
The dense-pool restriction already lost to the mice1 drawing.

Rule, fixed before scoring:
- candidates: base pictures whose family is outside the usual families
- strike the check character and near relatives, ink overlap above 0.5
- emit the highest fused temperature-3.5 logit picture
- report official OCF against the mice1 drawing

usage: fusebroad.py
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
bits0, lab, fam = z["bits"], z["lab"].astype(int), [str(x) for x in z["fam"]]
held_all = np.load(U / "b_mice1.npz")["held"]
rng = np.random.default_rng(SEED)
order = rng.permutation(len(held_all))[:343]
h = held_all[order]
truth = np.unpackbits(bits0[h], axis=1).reshape(-1, 64, 64).astype("u1") * np.uint8(255)
tb = (truth >= 128).reshape(len(h), -1)
tink = tb.sum(1)
usual = np.isin(lab, [fam.index(f) for f in BASE_FAMS if f in fam])
broad = np.flatnonzero(~usual)
print(f"broad pictures {len(broad)}", flush=True)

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
for a in range(0, len(broad), CH):
    ix = broad[a : a + CH]
    pics = np.unpackbits(bits0[ix], axis=1).astype("f4")
    ink_n = pics.sum(1)
    inter = tb @ pics.T
    iou = inter / (tink[:, None] + ink_n - inter + 1e-9)
    fused = np.zeros((len(h), len(ix)), "f4")
    for m in MICE:
        Y, P = mice[m]
        Pc = P[ix].astype("f4")
        fused += (Y @ Pc.T - 0.5 * (Pc * Pc).sum(1)) / TEMP
    fused[iou > 0.5] = -1e9
    # a held training picture is not a legal check candidate
    held_hit = np.isin(ix, held_all)
    fused[:, held_hit] = -1e9
    local = fused.argmax(1)
    val = fused[np.arange(len(h)), local]
    take = val > best
    best[take] = val[take]
    pick[take] = ix[local[take]]
    if a % (CH * 8) == 0:
        print(f"broad fit {min(a + CH, len(broad))}/{len(broad)}", flush=True)

assert (pick >= 0).all()
pic = np.unpackbits(bits0[pick], axis=1).reshape(len(h), 64, 64).astype("u1") * np.uint8(255)
scores = ocf(pic, truth, workers=2)
gray = np.load("/tmp/siclink280/fusedense.npz")["gray1"]
assert abs(float(gray.mean()) - 32.81197916917345) < 1e-4
dlt = scores - gray
se = float(dlt.std(ddof=1) / len(dlt) ** 0.5)
wins = int((scores > gray).sum())
losses = int((scores < gray).sum())
ties = int(np.isclose(scores, gray).sum())
nz = dlt[~np.isclose(dlt, 0)]
wp = float(wilcoxon(nz, alternative="greater").pvalue) if len(nz) else 1.0
sp = float(binomtest(wins, wins + losses, 0.5, alternative="greater").pvalue) if wins + losses else 1.0
keep = wp < 0.05 and sp < 0.05 and losses <= wins
print(
    f"broad fused MAP official OCF {scores.mean():.2f}  delta {dlt.mean():+.2f} +- {se:.2f}  z {dlt.mean() / se:.2f}  win/loss/tie {wins}/{losses}/{ties}  Wilcoxon p {wp:.4f}  sign p {sp:.4f}  {'KEEP' if keep else 'KILL'}",
    flush=True,
)
np.savez("/tmp/siclink280/fusebroad.npz", h=h, scores=scores, pick=pick, gray=gray)
print("done", flush=True)
