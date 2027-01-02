"""EXP280: pick the fused band candidate by whitened fit, then gate against the mice1 drawing.

Same bench as fusemap.py. Candidate lists come from the saved fused
temperature-3.5 scan in fusebandmice1pick.npz. The band is fused logit
within 1.5 nats of MAP, at most 128 candidates.

Rules, fixed before scoring:
- mice2 fit pick: inside the band, choose the candidate with the highest
  mice2 whitened fit
- summed fit pick: inside the band, choose the candidate with the highest
  sum of the two mice's whitened fits
- each pick is emitted alone, and again behind a gate that keeps the
  stored mice1 drawing unless the same fit used for the pick is strictly
  higher than that fit of the drawing

mice1 fit pick and worst-mouse fit pick were already scored and lost.
These two rules have not. The drawing is not re-optimized. Official OCF.

usage: fusebandfitpick.py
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
SEED, BAND, CAP = 21, 1.5, 128
MICE = ("mice1", "mice2")
ADD = (("poolnk", "nk", 2), ("pooldn", "dn", 3), ("poolpr", "pr", 4))

bits0 = np.load(U / "b_img.npz")["bits"]
held_all = np.load(U / "b_mice1.npz")["held"]
assert np.array_equal(held_all, np.load(U / "b_mice2.npz")["held"])
rng = np.random.default_rng(SEED)
order = rng.permutation(len(held_all))[:343]
h = held_all[order]
truth = np.unpackbits(bits0[h], axis=1).reshape(-1, 64, 64).astype("u1") * np.uint8(255)

parts = [bits0]
for fname, tag, g0 in ADD:
    img = np.load(D / f"{fname}.npz")["images"][2748:]
    parts.append(np.packbits((img >= 128).reshape(len(img), -1), axis=1))
    del img
BT = np.concatenate(parts)
assert len(BT) == 1006829, len(BT)
del parts

saved = np.load("/tmp/siclink280/fusebandmice1pick.npz")
assert np.array_equal(saved["h"], h)
top_idx, top_log = saved["top_idx"], saved["top_log"]
bp = Path("/tmp/siclink262/pairtest_check_mice1_21_rcg.npz")
assert np.array_equal(np.load(bp)["h"], h)
draw_img = np.load(bp)["xx4"]


def pic(ix):
    return np.unpackbits(BT[ix], axis=1).reshape(len(ix), 64, 64).astype("u1") * np.uint8(255)


def load_preds(m, Lw):
    d = np.load(U / f"b_{m}.npz")
    lin = np.load(U / f"lin_{m}.npz")
    P0 = d["P"].astype("f4") @ Lw
    extra = []
    for fname, tag, _ in ADD:
        pred = np.load(D / f"e_{m}_6_{tag}.npz")["pred"][2748:].astype("f4")
        extra.append(((pred @ lin["lin"] + lin["off"]) @ Lw).astype("f2"))
        del pred
    return [P0, *extra]


def pred_rows(srcs, ix):
    out = np.empty((len(ix), srcs[0].shape[1]), "f4")
    cuts = [0]
    n = 0
    for s in srcs:
        n += len(s)
        cuts.append(n)
    for lo, hi, src in zip(cuts[:-1], cuts[1:], srcs):
        sel = (ix >= lo) & (ix < hi)
        if sel.any():
            out[sel] = src[ix[sel] - lo].astype("f4", copy=False)
    return out


mouse = {}
for m in MICE:
    d = np.load(U / f"b_{m}.npz")
    lin = np.load(U / f"lin_{m}.npz")
    H, noise = d["H"].astype("f8"), d["noise"].astype("f8")
    Lw = np.linalg.cholesky(np.linalg.inv(H @ H.T + np.diag(noise**2 / 5))).astype("f4")
    Y = d["one"][order].astype("f4") @ Lw
    gate = np.load(D / f"e_{m}_6_e280gate.npz")["pred"][2748:3091].astype("f4")
    gate = ((gate @ lin["lin"] + lin["off"]) @ Lw).astype("f4")
    mouse[m] = (Y, load_preds(m, Lw), gate)
    print(f"loaded {m}", flush=True)

pick2 = np.zeros(len(h), "i4")
pickf = np.zeros(len(h), "i4")
band_n = np.zeros(len(h), "i4")
fit2 = np.empty(len(h), "f8")
fitf = np.empty(len(h), "f8")
draw2 = np.empty(len(h), "f8")
drawf = np.empty(len(h), "f8")
for m in MICE:
    Y, srcs, gate = mouse[m]
    draw = (gate * Y).sum(1) - 0.5 * (gate * gate).sum(1)
    if m == "mice2":
        draw2 = draw
    drawf += draw

for i in range(len(h)):
    n = int(min(CAP, np.sum(top_log[i] >= top_log[i, 0] - BAND)))
    n = max(n, 1)
    band_n[i] = n
    fits = []
    for m in MICE:
        Y, srcs, gate = mouse[m]
        P = pred_rows(srcs, top_idx[i, :n])
        fits.append((P * Y[i]).sum(1) - 0.5 * (P * P).sum(1))
    pick2[i] = int(fits[1].argmax())
    fit2[i] = float(fits[1][pick2[i]])
    summed = fits[0] + fits[1]
    pickf[i] = int(summed.argmax())
    fitf[i] = float(summed[pickf[i]])
    if i % 50 == 0:
        print(f"fit pick {i}/{len(h)} band {n}", flush=True)

gray = ocf(draw_img, truth, workers=2)
img2 = pic(top_idx[np.arange(len(h)), pick2])
imgf = pic(top_idx[np.arange(len(h)), pickf])
s2 = ocf(img2, truth, workers=2)
sf = ocf(imgf, truth, workers=2)
take2 = fit2 > draw2
takef = fitf > drawf
out2 = draw_img.copy()
out2[take2] = img2[take2]
outf = draw_img.copy()
outf[takef] = imgf[takef]
g2 = ocf(out2, truth, workers=2)
gf = ocf(outf, truth, workers=2)


def report(name, scores, switched):
    dlt = scores - gray
    se = float(dlt.std(ddof=1) / len(dlt) ** 0.5)
    wins = int((scores > gray).sum())
    losses = int((scores < gray).sum())
    ties = int(np.isclose(scores, gray).sum())
    nz = dlt[~np.isclose(dlt, 0)]
    wp = float(wilcoxon(nz, alternative="greater").pvalue) if len(nz) else 1.0
    sp = float(binomtest(wins, wins + losses, 0.5, alternative="greater").pvalue) if wins + losses else 1.0
    keep = wp < 0.05 and sp < 0.05 and losses <= wins
    verdict = "KEEP" if keep else "KILL"
    print(
        f"{name} official OCF {scores.mean():.2f}  minus drawing {dlt.mean():+.2f} +- {se:.2f}  z {dlt.mean() / se:.2f}  switched {switched:.3f}  beats drawing {(scores > gray).mean():.3f}  ties {ties}  Wilcoxon p {wp:.4f}  sign {wins}/{losses}/{ties}  sign p {sp:.4f}  {verdict}",
        flush=True,
    )


print(f"mice1 gray drawing official OCF {gray.mean():.2f}", flush=True)
print(
    f"band size median {np.median(band_n):.0f}  mice2 fit pick equals MAP {(pick2 == 0).mean():.3f}  summed fit pick equals MAP {(pickf == 0).mean():.3f}",
    flush=True,
)
report("mice2 fit pick inside fused band", s2, float((pick2 != 0).mean()))
report("mice2 fit pick gate", g2, float(take2.mean()))
report("summed fit pick inside fused band", sf, float((pickf != 0).mean()))
report("summed fit pick gate", gf, float(takef.mean()))
np.savez(
    "/tmp/siclink280/fusebandfitpick.npz",
    h=h,
    gray=gray,
    mice2=s2,
    mice2_gate=g2,
    summed=sf,
    summed_gate=gf,
    take2=take2,
    takef=takef,
    pick2=pick2,
    pickf=pickf,
    band_n=band_n,
)
print("done", flush=True)
