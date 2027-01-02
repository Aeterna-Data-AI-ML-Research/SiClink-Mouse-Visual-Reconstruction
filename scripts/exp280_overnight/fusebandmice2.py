"""EXP280: keep the mice1 gray drawing unless mice2 fits the band picture better.

Same bench as fusemap.py. Band pictures come from the saved
temperature-3.5 fused band consensus in fusebandmice1.npz.

Rule, fixed before scoring:
- compare the mice2 whitened fit of the band picture with the mice2
  whitened fit of the stored mice1 drawing
- emit the band picture only when the mice2 fit is strictly higher;
  otherwise keep the drawing

Also rescores the already reported fused-fit gate on the same saved
band pictures. The drawing is not re-optimized. Official OCF after
each gate.

usage: fusebandmice2.py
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
ADD = (("poolnk", "nk", 2), ("pooldn", "dn", 3), ("poolpr", "pr", 4))

bits0 = np.load(U / "b_img.npz")["bits"]
held_all = np.load(U / "b_mice1.npz")["held"]
assert np.array_equal(held_all, np.load(U / "b_mice2.npz")["held"])
rng = np.random.default_rng(SEED)
order = rng.permutation(len(held_all))[:343]
h = held_all[order]
truth = np.unpackbits(bits0[h], axis=1).reshape(-1, 64, 64).astype("u1") * np.uint8(255)

saved = np.load("/tmp/siclink280/fusebandmice1.npz")
assert np.array_equal(saved["h"], h)
band_img = saved["band_img"]
bp = Path("/tmp/siclink262/pairtest_check_mice1_21_rcg.npz")
assert np.array_equal(np.load(bp)["h"], h)
draw_img = np.load(bp)["xx4"]
gray = saved["gray"]

parts = [bits0]
for fname, tag, g0 in ADD:
    img = np.load(D / f"{fname}.npz")["images"][2748:]
    parts.append(np.packbits((img >= 128).reshape(len(img), -1), axis=1))
    del img
BT = np.concatenate(parts)
assert len(BT) == 1006829, len(BT)
del parts

chosen = saved["top_idx"][np.arange(len(h)), saved["pick"]]
band_from_bits = np.unpackbits(BT[chosen], axis=1).reshape(len(h), 64, 64).astype("u1") * np.uint8(255)
assert np.array_equal(band_from_bits, band_img)


def se(a):
    return float(a.std(ddof=1) / len(a) ** 0.5)


def whitener(m):
    d = np.load(U / f"b_{m}.npz")
    H, noise = d["H"].astype("f8"), d["noise"].astype("f8")
    return np.linalg.cholesky(np.linalg.inv(H @ H.T + np.diag(noise**2 / 5))).astype("f4")


def pred_rows(m, ix, Lw):
    d = np.load(U / f"b_{m}.npz")
    lin = np.load(U / f"lin_{m}.npz")
    P0 = d["P"].astype("f4") @ Lw
    extra = []
    for fname, tag, _ in ADD:
        pred = np.load(D / f"e_{m}_6_{tag}.npz")["pred"][2748:].astype("f4")
        extra.append(((pred @ lin["lin"] + lin["off"]) @ Lw).astype("f2"))
        del pred
    out = np.empty((len(ix), P0.shape[1]), "f4")
    cuts = [0, len(P0)]
    n = len(P0)
    for e in extra:
        n += len(e)
        cuts.append(n)
    for lo, hi, src in zip(cuts[:-1], cuts[1:], [P0, *extra]):
        sel = (ix >= lo) & (ix < hi)
        if sel.any():
            out[sel] = src[ix[sel] - lo].astype("f4", copy=False)
    return out


fit_gap = {}
for m in MICE:
    d = np.load(U / f"b_{m}.npz")
    lin = np.load(U / f"lin_{m}.npz")
    Lw = whitener(m)
    Y = d["one"][order].astype("f4") @ Lw
    gate = np.load(D / f"e_{m}_6_e280gate.npz")["pred"][2748:3091].astype("f4")
    gate = ((gate @ lin["lin"] + lin["off"]) @ Lw).astype("f4")
    Pf = pred_rows(m, chosen, Lw)
    band_fit = (Pf * Y).sum(1) - 0.5 * (Pf * Pf).sum(1)
    draw_fit = (gate * Y).sum(1) - 0.5 * (gate * gate).sum(1)
    fit_gap[m] = band_fit - draw_fit

assert np.allclose(fit_gap["mice1"], saved["gap1"], atol=1e-3)
assert np.allclose(fit_gap["mice2"], saved["gap2"], atol=1e-3)

gray_now = ocf(draw_img, truth, workers=2)
assert np.allclose(gray_now, gray, atol=1e-4), (float(gray_now.mean()), float(gray.mean()))

take2 = fit_gap["mice2"] > 0
out2 = draw_img.copy()
out2[take2] = band_img[take2]
s2 = ocf(out2, truth, workers=2)

takef = (fit_gap["mice1"] + fit_gap["mice2"]) > 0
outf = draw_img.copy()
outf[takef] = band_img[takef]
sf = ocf(outf, truth, workers=2)


def report(name, scores, take):
    dlt = scores - gray
    wins = int((scores > gray).sum())
    losses = int((scores < gray).sum())
    ties = int(np.isclose(scores, gray).sum())
    nz = dlt[~np.isclose(dlt, 0)]
    wp = float(wilcoxon(nz, alternative="greater").pvalue) if len(nz) else 1.0
    sp = float(binomtest(wins, wins + losses, 0.5, alternative="greater").pvalue) if wins + losses else 1.0
    z = float(dlt.mean() / se(dlt)) if se(dlt) else 0.0
    print(
        f"{name} official OCF {scores.mean():.2f}  minus drawing {dlt.mean():+.2f} +- {se(dlt):.2f}  z {z:.2f}  switched {take.mean():.3f}  beats drawing {(scores > gray).mean():.3f}  ties {ties}  Wilcoxon p {wp:.4f}  sign {wins}/{losses}/{ties}  sign p {sp:.4f}",
        flush=True,
    )


print(f"mice1 gray drawing official OCF {gray.mean():.2f}", flush=True)
print(
    f"mice2 fit gap mean {fit_gap['mice2'].mean():+.2f}  fused fit gap mean {(fit_gap['mice1'] + fit_gap['mice2']).mean():+.2f}",
    flush=True,
)
report("mice2 fit gate", s2, take2)
report("fused fit gate restore", sf, takef)
np.savez(
    "/tmp/siclink280/fusebandmice2.npz",
    h=h,
    gray=gray,
    mice2=s2,
    fused=sf,
    take2=take2,
    takef=takef,
    gap1=fit_gap["mice1"],
    gap2=fit_gap["mice2"],
)
print("done", flush=True)
