"""EXP280: fused band fit gate, switched only when split halves also prefer the band picture.

Same bench as fusemap.py. Band pictures come from the saved
temperature-3.5 fused band consensus in fusebandmice1.npz.

Split-half score, same construction as fusesplit.py:
- repeats 0-2 and repeats 3-4, each with its own whitener
- for each mouse, keep the smaller of the two half fits
- sum the two mice

Rules, fixed before scoring:
- split-only gate: emit the band picture only when its split-half score
  is strictly higher than the stored mice1 drawing
- split veto: emit the band picture only when both the fused 5-repeat
  fit and the split-half score are strictly higher than the drawing

The drawing is not re-optimized. Official OCF after each gate.

usage: fusebandsplitveto.py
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
chosen = saved["top_idx"][np.arange(len(h)), saved["pick"]]
fit_gap = saved["gap1"] + saved["gap2"]


def pred_rows(m, ix):
    d = np.load(U / f"b_{m}.npz")
    lin = np.load(U / f"lin_{m}.npz")
    P0 = d["P"].astype("f4")
    extra = []
    for fname, tag, _ in ADD:
        pred = np.load(D / f"e_{m}_6_{tag}.npz")["pred"][2748:].astype("f4")
        extra.append((pred @ lin["lin"] + lin["off"]).astype("f4"))
        del pred
    srcs = [P0, *extra]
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


split_gap = np.zeros(len(h), "f8")
for m in MICE:
    d = np.load(U / f"b_{m}.npz")
    lin = np.load(U / f"lin_{m}.npz")
    H, noise = d["H"].astype("f8"), d["noise"].astype("f8")
    raw = np.load(U / f"f_{m}_6.npz")["tr"][h].astype("f4")
    assert raw.shape[1] == 5
    half = {
        "A": raw[:, :3].mean(1) @ lin["lin"] + lin["off"],
        "B": raw[:, 3:].mean(1) @ lin["lin"] + lin["off"],
    }
    Lw_h = {
        "A": np.linalg.cholesky(np.linalg.inv(H @ H.T + np.diag(noise**2 / 3))).astype("f4"),
        "B": np.linalg.cholesky(np.linalg.inv(H @ H.T + np.diag(noise**2 / 2))).astype("f4"),
    }
    band_raw = pred_rows(m, chosen)
    draw_feat = np.load(D / f"e_{m}_6_e280gate.npz")["pred"][2748:3091].astype("f4")
    draw_feat = (draw_feat @ lin["lin"] + lin["off"]).astype("f4")
    band_half = []
    draw_half = []
    for name in ("A", "B"):
        y = half[name] @ Lw_h[name]
        Pb = band_raw @ Lw_h[name]
        Pd = draw_feat @ Lw_h[name]
        band_half.append((Pb * y).sum(1) - 0.5 * (Pb * Pb).sum(1))
        draw_half.append((Pd * y).sum(1) - 0.5 * (Pd * Pd).sum(1))
    split_gap += np.minimum(band_half[0], band_half[1]) - np.minimum(draw_half[0], draw_half[1])


def report(name, take):
    out = draw_img.copy()
    out[take] = band_img[take]
    scores = ocf(out, truth, workers=2)
    dlt = scores - gray
    se = float(dlt.std(ddof=1) / len(dlt) ** 0.5)
    wins = int((scores > gray).sum())
    losses = int((scores < gray).sum())
    ties = int(np.isclose(scores, gray).sum())
    nz = dlt[~np.isclose(dlt, 0)]
    wp = float(wilcoxon(nz, alternative="greater").pvalue) if len(nz) else 1.0
    sp = float(binomtest(wins, wins + losses, 0.5, alternative="greater").pvalue) if wins + losses else 1.0
    print(
        f"{name} official OCF {scores.mean():.2f}  minus drawing {dlt.mean():+.2f} +- {se:.2f}  z {dlt.mean() / se:.2f}  switched {take.mean():.3f}  beats drawing {(scores > gray).mean():.3f}  ties {ties}  Wilcoxon p {wp:.4f}  sign {wins}/{losses}/{ties}  sign p {sp:.4f}",
        flush=True,
    )
    return scores


print(f"mice1 gray drawing official OCF {gray.mean():.2f}", flush=True)
print(
    f"split gap mean {split_gap.mean():+.2f}  split prefers band {(split_gap > 0).mean():.3f}  fit prefers band {(fit_gap > 0).mean():.3f}",
    flush=True,
)
s_only = report("split-only band gate", split_gap > 0)
s_veto = report("split veto gate", (fit_gap > 0) & (split_gap > 0))
np.savez(
    "/tmp/siclink280/fusebandsplitveto.npz",
    h=h,
    gray=gray,
    split_only=s_only,
    split_veto=s_veto,
    split_gap=split_gap,
    fit_gap=fit_gap,
)
print("done", flush=True)
