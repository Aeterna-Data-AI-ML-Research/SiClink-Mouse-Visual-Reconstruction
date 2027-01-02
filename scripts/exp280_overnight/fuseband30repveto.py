"""EXP280: 3.0 nat band fit gate, switched only when repeats also prefer the band picture.

Same bench as fusemap.py. Band pictures come from the saved
temperature-3.5 fused consensus with a 3.0 nat band in fuseband30.npz.

Rule, fixed before scoring:
- fused fit is the sum of the two mice's whitened fits
- repeat score is the sum of each mouse's mean correlation between the
  whitened prediction and that mouse's 5 whitened repeats
- emit the band picture only when both the fused fit and the repeat
  score of the band picture are strictly higher than those of the
  stored mice1 drawing; otherwise keep the drawing

The drawing is not re-optimized. Official OCF after the gate.

usage: fuseband30repveto.py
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

saved = np.load("/tmp/siclink280/fuseband30.npz")
assert np.array_equal(saved["h"], h)
band_img = saved["band_img"]
bp = Path("/tmp/siclink262/pairtest_check_mice1_21_rcg.npz")
assert np.array_equal(np.load(bp)["h"], h)
draw_img = np.load(bp)["xx4"]
gray = saved["gray"]
chosen = saved["top_idx"][np.arange(len(h)), saved["pick"]]


def se(a):
    return float(a.std(ddof=1) / len(a) ** 0.5)


def unit(a):
    a = a - a.mean(-1, keepdims=True)
    n = np.linalg.norm(a, axis=-1, keepdims=True) + 1e-9
    return a / n


def pred_rows(m, ix, Lw, whitened):
    d = np.load(U / f"b_{m}.npz")
    lin = np.load(U / f"lin_{m}.npz")
    P0 = d["P"].astype("f4")
    extra = []
    for fname, tag, _ in ADD:
        pred = np.load(D / f"e_{m}_6_{tag}.npz")["pred"][2748:].astype("f4")
        extra.append((pred @ lin["lin"] + lin["off"]).astype("f4"))
        del pred
    if whitened:
        # Match the fused fit gate: base predictions stay f4, pool rows are stored f2.
        srcs = [(P0 @ Lw).astype("f4"), *[(e @ Lw).astype("f2") for e in extra]]
    else:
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


fit_gap = np.zeros(len(h), "f8")
rep_gap = np.zeros(len(h), "f8")
for m in MICE:
    d = np.load(U / f"b_{m}.npz")
    lin = np.load(U / f"lin_{m}.npz")
    H, noise = d["H"].astype("f8"), d["noise"].astype("f8")
    Lw = np.linalg.cholesky(np.linalg.inv(H @ H.T + np.diag(noise**2 / 5))).astype("f4")
    Y = d["one"][order].astype("f4") @ Lw
    raw_draw = np.load(D / f"e_{m}_6_e280gate.npz")["pred"][2748:3091].astype("f4")
    draw_feat = (raw_draw @ lin["lin"] + lin["off"]).astype("f4")
    draw_w = draw_feat @ Lw
    band_w = pred_rows(m, chosen, Lw, whitened=True)
    band_raw = pred_rows(m, chosen, Lw, whitened=False)
    fit_gap += ((band_w * Y).sum(1) - 0.5 * (band_w * band_w).sum(1)) - (
        (draw_w * Y).sum(1) - 0.5 * (draw_w * draw_w).sum(1)
    )
    raw_rep = np.load(U / f"f_{m}_6.npz")["tr"][h].astype("f4")
    assert raw_rep.shape[1] == 5
    rep_u = unit((raw_rep @ lin["lin"] + lin["off"]) @ Lw)
    band_u = unit(band_raw @ Lw)
    draw_u = unit(draw_feat @ Lw)
    rep_gap += (band_u[:, None, :] * rep_u).sum(-1).mean(1) - (draw_u[:, None, :] * rep_u).sum(-1).mean(1)

assert np.allclose(fit_gap, saved["gap1"] + saved["gap2"], atol=1e-3)

take = (fit_gap > 0) & (rep_gap > 0)
out = draw_img.copy()
out[take] = band_img[take]
scores = ocf(out, truth, workers=2)
dlt = scores - gray
wins = int((scores > gray).sum())
losses = int((scores < gray).sum())
ties = int(np.isclose(scores, gray).sum())
nz = dlt[~np.isclose(dlt, 0)]
wp = float(wilcoxon(nz, alternative="greater").pvalue) if len(nz) else 1.0
sp = float(binomtest(wins, wins + losses, 0.5, alternative="greater").pvalue) if wins + losses else 1.0
print(f"mice1 gray drawing official OCF {gray.mean():.2f}", flush=True)
print(
    f"repeat gap mean {rep_gap.mean():+.4f}  repeat prefers band {(rep_gap > 0).mean():.3f}  fit prefers band {(fit_gap > 0).mean():.3f}",
    flush=True,
)
print(
    f"repeat veto gate official OCF {scores.mean():.2f}  minus drawing {dlt.mean():+.2f} +- {se(dlt):.2f}  z {dlt.mean() / se(dlt):.2f}  switched {take.mean():.3f}  beats drawing {(scores > gray).mean():.3f}  ties {ties}  Wilcoxon p {wp:.4f}  sign {wins}/{losses}/{ties}  sign p {sp:.4f}",
    flush=True,
)
np.savez(
    "/tmp/siclink280/fuseband30repveto.npz",
    h=h,
    gray=gray,
    gate=scores,
    take=take,
    fit_gap=fit_gap,
    rep_gap=rep_gap,
)
print("done", flush=True)
