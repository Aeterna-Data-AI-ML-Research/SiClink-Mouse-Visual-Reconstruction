"""EXP280: rescore the leading fused gates against the mice2 x4 drawing.

Same 343 check characters, seed 21, own picture and near relatives struck.
The fallback drawing is pairtest_check_mice2_21_rcg.npz, official OCF 24.59.
Decoder predictions of those drawings are e_{mouse}_6_e280m2draw.npz rows
2748:3091. The older mice1-drawing predictions are used only to check that
this fit code reproduces the saved mice1 gaps.

This is a mice2-drawing comparison. It is not a mice1-drawing result.

Rules, fixed before scoring, each keeping the mice2 drawing unless the
named condition holds:
- 1.5 nat band fit gate: summed two-mouse whitened fit of the saved
  temperature-3.5 band picture is strictly higher
- repeat veto: that fit and the repeat score are both strictly higher
- repeat-only gate: the repeat score is strictly higher
- mice2-only fit gate: the mice2 whitened fit of the band picture is
  strictly higher
- 3.0 nat band fit gate and repeat veto: the same tests on the saved
  3.0 nat band picture
- top-16 fit gate: the fused fit of the saved top-16 consensus is
  strictly higher
- worst-mouse pick gate: both mice fit the saved worst-mouse band pick
  strictly better than the drawing

Official OCF after each gate.

usage: fusebandm2gates.py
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

parts = [bits0]
for fname, tag, g0 in ADD:
    img = np.load(D / f"{fname}.npz")["images"][2748:]
    parts.append(np.packbits((img >= 128).reshape(len(img), -1), axis=1))
    del img
BT = np.concatenate(parts)
assert len(BT) == 1006829, len(BT)
del parts

bp2 = Path("/tmp/siclink262/pairtest_check_mice2_21_rcg.npz")
bp1 = Path("/tmp/siclink262/pairtest_check_mice1_21_rcg.npz")
assert np.array_equal(np.load(bp2)["h"], h)
assert np.array_equal(np.load(bp1)["h"], h)
draw2 = np.load(bp2)["xx4"]
draw1 = np.load(bp1)["xx4"]
assert not np.array_equal(draw1, draw2)

band15 = np.load("/tmp/siclink280/fusebandmice1.npz")
band30 = np.load("/tmp/siclink280/fuseband30.npz")
top16 = np.load("/tmp/siclink280/fuseband16.npz")
minfit = np.load("/tmp/siclink280/fusebandminfit.npz")
scan = np.load("/tmp/siclink280/fusebandmice1pick.npz")
saved_rep = np.load("/tmp/siclink280/fusebandrepveto.npz")
for saved in (band15, band30, top16, minfit, scan, saved_rep):
    assert np.array_equal(saved["h"], h)

ix15 = band15["top_idx"][np.arange(len(h)), band15["pick"]]
ix30 = band30["top_idx"][np.arange(len(h)), band30["pick"]]
ix16 = scan["top_idx"][np.arange(len(h)), top16["pick"]]
ixmin = scan["top_idx"][np.arange(len(h)), minfit["pick"]]


def pic(ix):
    return np.unpackbits(BT[ix], axis=1).reshape(len(ix), 64, 64).astype("u1") * np.uint8(255)


assert np.array_equal(pic(ix15), band15["band_img"])
assert np.array_equal(pic(ix30), band30["band_img"])
assert np.array_equal(pic(ix16), top16["band_img"])
min_img = pic(ixmin)


def unit(a):
    a = a - a.mean(-1, keepdims=True)
    n = np.linalg.norm(a, axis=-1, keepdims=True) + 1e-9
    return a / n


def library(m, Lw):
    d = np.load(U / f"b_{m}.npz")
    lin = np.load(U / f"lin_{m}.npz")
    P0 = d["P"].astype("f4")
    extra = []
    for fname, tag, _ in ADD:
        pred = np.load(D / f"e_{m}_6_{tag}.npz")["pred"][2748:].astype("f4")
        extra.append((pred @ lin["lin"] + lin["off"]).astype("f4"))
        del pred
    raw = [P0, *extra]
    white = [(P0 @ Lw).astype("f4"), *[(e @ Lw).astype("f2") for e in extra]]
    return raw, white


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


def draw_feat(m, tag):
    lin = np.load(U / f"lin_{m}.npz")
    raw = np.load(D / f"e_{m}_6_{tag}.npz")["pred"][2748:3091].astype("f4")
    return (raw @ lin["lin"] + lin["off"]).astype("f4")


cands = {"b15": ix15, "b30": ix30, "t16": ix16, "mn": ixmin}
fit = {name: {m: np.zeros(len(h)) for m in MICE} for name in cands}
rep = {name: np.zeros(len(h)) for name in cands}
draw_fit = {tag: {m: np.zeros(len(h)) for m in MICE} for tag in ("old", "new")}
draw_rep = {tag: np.zeros(len(h)) for tag in ("old", "new")}

for m in MICE:
    d = np.load(U / f"b_{m}.npz")
    H, noise = d["H"].astype("f8"), d["noise"].astype("f8")
    Lw = np.linalg.cholesky(np.linalg.inv(H @ H.T + np.diag(noise**2 / 5))).astype("f4")
    Y = d["one"][order].astype("f4") @ Lw
    raw_lib, white_lib = library(m, Lw)
    raw_rep = np.load(U / f"f_{m}_6.npz")["tr"][h].astype("f4")
    assert raw_rep.shape[1] == 5
    lin = np.load(U / f"lin_{m}.npz")
    rep_u = unit((raw_rep @ lin["lin"] + lin["off"]) @ Lw)
    for name, ix in cands.items():
        white = pred_rows(white_lib, ix)
        raw = pred_rows(raw_lib, ix)
        fit[name][m] = (white * Y).sum(1) - 0.5 * (white * white).sum(1)
        rep[name] += (unit(raw @ Lw)[:, None, :] * rep_u).sum(-1).mean(1)
    for tag, pred_tag in (("old", "e280gate"), ("new", "e280m2draw")):
        feat = draw_feat(m, pred_tag)
        white = feat @ Lw
        draw_fit[tag][m] = (white * Y).sum(1) - 0.5 * (white * white).sum(1)
        draw_rep[tag] += (unit(feat @ Lw)[:, None, :] * rep_u).sum(-1).mean(1)
    print(f"fits {m}", flush=True)

old15 = (fit["b15"]["mice1"] + fit["b15"]["mice2"]) - (draw_fit["old"]["mice1"] + draw_fit["old"]["mice2"])
oldrep = rep["b15"] - draw_rep["old"]
assert np.allclose(old15, saved_rep["fit_gap"], atol=1e-3), float(np.max(np.abs(old15 - saved_rep["fit_gap"])))
assert np.allclose(oldrep, saved_rep["rep_gap"], atol=1e-3), float(np.max(np.abs(oldrep - saved_rep["rep_gap"])))
print("mice1-drawing fit and repeat gaps reproduced", flush=True)

gray = ocf(draw2, truth, workers=2)
assert abs(float(gray.mean()) - 24.591375536760633) < 1e-6
print(f"mice2 x4 drawing official OCF {gray.mean():.2f}", flush=True)


def report(name, scores):
    dlt = scores - gray
    se = float(dlt.std(ddof=1) / len(dlt) ** 0.5)
    wins = int((scores > gray).sum())
    losses = int((scores < gray).sum())
    ties = int(np.isclose(scores, gray).sum())
    nz = dlt[~np.isclose(dlt, 0)]
    wp = float(wilcoxon(nz, alternative="greater").pvalue) if len(nz) else 1.0
    sp = float(binomtest(wins, wins + losses, 0.5, alternative="greater").pvalue) if wins + losses else 1.0
    bar = wp < 0.05 and sp < 0.05 and losses <= wins
    verdict = "clears paired tests" if bar else "does not clear paired tests"
    print(
        f"{name} official OCF {scores.mean():.2f}  minus mice2 drawing {dlt.mean():+.2f} +- {se:.2f}  z {dlt.mean() / se:.2f}  beats drawing {(scores > gray).mean():.3f}  ties {ties}  Wilcoxon p {wp:.4f}  sign {wins}/{losses}/{ties}  sign p {sp:.4f}  {verdict} vs mice2 drawing; not a mice1-drawing KEEP",
        flush=True,
    )
    return scores


def emit(take, cand_img):
    out = draw2.copy()
    out[take] = cand_img[take]
    return ocf(out, truth, workers=2)


fit15 = (fit["b15"]["mice1"] + fit["b15"]["mice2"]) - (draw_fit["new"]["mice1"] + draw_fit["new"]["mice2"])
rep15 = rep["b15"] - draw_rep["new"]
fit30 = (fit["b30"]["mice1"] + fit["b30"]["mice2"]) - (draw_fit["new"]["mice1"] + draw_fit["new"]["mice2"])
rep30 = rep["b30"] - draw_rep["new"]
fit16 = (fit["t16"]["mice1"] + fit["t16"]["mice2"]) - (draw_fit["new"]["mice1"] + draw_fit["new"]["mice2"])
gap2 = fit["b15"]["mice2"] - draw_fit["new"]["mice2"]
take_min = (fit["mn"]["mice1"] > draw_fit["new"]["mice1"]) & (fit["mn"]["mice2"] > draw_fit["new"]["mice2"])

rows = {}
rows["band15"] = report("1.5 nat band consensus", band15["mbr"])
rows["fit15"] = report("1.5 nat band fit gate", emit(fit15 > 0, band15["band_img"]))
print(f"1.5 fit prefers band {(fit15 > 0).mean():.3f}  repeat prefers band {(rep15 > 0).mean():.3f}", flush=True)
rows["repveto"] = report("1.5 nat repeat veto", emit((fit15 > 0) & (rep15 > 0), band15["band_img"]))
rows["reponly"] = report("1.5 nat repeat-only gate", emit(rep15 > 0, band15["band_img"]))
rows["mice2only"] = report("mice2-only band fit gate", emit(gap2 > 0, band15["band_img"]))
rows["band30"] = report("3.0 nat band consensus", band30["mbr"])
rows["fit30"] = report("3.0 nat band fit gate", emit(fit30 > 0, band30["band_img"]))
rows["rep30"] = report("3.0 nat repeat veto", emit((fit30 > 0) & (rep30 > 0), band30["band_img"]))
rows["top16"] = report("top-16 consensus", top16["mbr"])
rows["top16gate"] = report("top-16 fit gate", emit(fit16 > 0, top16["band_img"]))
rows["minpick"] = report("worst-mouse band pick", ocf(min_img, truth, workers=2))
rows["mingate"] = report("worst-mouse pick gate", emit(take_min, min_img))

np.savez(
    "/tmp/siclink280/fusebandm2gates.npz",
    h=h,
    gray=gray,
    gap15=fit15,
    gaprep15=rep15,
    gap30=fit30,
    gaprep30=rep30,
    gap16=fit16,
    **{f"score_{k}": v for k, v in rows.items()},
)
print("done", flush=True)
