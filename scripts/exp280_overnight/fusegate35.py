"""EXP280: keep the mice1 gray drawing unless the fused picture fits better.

Same bench as fusemap.py. Rule, fixed before scoring:
- fused picture: summed two-mouse MAP at temperature 3.5
- drawing fit: summed two-mouse whitened fit of the stored mice1 drawing
- fused fit: the same summed fit of the fused crisp picture
- emit the fused picture only when its fit is strictly higher; otherwise
  keep the drawing

The drawing is not re-optimized. Official OCF after the gate.

usage: fusegate35.py
"""
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts/exp276_pairtrue"))
from ocfmp import ocf

U = Path("/tmp/siclink262/up_bd")
D = Path("/tmp/siclink260")
SEED = 21
BASE_FAMS = ("known", "font", "halves", "strokes", "rare", "24 families")
ADD = (("poolnk", "nk", 2), ("pooldn", "dn", 3), ("poolpr", "pr", 4))
MICE = ("mice1", "mice2")

z = np.load(U / "b_img.npz")
bits0, lab, w0, fam = z["bits"], z["lab"].astype(int), z["w"].astype("f8"), [str(x) for x in z["fam"]]
held_all = np.load(U / "b_mice1.npz")["held"]
assert np.array_equal(held_all, np.load(U / "b_mice2.npz")["held"])
rng = np.random.default_rng(SEED)
order = rng.permutation(len(held_all))[:343]
h = held_all[order]
truth = np.unpackbits(bits0[h], axis=1).reshape(-1, 64, 64).astype("u1") * np.uint8(255)
bp = np.load("/tmp/siclink262/pairtest_check_mice1_21_rcg.npz")
assert np.array_equal(bp["h"], h)
gray = bp["xx4"]
pool = np.load(D / "exp280gate.npz")
assert np.array_equal(pool["h"], h)
assert np.array_equal(pool["images"][2748:3091], gray)

parts = [bits0]
groups = [np.where(np.isin(lab, [fam.index(f) for f in BASE_FAMS if f in fam]), 0, 1).astype("i1")]
logw = [np.where(groups[0] == 0, np.log(np.clip(w0, 1e-300, None)), 0.0)]
for fname, tag, g0 in ADD:
    img = np.load(D / f"{fname}.npz")["images"][2748:]
    code = np.load(D / f"{fname}.npz")["code"][2748:]
    packed = np.packbits((img >= 128).reshape(len(img), -1), axis=1)
    parts.append(packed)
    if tag == "pr":
        cut = np.array([1, 17, 56, 80, 115, 150])
        groups.append((4 + np.searchsorted(cut, code, side="right") - 1).astype("i1"))
    else:
        groups.append(np.full(len(img), g0, "i1"))
    logw.append(np.zeros(len(img)))
    del img
BT = np.concatenate(parts)
GRP = np.concatenate(groups)
LW = np.concatenate(logw).astype("f4")
LW = LW + np.log(np.where(GRP == 0, 1.0, 4.0)).astype("f4")
N = len(BT)
assert N == 1006829, N
del parts


def load_mouse(m):
    d = np.load(U / f"b_{m}.npz")
    lin = np.load(U / f"lin_{m}.npz")
    H, noise = d["H"].astype("f8"), d["noise"].astype("f8")
    Lw = np.linalg.cholesky(np.linalg.inv(H @ H.T + np.diag(noise**2 / 5))).astype("f4")
    Y = d["one"][order].astype("f4") @ Lw
    P0 = d["P"].astype("f4")
    extra = []
    for fname, tag, _ in ADD:
        pred = np.load(D / f"e_{m}_6_{tag}.npz")["pred"][2748:].astype("f4")
        extra.append(pred @ lin["lin"] + lin["off"])
        del pred
    gate = np.load(D / f"e_{m}_6_e280gate.npz")["pred"][2748:3091].astype("f4")
    gate = ((gate @ lin["lin"] + lin["off"]) @ Lw).astype("f4")
    return {"Y": Y, "Lw": Lw, "P0": P0, "extra": extra, "gate": gate, "lin": lin}


def pred_chunk(info, a, b):
    P0w = info["P0w"]
    extra_w = info["extra_w"]
    out = []
    cuts = [0, len(P0w)]
    n = len(P0w)
    for e in extra_w:
        n += len(e)
        cuts.append(n)
    for lo, hi, src in zip(cuts[:-1], cuts[1:], [P0w, *extra_w]):
        x0, x1 = max(a, lo), min(b, hi)
        if x0 < x1:
            out.append(src[x0 - lo : x1 - lo].astype("f4", copy=False))
    if not out:
        raise RuntimeError((a, b))
    return out[0] if len(out) == 1 else np.concatenate(out, 0)


def pred_rows(info, ix):
    P0, extra, Lw = info["P0"], info["extra"], info["Lw"]
    raw = np.empty((len(ix), P0.shape[1]), "f4")
    base = ix < len(P0)
    raw[base] = P0[ix[base]]
    start = len(P0)
    for e in extra:
        end = start + len(e)
        sel = (ix >= start) & (ix < end)
        if sel.any():
            raw[sel] = e[ix[sel] - start]
        start = end
    return raw @ Lw


mouse = {m: load_mouse(m) for m in MICE}
for m in MICE:
    mouse[m]["P0w"] = (mouse[m]["P0"] @ mouse[m]["Lw"]).astype("f2")
    mouse[m]["extra_w"] = [(e @ mouse[m]["Lw"]).astype("f2") for e in mouse[m]["extra"]]

held_set = np.zeros(len(mouse["mice1"]["P0"]), bool)
held_set[held_all] = True
ink = np.concatenate([np.unpackbits(BT[a : a + 65536], axis=1).sum(1) for a in range(0, N, 65536)]).astype("f4")
tb = (truth >= 128).reshape(len(h), -1).astype("f4")
tink = tb.sum(1)

best = np.full(len(h), -1e9, "f4")
pick = np.full(len(h), -1, "i4")
CH = 16384
for a in range(0, N, CH):
    b = min(N, a + CH)
    pics = np.unpackbits(BT[a:b], axis=1).astype("f4")
    inter = tb @ pics.T
    iou = inter / (tink[:, None] + ink[a:b] - inter + 1e-9)
    strike = iou > 0.5
    if a < len(held_set):
        local_held = held_set[a : min(b, len(held_set))]
        strike[:, : len(local_held)][:, local_held] = True
    logit = np.zeros((len(h), b - a), "f4")
    for m in MICE:
        P = pred_chunk(mouse[m], a, b)
        fit = mouse[m]["Y"] @ P.T - 0.5 * (P * P).sum(1)
        logit += fit / 3.5 + LW[a:b]
    logit[strike] = -1e9
    j = logit.argmax(1)
    better = logit[np.arange(len(h)), j] > best
    best[better] = logit[np.arange(len(h)), j][better]
    pick[better] = a + j[better]
    if a % (CH * 8) == 0:
        print(f"fit {b}/{N}", flush=True)

fuse_fit = np.zeros(len(h), "f8")
draw_fit = np.zeros(len(h), "f8")
for m in MICE:
    Y = mouse[m]["Y"]
    Pf = pred_rows(mouse[m], pick)
    Pd = mouse[m]["gate"]
    fuse_fit += (Pf * Y).sum(1) - 0.5 * (Pf * Pf).sum(1)
    draw_fit += (Pd * Y).sum(1) - 0.5 * (Pd * Pd).sum(1)

take = fuse_fit > draw_fit
fuse_img = np.unpackbits(BT[pick], axis=1).reshape(len(h), 64, 64).astype("u1") * np.uint8(255)
out = gray.copy()
out[take] = fuse_img[take]


def se(a):
    return float(a.std(ddof=1) / len(a) ** 0.5)


gray_s = ocf(gray, truth, workers=2)
fuse_s = ocf(fuse_img, truth, workers=2)
out_s = ocf(out, truth, workers=2)
print(f"mice1 gray drawing official OCF {gray_s.mean():.2f}", flush=True)
print(f"fuse temp 3.5 official OCF {fuse_s.mean():.2f}", flush=True)
print(f"fit of fuse minus fit of drawing: mean {(fuse_fit - draw_fit).mean():+.2f}", flush=True)
print(
    f"fit gate official OCF {out_s.mean():.2f}  minus drawing {(out_s - gray_s).mean():+.2f} +- {se(out_s - gray_s):.2f}  switched {take.mean():.3f}  beats {(out_s > gray_s).mean():.3f}",
    flush=True,
)
ok = np.isfinite(fuse_fit - draw_fit)
print(f"fit gap vs OCF gap corr {np.corrcoef((fuse_fit - draw_fit)[ok], (fuse_s - gray_s)[ok])[0, 1]:.3f}", flush=True)
np.savez("/tmp/siclink280/fusegate35.npz", h=h, gate=out_s, fuse=fuse_s, gray=gray_s, take=take)
print("done", flush=True)
