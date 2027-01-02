"""EXP280: keep a shared mouse MAP, otherwise use the fused temperature-1 pick.

Same bench as fusemap.py. Rule, fixed before scoring:
- each mouse picks its own x4 MAP at temperature 3.5
- if those two crisp pictures are identical, keep that picture
- otherwise use the summed two-mouse MAP at temperature 1.0

One picture is scored once. Official OCF after the pick.

usage: fuseagree.py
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
    P0 = d["P"].astype("f4") @ Lw
    extra = []
    for fname, tag, _ in ADD:
        pred = np.load(D / f"e_{m}_6_{tag}.npz")["pred"][2748:].astype("f4")
        extra.append(((pred @ lin["lin"] + lin["off"]) @ Lw).astype("f2"))
        del pred
    return Y, P0, extra


def pred_chunk(P0, extra, a, b):
    out = []
    cuts = [0, len(P0)]
    n = len(P0)
    for e in extra:
        n += len(e)
        cuts.append(n)
    for lo, hi, src in zip(cuts[:-1], cuts[1:], [P0, *extra]):
        x0, x1 = max(a, lo), min(b, hi)
        if x0 < x1:
            out.append(src[x0 - lo : x1 - lo].astype("f4", copy=False))
    if not out:
        raise RuntimeError((a, b))
    return out[0] if len(out) == 1 else np.concatenate(out, 0)


mouse = {m: load_mouse(m) for m in MICE}
held_set = np.zeros(mouse["mice1"][1].shape[0], bool)
held_set[held_all] = True
ink = np.concatenate([np.unpackbits(BT[a : a + 65536], axis=1).sum(1) for a in range(0, N, 65536)]).astype("f4")
tb = (truth >= 128).reshape(len(h), -1).astype("f4")
tink = tb.sum(1)

best = {name: np.full(len(h), -1e9, "f4") for name in ("mice1", "mice2", "t1")}
pick = {name: np.full(len(h), -1, "i4") for name in ("mice1", "mice2", "t1")}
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
    fits = {}
    for m in MICE:
        Y, P0, extra = mouse[m]
        P = pred_chunk(P0, extra, a, b)
        fits[m] = Y @ P.T - 0.5 * (P * P).sum(1)
        logit = fits[m] / 3.5 + LW[a:b]
        logit[strike] = -1e9
        j = logit.argmax(1)
        better = logit[np.arange(len(h)), j] > best[m]
        best[m][better] = logit[np.arange(len(h)), j][better]
        pick[m][better] = a + j[better]
    logit = (fits["mice1"] + fits["mice2"]) / 1.0 + 2.0 * LW[a:b]
    logit[strike] = -1e9
    j = logit.argmax(1)
    better = logit[np.arange(len(h)), j] > best["t1"]
    best["t1"][better] = logit[np.arange(len(h)), j][better]
    pick["t1"][better] = a + j[better]
    if a % (CH * 8) == 0:
        print(f"fit {b}/{N}", flush=True)


def pic(ix):
    return np.unpackbits(BT[ix], axis=1).reshape(len(ix), 64, 64).astype("u1") * np.uint8(255)


def se(a):
    return float(a.std(ddof=1) / len(a) ** 0.5)


img1, img2, imgt = pic(pick["mice1"]), pic(pick["mice2"]), pic(pick["t1"])
agree = np.all(img1 == img2, axis=(1, 2))
out = imgt.copy()
out[agree] = img1[agree]
sc = ocf(out, truth, workers=2)
t1 = ocf(imgt, truth, workers=2)
print(f"agree shapes {agree.mean():.3f}", flush=True)
print(f"fuse temp 1.0 official OCF {t1.mean():.2f}", flush=True)
print(f"agree-or-fuse official OCF {sc.mean():.2f}  minus fuse temp 1.0 {(sc - t1).mean():+.2f} +- {se(sc - t1):.2f}", flush=True)
bp = Path("/tmp/siclink262/pairtest_check_mice1_21_rcg.npz")
assert np.array_equal(np.load(bp)["h"], h)
gray1 = ocf(np.load(bp)["xx4"], truth, workers=2)
pos = {int(x): i for i, x in enumerate(held_all)}
rows = np.array([pos[int(x)] for x in h])
w0img = np.clip(np.rint(np.load("/tmp/siclink262/up_e/d_mice2_6_w0.npz")["held"][rows] * 255), 0, 255).astype("u1")
gray2 = ocf(w0img, truth, workers=2)
print(f"mice1 gray drawing {gray1.mean():.2f}", flush=True)
print(f"mice2 x4 gray drawing missing; w0 gray {gray2.mean():.2f}", flush=True)
for gray, tag in ((gray1, "mice1 gray drawing"), (gray2, "mice2 w0 gray")):
    dd = sc - gray
    print(f"agree-or-fuse minus {tag} {gray.mean():.2f}: {dd.mean():+.2f} +- {se(dd):.2f}  beats {(dd > 0).mean():.3f}", flush=True)
np.savez("/tmp/siclink280/fuseagree.npz", h=h, score=sc, t1=t1, agree=agree)
print("done", flush=True)
