"""EXP280: summed two-mouse MAP at temperature 2.0.

Same bench as fusemap.py. Rule, fixed before scoring: add the two mice's
x4 belief logits at temperature 2.0, strike held pictures and near
relatives, take the MAP. Official OCF after the pick.

usage: fuset2.py
"""
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts/exp276_pairtrue"))
from ocfmp import ocf

U = Path("/tmp/siclink262/up_bd")
D = Path("/tmp/siclink260")
TEMP, SEED = 2.0, 21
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
        Y, P0, extra = mouse[m]
        P = pred_chunk(P0, extra, a, b)
        fit = Y @ P.T - 0.5 * (P * P).sum(1)
        logit += fit / TEMP + LW[a:b]
    logit[strike] = -1e9
    j = logit.argmax(1)
    better = logit[np.arange(len(h)), j] > best
    best[better] = logit[np.arange(len(h)), j][better]
    pick[better] = a + j[better]
    if a % (CH * 8) == 0:
        print(f"fit {b}/{N}", flush=True)


def se(a):
    return float(a.std(ddof=1) / len(a) ** 0.5)


img = np.unpackbits(BT[pick], axis=1).reshape(len(h), 64, 64).astype("u1") * np.uint8(255)
sc = ocf(img, truth, workers=2)
print(f"fuse temp 2.0 official OCF {sc.mean():.2f}", flush=True)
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
    print(f"fuse temp 2.0 minus {tag} {gray.mean():.2f}: {dd.mean():+.2f} +- {se(dd):.2f}  beats {(dd > 0).mean():.3f}", flush=True)
np.savez("/tmp/siclink280/fuset2.npz", h=h, t2=sc)
print("done", flush=True)
