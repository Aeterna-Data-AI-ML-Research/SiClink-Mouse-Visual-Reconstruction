"""EXP280: crisp MAP after adding the recipe pool.

The December 29 drawing bench counted the recipe pool and gave it weight 0.
The drawing arm with a positive recipe weight was not finished. This script
stays crisp: add the 27,520 recipe pictures at weight 4, same as the other
added sets, strike the check character and near relatives, and score the
most believed picture with official OCF.

usage: rcgmap.py mouse
"""
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts/exp276_pairtrue"))
from ocfmp import ocf

m = sys.argv[1]
U = Path("/tmp/siclink262/up_bd")
D = Path("/tmp/siclink260")
TEMP, SEED = 3.5, 21
BASE_FAMS = ("known", "font", "halves", "strokes", "rare", "24 families")
ADD = (("poolnk", "nk"), ("pooldn", "dn"), ("poolpr", "pr"), ("poolrcg", "rcg"))

z = np.load(U / "b_img.npz")
bits0, lab, w0, fam = z["bits"], z["lab"].astype(int), z["w"].astype("f8"), [str(x) for x in z["fam"]]
d = np.load(U / f"b_{m}.npz")
lin = np.load(U / f"lin_{m}.npz")
held_all = d["held"]
rng = np.random.default_rng(SEED)
order = rng.permutation(len(held_all))[:343]
h = held_all[order]
Yraw = d["one"][order].astype("f4")
truth_bits = bits0[h]
truth = np.unpackbits(truth_bits, axis=1).reshape(-1, 64, 64).astype("u1") * np.uint8(255)

parts = [bits0]
groups = [np.where(np.isin(lab, [fam.index(f) for f in BASE_FAMS if f in fam]), 0, 1).astype("i1")]
logw = [np.where(groups[0] == 0, np.log(np.clip(w0, 1e-300, None)), 0.0)]
for fname, tag in ADD:
    img = np.load(D / f"{fname}.npz")["images"][2748:]
    packed = np.packbits((img >= 128).reshape(len(img), -1), axis=1)
    parts.append(packed)
    groups.append(np.full(len(img), 1, "i1"))
    logw.append(np.zeros(len(img)))
    del img
BT = np.concatenate(parts)
GRP = np.concatenate(groups)
LW = np.concatenate(logw).astype("f4")
LW = LW + np.log(np.where(GRP == 0, 1.0, 4.0)).astype("f4")
N = len(BT)
assert N == 1034349, N
n_base = len(bits0)
n_rcg0 = N - 27520
del parts, bits0

H, noise = d["H"].astype("f8"), d["noise"].astype("f8")
Lw = np.linalg.cholesky(np.linalg.inv(H @ H.T + np.diag(noise**2 / 5))).astype("f4")
Y = Yraw @ Lw
P0 = d["P"].astype("f4") @ Lw
extra = []
for fname, tag in ADD:
    pred = np.load(D / f"e_{m}_6_{tag}.npz")["pred"][2748:].astype("f4")
    extra.append(((pred @ lin["lin"] + lin["off"]) @ Lw).astype("f2"))
    del pred


def pred_chunk(a, b):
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


held_set = np.zeros(len(P0), bool)
held_set[held_all] = True
ink = np.concatenate([np.unpackbits(BT[a : a + 65536], axis=1).sum(1) for a in range(0, N, 65536)]).astype("f4")
tb = np.unpackbits(truth_bits, axis=1).astype("f4")
tink = tb.sum(1)

best_log = np.full(len(h), -1e9, "f4")
best_idx = np.full(len(h), -1, "i4")
CH = 16384
for a in range(0, N, CH):
    b = min(N, a + CH)
    P = pred_chunk(a, b)
    fit = Y @ P.T - 0.5 * (P * P).sum(1)
    logit = fit / TEMP + LW[a:b]
    if a < len(P0):
        local_held = held_set[a : min(b, len(P0))]
        logit[:, : len(local_held)][:, local_held] = -1e9
    pics = np.unpackbits(BT[a:b], axis=1).astype("f4")
    inter = tb @ pics.T
    iou = inter / (tink[:, None] + ink[a:b] - inter + 1e-9)
    logit[iou > 0.5] = -1e9
    j = logit.argmax(1)
    better = logit[np.arange(len(h)), j] > best_log
    best_log[better] = logit[np.arange(len(h)), j][better]
    best_idx[better] = a + j[better]
    if a % (CH * 8) == 0:
        print(f"{m} fit {b}/{N}", flush=True)


def pic(ix):
    return np.unpackbits(BT[ix], axis=1).reshape(len(ix), 64, 64).astype("u1") * np.uint8(255)


def se(a):
    return float(a.std(ddof=1) / len(a) ** 0.5)


map_s = ocf(pic(best_idx), truth, workers=2)
from_rcg = best_idx >= n_rcg0
print(f"{m} candidates {N}  MAP from recipe pool {from_rcg.mean():.3f}", flush=True)
print(f"{m} recipe MAP official OCF {map_s.mean():.2f}", flush=True)
bp = Path(f"/tmp/siclink262/pairtest_check_{m}_21_rcg.npz")
if bp.exists():
    assert np.array_equal(np.load(bp)["h"], h)
    gray = ocf(np.load(bp)["xx4"], truth, workers=2)
    print(f"{m} recipe MAP minus gray drawing {gray.mean():.2f}: {(map_s - gray).mean():+.2f} +- {se(map_s - gray):.2f}", flush=True)
else:
    print(f"{m} gray drawing baseline missing", flush=True)
# paired against the earlier MAP without the recipe pool, same shape order
prev = Path(f"/tmp/siclink280/crispmbr_{m}.npz")
if prev.exists() and np.array_equal(np.load(prev)["h"], h):
    old = np.load(prev)["map"]
    print(f"{m} recipe MAP minus previous MAP {old.mean():.2f}: {(map_s - old).mean():+.2f} +- {se(map_s - old):.2f}", flush=True)

np.savez(f"/tmp/siclink280/rcgmap_{m}.npz", h=h, map=map_s, idx=best_idx, from_rcg=from_rcg)
print("done", flush=True)
