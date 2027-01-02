"""EXP280: ceiling of a crisp pick from the fused two-mouse list.

Same bench as fusemap.py. Temperature comes from the command line.
The default 1.0 is the fused list closest to the mice1 gray drawing.
The 256 most believed crisp candidates are kept.

The oracle picks, among those 256, the candidate with the highest ink IoU
to the true picture, then scores that one picture with official OCF. It uses
the true picture, so it is a ceiling, not a method.

usage: fuseceil.py [temperature]
"""
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts/exp276_pairtrue"))
from ocfmp import ocf

U = Path("/tmp/siclink262/up_bd")
D = Path("/tmp/siclink260")
K, SEED = 256, 21
TEMP = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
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

top_idx = np.full((len(h), K), -1, "i4")
top_log = np.full((len(h), K), -1e9, "f4")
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
    # same sum as fusemap.py / fusemore.py: each mouse contributes fit/TEMP + LW
    fused = np.zeros((len(h), b - a), "f4")
    for m in MICE:
        Y, P0, extra = mouse[m]
        P = pred_chunk(P0, extra, a, b)
        fit = Y @ P.T - 0.5 * (P * P).sum(1)
        fused = fused + fit / TEMP + LW[a:b]
    fused[strike] = -1e9
    cat_log = np.concatenate([top_log, fused], 1)
    cat_idx = np.concatenate([top_idx, np.broadcast_to(np.arange(a, b), fused.shape)], 1)
    take = np.argpartition(-cat_log, K, axis=1)[:, :K]
    top_log = np.take_along_axis(cat_log, take, 1)
    top_idx = np.take_along_axis(cat_idx, take, 1)
    if a % (CH * 8) == 0:
        print(f"fit {b}/{N}", flush=True)

ordr = np.argsort(-top_log, 1)
top_idx = np.take_along_axis(top_idx, ordr, 1)


def pic(ix):
    return np.unpackbits(BT[ix], axis=1).reshape(len(ix), 64, 64).astype("u1") * np.uint8(255)


def se(a):
    return float(a.std(ddof=1) / len(a) ** 0.5)


# ceiling rank by ink IoU to the truth; official OCF is scored only on the chosen picture
best_rank = np.zeros(len(h), "i4")
best_iou = np.full(len(h), -1.0, "f4")
for i in range(len(h)):
    cand = np.unpackbits(BT[top_idx[i]], axis=1).astype("f4")
    inter = cand @ tb[i]
    iou = inter / (tink[i] + cand.sum(1) - inter + 1e-9)
    best_rank[i] = int(iou.argmax())
    best_iou[i] = float(iou[best_rank[i]])

map_s = ocf(pic(top_idx[:, 0]), truth, workers=2)
ora = pic(top_idx[np.arange(len(h)), best_rank])
ora_s = ocf(ora, truth, workers=2)
bp = Path("/tmp/siclink262/pairtest_check_mice1_21_rcg.npz")
assert np.array_equal(np.load(bp)["h"], h)
gray = ocf(np.load(bp)["xx4"], truth, workers=2)
print(f"mice1 gray drawing official OCF {gray.mean():.2f}", flush=True)
print(f"fused temp {TEMP:g} MAP official OCF {map_s.mean():.2f}  minus drawing {(map_s - gray).mean():+.2f} +- {se(map_s - gray):.2f}", flush=True)
print(
    f"fused top-256 ink oracle official OCF {ora_s.mean():.2f}  minus drawing {(ora_s - gray).mean():+.2f} +- {se(ora_s - gray):.2f}  beats {(ora_s > gray).mean():.3f}",
    flush=True,
)
print(f"ink-oracle rank median {np.median(best_rank):.0f}  rank 0 on {(best_rank == 0).mean():.3f}  rank below 32 on {(best_rank < 32).mean():.3f}", flush=True)
print("ceiling only, not a method", flush=True)
out = "/tmp/siclink280/fuseceil.npz" if TEMP == 1.0 else f"/tmp/siclink280/fuseceil_{str(TEMP).replace('.', 'p')}.npz"
np.savez(
    out,
    h=h,
    map=map_s,
    oracle=ora_s,
    gray=gray,
    rank=best_rank,
    top_idx=top_idx,
)
print("done", flush=True)
