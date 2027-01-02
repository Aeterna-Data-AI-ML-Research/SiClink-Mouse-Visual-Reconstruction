"""EXP280: crisp vote of the five per-repeat MAP pictures.

Same bench as crispmbr.py: 343 check characters, own picture and near
relatives struck, x4 belief, temperature 3.5.

The stored belief response `one` is the mean used for MAP. The five
recording-6 repeats are projected with the same linear map used by the
earlier repeat checks. Rule, fixed before scoring:
- each repeat picks its own MAP candidate, with one-repeat noise
- plurality: the candidate chosen by the most repeats; ties keep the
  usual MAP from `one`
- pixel vote: a pixel is ink when at least 3 of the 5 repeat-MAP
  pictures have ink

No gray picture is optimized. Official OCF after the vote.

usage: repvote.py mouse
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
ADD = (("poolnk", "nk", 2), ("pooldn", "dn", 3), ("poolpr", "pr", 4))

z = np.load(U / "b_img.npz")
bits0, lab, w0, fam = z["bits"], z["lab"].astype(int), z["w"].astype("f8"), [str(x) for x in z["fam"]]
d = np.load(U / f"b_{m}.npz")
lin = np.load(U / f"lin_{m}.npz")
held_all = d["held"]
rng = np.random.default_rng(SEED)
order = rng.permutation(len(held_all))[:343]
h = held_all[order]
Yraw = d["one"][order].astype("f4")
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

H, noise = d["H"].astype("f8"), d["noise"].astype("f8")
Lw5 = np.linalg.cholesky(np.linalg.inv(H @ H.T + np.diag(noise**2 / 5))).astype("f4")
Lw1 = np.linalg.cholesky(np.linalg.inv(H @ H.T + np.diag(noise**2))).astype("f4")
Y = Yraw @ Lw5
P0 = d["P"].astype("f4")
extra_raw = []
for fname, tag, _ in ADD:
    pred = np.load(D / f"e_{m}_6_{tag}.npz")["pred"][2748:].astype("f4")
    extra_raw.append((pred @ lin["lin"] + lin["off"]).astype("f4"))
    del pred

raw = np.load(D / f"f_{m}_6.npz")["tr"][h].astype("f4")
assert raw.shape[1] == 5
rep = raw @ lin["lin"] + lin["off"]
Yrep = np.stack([rep[:, r] @ Lw1 for r in range(5)], 1)
Ymean = rep.mean(1) @ Lw5


def pred_raw(a, b):
    out = []
    cuts = [0, len(P0)]
    n = len(P0)
    for e in extra_raw:
        n += len(e)
        cuts.append(n)
    for lo, hi, src in zip(cuts[:-1], cuts[1:], [P0, *extra_raw]):
        x0, x1 = max(a, lo), min(b, hi)
        if x0 < x1:
            out.append(src[x0 - lo : x1 - lo].astype("f4", copy=False))
    if not out:
        raise RuntimeError((a, b))
    return out[0] if len(out) == 1 else np.concatenate(out, 0)


held_set = np.zeros(len(P0), bool)
held_set[held_all] = True
ink = np.concatenate([np.unpackbits(BT[a : a + 65536], axis=1).sum(1) for a in range(0, N, 65536)]).astype("f4")
tb = (truth >= 128).reshape(len(h), -1).astype("f4")
tink = tb.sum(1)

best_log = np.full(len(h), -1e9, "f4")
best_idx = np.full(len(h), -1, "i4")
mean_log = np.full(len(h), -1e9, "f4")
mean_idx = np.full(len(h), -1, "i4")
rep_log = np.full((len(h), 5), -1e9, "f4")
rep_idx = np.full((len(h), 5), -1, "i4")
CH = 16384
for a in range(0, N, CH):
    b = min(N, a + CH)
    Praw = pred_raw(a, b)
    pics = np.unpackbits(BT[a:b], axis=1).astype("f4")
    inter = tb @ pics.T
    iou = inter / (tink[:, None] + ink[a:b] - inter + 1e-9)
    strike = iou > 0.5
    if a < len(P0):
        local_held = held_set[a : min(b, len(P0))]
        strike[:, : len(local_held)][:, local_held] = True

    P5 = Praw @ Lw5
    fit = Y @ P5.T - 0.5 * (P5 * P5).sum(1)
    logit = fit / TEMP + LW[a:b]
    logit[strike] = -1e9
    j = logit.argmax(1)
    better = logit[np.arange(len(h)), j] > best_log
    best_log[better] = logit[np.arange(len(h)), j][better]
    best_idx[better] = a + j[better]

    fit_m = Ymean @ P5.T - 0.5 * (P5 * P5).sum(1)
    logit_m = fit_m / TEMP + LW[a:b]
    logit_m[strike] = -1e9
    j = logit_m.argmax(1)
    better = logit_m[np.arange(len(h)), j] > mean_log
    mean_log[better] = logit_m[np.arange(len(h)), j][better]
    mean_idx[better] = a + j[better]

    P1 = Praw @ Lw1
    half = 0.5 * (P1 * P1).sum(1)
    for r in range(5):
        fit_r = Yrep[:, r] @ P1.T - half
        logit_r = fit_r / TEMP + LW[a:b]
        logit_r[strike] = -1e9
        j = logit_r.argmax(1)
        better = logit_r[np.arange(len(h)), j] > rep_log[:, r]
        rep_log[better, r] = logit_r[np.arange(len(h)), j][better]
        rep_idx[better, r] = a + j[better]
    if a % (CH * 8) == 0:
        print(f"{m} fit {b}/{N}", flush=True)


def pic(ix):
    return np.unpackbits(BT[ix], axis=1).reshape(len(ix), 64, 64).astype("u1") * np.uint8(255)


def se(a):
    return float(a.std(ddof=1) / len(a) ** 0.5)


plur = best_idx.copy()
votes = np.zeros(len(h), "i4")
for i in range(len(h)):
    vals, counts = np.unique(rep_idx[i], return_counts=True)
    k = int(counts.argmax())
    if counts[k] >= 2 and (counts == counts[k]).sum() == 1:
        plur[i] = vals[k]
        votes[i] = counts[k]
    else:
        votes[i] = counts.max()

rep_img = pic(rep_idx.reshape(-1)).reshape(len(h), 5, 64, 64)
pix = np.where(rep_img.mean(1) >= 127.5, 255, 0).astype("u1")
map_img = pic(best_idx)
mean_img = pic(mean_idx)
plur_img = pic(plur)

map_s = ocf(map_img, truth, workers=2)
mean_s = ocf(mean_img, truth, workers=2)
plur_s = ocf(plur_img, truth, workers=2)
pix_s = ocf(pix, truth, workers=2)
print(f"{m} MAP official OCF {map_s.mean():.2f}", flush=True)
print(
    f"{m} mean-repeat MAP official OCF {mean_s.mean():.2f}  minus MAP {(mean_s - map_s).mean():+.2f} +- {se(mean_s - map_s):.2f}",
    flush=True,
)
print(
    f"{m} plurality of 5 repeat MAPs official OCF {plur_s.mean():.2f}  minus MAP {(plur_s - map_s).mean():+.2f} +- {se(plur_s - map_s):.2f}  changed {(plur != best_idx).mean():.3f}  mean top votes {votes.mean():.2f}",
    flush=True,
)
print(
    f"{m} pixel vote of 5 repeat MAPs official OCF {pix_s.mean():.2f}  minus MAP {(pix_s - map_s).mean():+.2f} +- {se(pix_s - map_s):.2f}",
    flush=True,
)
bp = Path(f"/tmp/siclink262/pairtest_check_{m}_21_rcg.npz")
if bp.exists():
    assert np.array_equal(np.load(bp)["h"], h)
    gray = ocf(np.load(bp)["xx4"], truth, workers=2)
    tag = f"gray drawing {gray.mean():.2f}"
else:
    pos = {int(x): i for i, x in enumerate(held_all)}
    rows = np.array([pos[int(x)] for x in h])
    w0img = np.clip(np.rint(np.load(f"/tmp/siclink262/up_e/d_{m}_6_w0.npz")["held"][rows] * 255), 0, 255).astype("u1")
    gray = ocf(w0img, truth, workers=2)
    print(f"{m} x4 gray drawing missing; w0 gray {gray.mean():.2f}", flush=True)
    tag = f"w0 gray {gray.mean():.2f}"
for name, sc in (("mean-repeat MAP", mean_s), ("plurality", plur_s), ("pixel vote", pix_s), ("MAP", map_s)):
    dd = sc - gray
    print(f"{m} {name} minus {tag}: {dd.mean():+.2f} +- {se(dd):.2f}", flush=True)
np.savez(
    f"/tmp/siclink280/repvote_{m}.npz",
    h=h,
    map=map_s,
    mean=mean_s,
    plur=plur_s,
    pix=pix_s,
    votes=votes,
)
print("done", flush=True)
