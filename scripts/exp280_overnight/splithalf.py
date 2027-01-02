"""EXP280: split-half rerank of near-MAP crisp candidates.

Same bench as crispmbr.py: 343 check characters, own picture and near
relatives struck, x4 belief from the stored 5-repeat response.

Rule, fixed before the official scores:
- keep candidates whose belief logit is within 1.5 nats of the MAP candidate
- score each by the fit to repeat half A (repeats 0,1,2) and half B (repeats 3,4)
- pick the candidate with the larger minimum of those two fits
- if the band is empty, keep MAP

The half responses are the recording-6 repeats, projected with the same linear
map as the belief. Official OCF is scored only after the pick.

usage: splithalf.py mouse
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
K, TEMP, SEED, BAND = 256, 3.5, 21, 1.5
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
truth_bits = bits0[h]
truth = np.unpackbits(truth_bits, axis=1).reshape(-1, 64, 64).astype("u1") * np.uint8(255)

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
del parts, bits0

H, noise = d["H"].astype("f8"), d["noise"].astype("f8")
Lw5 = np.linalg.cholesky(np.linalg.inv(H @ H.T + np.diag(noise**2 / 5))).astype("f4")
Y = Yraw @ Lw5
P0 = d["P"].astype("f4")
extra_pred = []
for fname, tag, _ in ADD:
    pred = np.load(D / f"e_{m}_6_{tag}.npz")["pred"][2748:].astype("f4")
    extra_pred.append(pred @ lin["lin"] + lin["off"])
    del pred
extra = [(p @ Lw5).astype("f2") for p in extra_pred]
P0w = (P0 @ Lw5).astype("f4")


def pred_chunk(a, b, bank):
    out = []
    cuts = [0, len(bank[0])]
    n = len(bank[0])
    for e in bank[1:]:
        n += len(e)
        cuts.append(n)
    for lo, hi, src in zip(cuts[:-1], cuts[1:], bank):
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

top_idx = np.full((len(h), K), -1, "i4")
top_log = np.full((len(h), K), -1e9, "f4")
CH = 16384
bank_w = [P0w, *extra]
for a in range(0, N, CH):
    b = min(N, a + CH)
    P = pred_chunk(a, b, bank_w)
    fit = Y @ P.T - 0.5 * (P * P).sum(1)
    logit = fit / TEMP + LW[a:b]
    if a < len(P0):
        local_held = held_set[a : min(b, len(P0))]
        logit[:, : len(local_held)][:, local_held] = -1e9
    pics = np.unpackbits(BT[a:b], axis=1).astype("f4")
    inter = tb @ pics.T
    iou = inter / (tink[:, None] + ink[a:b] - inter + 1e-9)
    logit[iou > 0.5] = -1e9
    cat_log = np.concatenate([top_log, logit], 1)
    cat_idx = np.concatenate([top_idx, np.broadcast_to(np.arange(a, b), logit.shape)], 1)
    take = np.argpartition(-cat_log, K, axis=1)[:, :K]
    top_log = np.take_along_axis(cat_log, take, 1)
    top_idx = np.take_along_axis(cat_idx, take, 1)
    if a % (CH * 8) == 0:
        print(f"{m} fit {b}/{N}", flush=True)

ordr = np.argsort(-top_log, 1)
top_idx = np.take_along_axis(top_idx, ordr, 1)
top_log = np.take_along_axis(top_log, ordr, 1)
band_n = (top_log >= top_log[:, :1] - BAND).sum(1)
print(f"{m} band {BAND} nats: median {np.median(band_n):.0f} mean {band_n.mean():.1f}", flush=True)

# half responses from the raw repeats, same projection as the candidate predictions
raw = np.load(U / f"f_{m}_6.npz")["tr"][h].astype("f4")
assert raw.shape[1] == 5
half = {
    "A": raw[:, :3].mean(1) @ lin["lin"] + lin["off"],
    "B": raw[:, 3:].mean(1) @ lin["lin"] + lin["off"],
}
rep_n = {"A": 3, "B": 2}
Lw = {
    name: np.linalg.cholesky(np.linalg.inv(H @ H.T + np.diag(noise**2 / rep_n[name]))).astype("f4")
    for name in half
}
Yh = {name: half[name] @ Lw[name] for name in half}

# unwhitened predictions, gathered per candidate index
Praw = [P0, *extra_pred]


def pred_rows(ix):
    out = np.empty((len(ix), P0.shape[1]), "f4")
    cuts = [0, len(Praw[0])]
    n = len(Praw[0])
    for e in Praw[1:]:
        n += len(e)
        cuts.append(n)
    for lo, hi, src in zip(cuts[:-1], cuts[1:], Praw):
        sel = (ix >= lo) & (ix < hi)
        if sel.any():
            out[sel] = src[ix[sel] - lo]
    return out


pick = np.zeros(len(h), "i4")
for i in range(len(h)):
    n = int(band_n[i])
    ix = top_idx[i, :n]
    Praw_i = pred_rows(ix)
    fits = []
    for name in ("A", "B"):
        Pw = Praw_i @ Lw[name]
        y = Yh[name][i]
        fits.append(Pw @ y - 0.5 * (Pw * Pw).sum(1))
    score = np.minimum(fits[0], fits[1])
    pick[i] = int(score.argmax())
    if i % 50 == 0:
        print(f"{m} split {i}/{len(h)}", flush=True)


def pic(ix):
    return np.unpackbits(BT[ix], axis=1).reshape(len(ix), 64, 64).astype("u1") * np.uint8(255)


def se(a):
    return float(a.std(ddof=1) / len(a) ** 0.5)


map_s = ocf(pic(top_idx[:, 0]), truth, workers=2)
spl_s = ocf(pic(top_idx[np.arange(len(h)), pick]), truth, workers=2)
print(f"{m} MAP official OCF {map_s.mean():.2f}", flush=True)
print(
    f"{m} split-half official OCF {spl_s.mean():.2f}  minus MAP {(spl_s - map_s).mean():+.2f} +- {se(spl_s - map_s):.2f}  changed {(pick != 0).mean():.3f}",
    flush=True,
)
bp = Path(f"/tmp/siclink262/pairtest_check_{m}_21_rcg.npz")
if bp.exists():
    assert np.array_equal(np.load(bp)["h"], h)
    gray = ocf(np.load(bp)["xx4"], truth, workers=2)
    dd = spl_s - gray
    print(f"{m} split-half minus gray drawing {gray.mean():.2f}: {dd.mean():+.2f} +- {se(dd):.2f}", flush=True)
    dd = map_s - gray
    print(f"{m} MAP minus gray drawing {gray.mean():.2f}: {dd.mean():+.2f} +- {se(dd):.2f}", flush=True)
else:
    print(f"{m} gray drawing baseline missing", flush=True)

np.savez(f"/tmp/siclink280/splithalf_{m}.npz", h=h, map=map_s, split=spl_s, pick=pick, band_n=band_n)
print("done", flush=True)
