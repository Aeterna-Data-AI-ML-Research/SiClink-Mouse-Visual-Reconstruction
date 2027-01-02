"""EXP280: keep the mice1 gray drawing unless the repeat-correlation pick fits better.

Same bench as fusemap.py. The crisp picture is the fused temperature-3.5
repeat-correlation pick from fuserep.py.

Rule, fixed before scoring:
- drawing fit: summed two-mouse whitened fit of the stored mice1 drawing
- pick fit: the same summed fit of the repeat-correlation picture
- emit the crisp picture only when its fit is strictly higher; otherwise
  keep the drawing

Official OCF after the gate.

usage: fuserepgate.py
"""
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts/exp276_pairtrue"))
from ocfmp import ocf

U = Path("/tmp/siclink262/up_bd")
D = Path("/tmp/siclink260")
K, TEMP, SEED, BAND, CAP = 256, 3.5, 21, 1.5, 128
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


def unit(a):
    a = a - a.mean(-1, keepdims=True)
    n = np.linalg.norm(a, axis=-1, keepdims=True) + 1e-9
    return a / n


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
        extra.append((pred @ lin["lin"] + lin["off"]).astype("f4"))
        del pred
    raw = np.load(U / f"f_{m}_6.npz")["tr"][h].astype("f4")
    assert raw.shape[1] == 5
    rep = (raw @ lin["lin"] + lin["off"]) @ Lw
    gate = np.load(D / f"e_{m}_6_e280gate.npz")["pred"][2748:3091].astype("f4")
    gate = ((gate @ lin["lin"] + lin["off"]) @ Lw).astype("f4")
    return {
        "Y": Y,
        "P0": P0,
        "extra": extra,
        "P0w": (P0 @ Lw).astype("f2"),
        "extra_w": [(e @ Lw).astype("f2") for e in extra],
        "Lw": Lw,
        "rep_u": unit(rep),
        "gate": gate,
    }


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
held_set = np.zeros(mouse["mice1"]["P0"].shape[0], bool)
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
    fused = np.zeros((len(h), b - a), "f4")
    for m in MICE:
        P = pred_chunk(mouse[m]["P0w"], mouse[m]["extra_w"], a, b)
        fit = mouse[m]["Y"] @ P.T - 0.5 * (P * P).sum(1)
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
top_log = np.take_along_axis(top_log, ordr, 1)


def pic(ix):
    return np.unpackbits(BT[ix], axis=1).reshape(len(ix), 64, 64).astype("u1") * np.uint8(255)


def se(a):
    return float(a.std(ddof=1) / len(a) ** 0.5)


def pred_rows(P0, extra, ix):
    out = np.empty((len(ix), P0.shape[1]), "f4")
    cuts = [0, len(P0)]
    n = len(P0)
    for e in extra:
        n += len(e)
        cuts.append(n)
    for lo, hi, src in zip(cuts[:-1], cuts[1:], [P0, *extra]):
        sel = (ix >= lo) & (ix < hi)
        if sel.any():
            out[sel] = src[ix[sel] - lo].astype("f4", copy=False)
    return out


pick = np.zeros(len(h), "i4")
band_n = np.zeros(len(h), "i4")
for i in range(len(h)):
    n = int(min(CAP, np.sum(top_log[i] >= top_log[i, 0] - BAND)))
    n = max(n, 1)
    band_n[i] = n
    score = np.zeros(n, "f8")
    for m in MICE:
        raw = pred_rows(mouse[m]["P0"], mouse[m]["extra"], top_idx[i, :n])
        Pw = unit(raw @ mouse[m]["Lw"])
        score = score + (Pw @ mouse[m]["rep_u"][i].T).mean(1)
    pick[i] = int(score.argmax())

print(f"band size median {np.median(band_n):.0f} mean {band_n.mean():.1f}", flush=True)
map_s = ocf(pic(top_idx[:, 0]), truth, workers=2)
cor_s = ocf(pic(top_idx[np.arange(len(h)), pick]), truth, workers=2)
bp = Path("/tmp/siclink262/pairtest_check_mice1_21_rcg.npz")
assert np.array_equal(np.load(bp)["h"], h)
gray = ocf(np.load(bp)["xx4"], truth, workers=2)
print(f"mice1 gray drawing official OCF {gray.mean():.2f}", flush=True)
print(f"fused MAP official OCF {map_s.mean():.2f}  minus drawing {(map_s - gray).mean():+.2f} +- {se(map_s - gray):.2f}", flush=True)
print(
    f"fused repeat correlation official OCF {cor_s.mean():.2f}  minus MAP {(cor_s - map_s).mean():+.2f} +- {se(cor_s - map_s):.2f}  minus drawing {(cor_s - gray).mean():+.2f} +- {se(cor_s - gray):.2f}  changed {(pick != 0).mean():.3f}  beats drawing {(cor_s > gray).mean():.3f}",
    flush=True,
)

pick_fit = np.zeros(len(h), "f8")
draw_fit = np.zeros(len(h), "f8")
chosen = top_idx[np.arange(len(h)), pick]
for m in MICE:
    raw = pred_rows(mouse[m]["P0"], mouse[m]["extra"], chosen)
    Pw = raw @ mouse[m]["Lw"]
    Y = mouse[m]["Y"]
    pick_fit += (Pw * Y).sum(1) - 0.5 * (Pw * Pw).sum(1)
    Pd = mouse[m]["gate"]
    draw_fit += (Pd * Y).sum(1) - 0.5 * (Pd * Pd).sum(1)

take = pick_fit > draw_fit
draw_img = np.load(bp)["xx4"]
out = draw_img.copy()
out[take] = pic(chosen)[take]
out_s = ocf(out, truth, workers=2)
print(f"fit of repeat pick minus fit of drawing: mean {(pick_fit - draw_fit).mean():+.2f}", flush=True)
print(
    f"repeat fit gate official OCF {out_s.mean():.2f}  minus drawing {(out_s - gray).mean():+.2f} +- {se(out_s - gray):.2f}  switched {take.mean():.3f}  beats drawing {(out_s > gray).mean():.3f}",
    flush=True,
)
np.savez("/tmp/siclink280/fuserepgate.npz", h=h, gate=out_s, rep=cor_s, gray=gray, take=take)
print("done", flush=True)
