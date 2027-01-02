"""EXP280: fused band consensus with a 3.0 nat band, then the fused fit gate.

Same bench as fusemap.py. Fused logit is the sum of the two mice's
temperature-3.5 x4 logits.

Rule, fixed before scoring:
- candidates: fused logit within 3.0 nats of MAP, at most the 128 most believed
- references: 16 pictures drawn from that band, probability proportional to belief
- pick the candidate with the best mean full-alignment score against the
  references, skipping a reference that is the same candidate
- emit that picture only when its summed two-mouse whitened fit is strictly
  higher than the stored mice1 drawing; otherwise keep the drawing

The 1.5 nat band is the earlier rule. This check widens only the band.
The drawing is not re-optimized. Official OCF after the consensus and the gate.

usage: fuseband30.py
"""
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts/exp276_pairtrue"))
from ocfmp import ocf

U = Path("/tmp/siclink262/up_bd")
D = Path("/tmp/siclink260")
K, TEMP, SEED, BAND, CAP, S = 256, 3.5, 21, 3.0, 128, 16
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
    gate = np.load(D / f"e_{m}_6_e280gate.npz")["pred"][2748:3091].astype("f4")
    gate = ((gate @ lin["lin"] + lin["off"]) @ Lw).astype("f4")
    return Y, P0, extra, gate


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
    fused = np.zeros((len(h), b - a), "f4")
    for m in MICE:
        Y, P0, extra, gate = mouse[m]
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
top_log = np.take_along_axis(top_log, ordr, 1)


def pic(ix):
    return np.unpackbits(BT[ix], axis=1).reshape(len(ix), 64, 64).astype("u1") * np.uint8(255)


def se(a):
    return float(a.std(ddof=1) / len(a) ** 0.5)


import torch
from torch.nn import functional as F

sys.path.insert(0, str(R / "scripts/exp260_task4"))
import ocfdiff
from ocfdiff import PAD, SH, fields, filt, unit

dev = "mps" if torch.backends.mps.is_available() else "cpu"
arg = {}
src = (R / "scripts/exp260_task4/mbr.py").read_text()
FULL, FRESH = 1, 10
a_ = src.index("L_ = 64 + 2 * PAD")
c_ = src.index("def score(q, tg")
e_ = src.index("def several(")
g = dict(globals())
g["arg"] = {}
exec(
    src[a_:c_]
    .replace("int(arg.get('fresh', 20))", "FRESH")
    .replace("int(arg.get('full', 0))", "FULL")
    .replace("part=int(arg.get('part', 256))", "part=256")
    + src[c_:e_],
    g,
)
targets, score = g["targets"], g["score"]

rng_s = np.random.default_rng(SEED + 11)
pick = np.zeros(len(h), "i4")
band_n = np.zeros(len(h), "i4")
for i in range(len(h)):
    n = int(min(CAP, np.sum(top_log[i] >= top_log[i, 0] - BAND)))
    n = max(n, 1)
    band_n[i] = n
    logits = top_log[i, :n].astype("f8")
    p = np.exp(logits - logits.max())
    p = p / p.sum()
    ref_local = rng_s.choice(n, size=S, replace=True, p=p)
    refs = pic(top_idx[i, ref_local]).astype("f4") / 255.0
    cands = pic(top_idx[i, :n]).astype("f4") / 255.0
    y = torch.as_tensor(refs[None], device=dev)
    row = []
    for a0 in range(0, n, 16):
        q = torch.as_tensor(cands[a0 : a0 + 16], device=dev)
        yy = y.expand(len(q), -1, -1, -1)
        with torch.no_grad():
            sc = score(q, targets(q, yy)).detach().cpu().numpy()
        row.append(sc)
    mat = np.concatenate(row, 0)
    for s in range(S):
        same = top_idx[i, :n] == top_idx[i, ref_local[s]]
        mat[same, s] = np.nan
    mean = np.nanmean(mat, 1)
    mean[~np.isfinite(mean)] = -1e9
    pick[i] = int(mean.argmax())
    if i % 20 == 0:
        print(f"fused band MBR {i}/{len(h)} band {n}", flush=True)

print(f"band size median {np.median(band_n):.0f} mean {band_n.mean():.1f}", flush=True)
map_s = ocf(pic(top_idx[:, 0]), truth, workers=2)
mbr_s = ocf(pic(top_idx[np.arange(len(h)), pick]), truth, workers=2)
bp = Path("/tmp/siclink262/pairtest_check_mice1_21_rcg.npz")
assert np.array_equal(np.load(bp)["h"], h)
gray = ocf(np.load(bp)["xx4"], truth, workers=2)
print(f"mice1 gray drawing official OCF {gray.mean():.2f}", flush=True)
print(f"fused MAP official OCF {map_s.mean():.2f}  minus drawing {(map_s - gray).mean():+.2f} +- {se(map_s - gray):.2f}", flush=True)
print(
    f"fused band MBR official OCF {mbr_s.mean():.2f}  minus MAP {(mbr_s - map_s).mean():+.2f} +- {se(mbr_s - map_s):.2f}  minus drawing {(mbr_s - gray).mean():+.2f} +- {se(mbr_s - gray):.2f}  changed {(pick != 0).mean():.3f}  beats drawing {(mbr_s > gray).mean():.3f}",
    flush=True,
)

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


fit_gap = {}
chosen = top_idx[np.arange(len(h)), pick]
for m in MICE:
    Y, P0, extra, gate = mouse[m]
    Pf = pred_rows(P0, extra, chosen)
    band_fit = (Pf * Y).sum(1) - 0.5 * (Pf * Pf).sum(1)
    draw_fit = (gate * Y).sum(1) - 0.5 * (gate * gate).sum(1)
    fit_gap[m] = band_fit - draw_fit

take = (fit_gap["mice1"] + fit_gap["mice2"]) > 0
band_img = pic(chosen)
draw_img = np.load(bp)["xx4"]
out = draw_img.copy()
out[take] = band_img[take]
out_s = ocf(out, truth, workers=2)
dlt = out_s - gray
wins = int((out_s > gray).sum())
losses = int((out_s < gray).sum())
ties = int(np.isclose(out_s, gray).sum())
print(f"fused fit gap mean {(fit_gap['mice1'] + fit_gap['mice2']).mean():+.2f}", flush=True)
print(
    f"3.0 nat band fit gate official OCF {out_s.mean():.2f}  minus drawing {dlt.mean():+.2f} +- {se(dlt):.2f}  switched {take.mean():.3f}  beats drawing {(out_s > gray).mean():.3f}  ties {ties}  wins {wins}  losses {losses}",
    flush=True,
)
np.savez(
    "/tmp/siclink280/fuseband30.npz",
    h=h,
    map=map_s,
    mbr=mbr_s,
    gate=out_s,
    gray=gray,
    take=take,
    pick=pick,
    top_idx=top_idx,
    top_log=top_log,
    band_n=band_n,
    band_img=band_img,
    gap1=fit_gap["mice1"],
    gap2=fit_gap["mice2"],
)
print("done", flush=True)
