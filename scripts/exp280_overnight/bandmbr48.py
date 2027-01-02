"""EXP280: same band consensus as bandmbr.py, with 48 references instead of 16.

Same bench as crispmbr.py. Rule, fixed before the official scores:
- candidates: belief logit within 1.5 nats of MAP, at most the 128 most believed
- references: 48 pictures drawn from that band, probability proportional to belief
- pick the candidate with the best mean full-alignment score against the
  references, skipping a reference that is the same candidate
- reported scores are official OCF

The alignment score chooses the picture. It is not the reported metric.

usage: bandmbr.py mouse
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
K, TEMP, SEED, BAND, CAP, S = 256, 3.5, 21, 1.5, 128, 48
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
Lw = np.linalg.cholesky(np.linalg.inv(H @ H.T + np.diag(noise**2 / 5))).astype("f4")
Y = Yraw @ Lw
P0 = d["P"].astype("f4") @ Lw
extra = []
for fname, tag, _ in ADD:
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

top_idx = np.full((len(h), K), -1, "i4")
top_log = np.full((len(h), K), -1e9, "f4")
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
exec(
    src[a_:c_].replace("int(arg.get('fresh', 20))", "FRESH").replace("int(arg.get('full', 0))", "FULL") + src[c_:e_],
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
    mat = np.concatenate(row, 0)  # (n, S)
    # drop a reference that is the same candidate
    for s in range(S):
        same = top_idx[i, :n] == top_idx[i, ref_local[s]]
        mat[same, s] = np.nan
    mean = np.nanmean(mat, 1)
    mean[~np.isfinite(mean)] = -1e9
    pick[i] = int(mean.argmax())
    if i % 20 == 0:
        print(f"{m} band MBR {i}/{len(h)} band {n}", flush=True)

print(f"{m} band size median {np.median(band_n):.0f} mean {band_n.mean():.1f}", flush=True)
map_s = ocf(pic(top_idx[:, 0]), truth, workers=2)
mbr_s = ocf(pic(top_idx[np.arange(len(h)), pick]), truth, workers=2)
print(f"{m} MAP official OCF {map_s.mean():.2f}", flush=True)
print(
    f"{m} band MBR official OCF {mbr_s.mean():.2f}  minus MAP {(mbr_s - map_s).mean():+.2f} +- {se(mbr_s - map_s):.2f}  changed {(pick != 0).mean():.3f}",
    flush=True,
)
bp = Path(f"/tmp/siclink262/pairtest_check_{m}_21_rcg.npz")
if bp.exists():
    assert np.array_equal(np.load(bp)["h"], h)
    gray = ocf(np.load(bp)["xx4"], truth, workers=2)
    print(f"{m} band MBR minus gray drawing {gray.mean():.2f}: {(mbr_s - gray).mean():+.2f} +- {se(mbr_s - gray):.2f}", flush=True)
    print(f"{m} MAP minus gray drawing {gray.mean():.2f}: {(map_s - gray).mean():+.2f} +- {se(map_s - gray):.2f}", flush=True)
else:
    pos = {int(x): i for i, x in enumerate(held_all)}
    rows = np.array([pos[int(x)] for x in h])
    w0img = np.clip(np.rint(np.load(f"/tmp/siclink262/up_e/d_{m}_6_w0.npz")["held"][rows] * 255), 0, 255).astype("u1")
    gray = ocf(w0img, truth, workers=2)
    print(f"{m} x4 gray drawing missing; w0 gray {gray.mean():.2f}", flush=True)
    print(f"{m} band MBR minus w0 gray: {(mbr_s - gray).mean():+.2f} +- {se(mbr_s - gray):.2f}", flush=True)
    print(f"{m} MAP minus w0 gray: {(map_s - gray).mean():+.2f} +- {se(map_s - gray):.2f}", flush=True)

np.savez(f"/tmp/siclink280/bandmbr48_{m}.npz", h=h, map=map_s, mbr=mbr_s, pick=pick, band_n=band_n)
print("done", flush=True)
