"""EXP280: how much of the Task 4 check-character belief sits in the first K candidates.

Same belief as crispmbr.py. No OCF.

usage: massk.py mouse
"""
import sys
from pathlib import Path

import numpy as np

m = sys.argv[1]
U = Path("/tmp/siclink262/up_bd")
D = Path("/tmp/siclink260")
TEMP, SEED = 3.5, 21
BASE_FAMS = ("known", "font", "halves", "strokes", "rare", "24 families")
ADD = (("poolnk", "nk", 2), ("pooldn", "dn", 3), ("poolpr", "pr", 4))
KS = (8, 16, 32, 64, 128, 256)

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

parts = [bits0]
groups = [np.where(np.isin(lab, [fam.index(f) for f in BASE_FAMS if f in fam]), 0, 1).astype("i1")]
logw = [np.where(groups[0] == 0, np.log(np.clip(w0, 1e-300, None)), 0.0)]
for fname, tag, g0 in ADD:
    img = np.load(D / f"{fname}.npz")["images"][2748:]
    code = np.load(D / f"{fname}.npz")["code"][2748:]
    parts.append(np.packbits((img >= 128).reshape(len(img), -1), axis=1))
    if tag == "pr":
        cut = np.array([1, 17, 56, 80, 115, 150])
        groups.append((4 + np.searchsorted(cut, code, side="right") - 1).astype("i1"))
    else:
        groups.append(np.full(len(img), g0, "i1"))
    logw.append(np.zeros(len(img)))
    del img
BT = np.concatenate(parts)
GRP = np.concatenate(groups)
LW = np.concatenate(logw).astype("f4") + np.log(np.where(np.concatenate(groups) == 0, 1.0, 4.0)).astype("f4")
N = len(BT)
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
    out, cuts, n = [], [0, len(P0)], len(P0)
    for e in extra:
        n += len(e)
        cuts.append(n)
    for lo, hi, src in zip(cuts[:-1], cuts[1:], [P0, *extra]):
        x0, x1 = max(a, lo), min(b, hi)
        if x0 < x1:
            out.append(src[x0 - lo : x1 - lo].astype("f4", copy=False))
    return out[0] if len(out) == 1 else np.concatenate(out, 0)


held_set = np.zeros(len(P0), bool)
held_set[held_all] = True
ink = np.concatenate([np.unpackbits(BT[a : a + 65536], axis=1).sum(1) for a in range(0, N, 65536)]).astype("f4")
tb = np.unpackbits(truth_bits, axis=1).astype("f4")
tink = tb.sum(1)
KMAX = max(KS)
logit_max = np.full(len(h), -1e9, "f4")
top_log = np.full((len(h), KMAX), -1e9, "f4")
CH = 16384
for a in range(0, N, CH):
    b = min(N, a + CH)
    P = pred_chunk(a, b)
    logit = (Y @ P.T - 0.5 * (P * P).sum(1)) / TEMP + LW[a:b]
    if a < len(P0):
        local = held_set[a : min(b, len(P0))]
        logit[:, : len(local)][:, local] = -1e9
    pics = np.unpackbits(BT[a:b], axis=1).astype("f4")
    inter = tb @ pics.T
    iou = inter / (tink[:, None] + ink[a:b] - inter + 1e-9)
    logit[iou > 0.5] = -1e9
    cat = np.concatenate([top_log, logit], 1)
    take = np.argpartition(-cat, KMAX, axis=1)[:, :KMAX]
    top_log = np.take_along_axis(cat, take, 1)
    logit_max = np.maximum(logit_max, logit.max(1))
Z = np.zeros(len(h), "f8")
for a in range(0, N, CH):
    b = min(N, a + CH)
    P = pred_chunk(a, b)
    logit = (Y @ P.T - 0.5 * (P * P).sum(1)) / TEMP + LW[a:b]
    if a < len(P0):
        local = held_set[a : min(b, len(P0))]
        logit[:, : len(local)][:, local] = -1e9
    pics = np.unpackbits(BT[a:b], axis=1).astype("f4")
    inter = tb @ pics.T
    iou = inter / (tink[:, None] + ink[a:b] - inter + 1e-9)
    logit[iou > 0.5] = -1e9
    Z += np.exp(logit - logit_max[:, None]).sum(1)
top_log.sort(1)
top_log = top_log[:, ::-1]
print(f"{m} candidates {N}")
for k in KS:
    mass = np.exp(top_log[:, :k] - logit_max[:, None]).sum(1) / Z
    print(f"  top {k:3d}: median mass {np.median(mass):.3f}  p10 {np.quantile(mass, 0.1):.3f}  p90 {np.quantile(mass, 0.9):.3f}")
print("done")
