"""EXP280: Task 4 crisp MBR on the check characters, official OCF.

Check characters, 5 repeats, own picture and near relatives (ink overlap > .5)
struck. The belief is the x4 belief of the December 29 bench (usual weight 1,
the other sets weight 4, pair pool weight 0, temperature 3.5).

Arms, all crisp 0/255 pictures:
- map: the most believed candidate
- mbr: among the 8 most believed candidates, the one with the best mean official
  OCF against 6 samples from the belief
The mice1 gray drawing of that bench is scored again as the paired baseline.
No gray picture is optimized.

usage: crispmbr.py mouse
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
K, S, TEMP, SEED = 256, 12, 3.5, 21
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

# packed candidates: base, then nk, dn, pr. The rcg pool of the bench has weight 0 under x4.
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
# x4: group 0 weight 1, groups 1..8 weight 4
LW = LW + np.log(np.where(GRP == 0, 1.0, 4.0)).astype("f4")
N = len(BT)
assert N == 1006829, N
del parts, bits0

H, noise = d["H"].astype("f8"), d["noise"].astype("f8")
Lw = np.linalg.cholesky(np.linalg.inv(H @ H.T + np.diag(noise**2 / 5))).astype("f4")
Y = Yraw @ Lw
P0 = d["P"].astype("f4") @ Lw

# predictions of the added pools, projected, kept as float16 to spare memory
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
            sl = src[x0 - lo : x1 - lo]
            out.append(sl.astype("f4", copy=False))
    if not out:
        raise RuntimeError((a, b))
    return out[0] if len(out) == 1 else np.concatenate(out, 0)


held_set = np.zeros(len(P0), bool)
held_set[held_all] = False
held_set[held_all] = True

ink = np.concatenate([np.unpackbits(BT[a : a + 65536], axis=1).sum(1) for a in range(0, N, 65536)]).astype("f4")
tb = np.unpackbits(truth_bits, axis=1).astype("f4")
tink = tb.sum(1)

# pass 1: logits, relatives, top K
logit_max = np.full(len(h), -1e9, "f4")
top_idx = np.full((len(h), K), -1, "i4")
top_log = np.full((len(h), K), -1e9, "f4")
rel_count = np.zeros(len(h), "i4")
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
    rel = iou > 0.5
    rel_count += rel.sum(1)
    logit[rel] = -1e9
    # update top K
    cat_log = np.concatenate([top_log, logit], 1)
    cat_idx = np.concatenate([top_idx, np.broadcast_to(np.arange(a, b), logit.shape)], 1)
    take = np.argpartition(-cat_log, K, axis=1)[:, :K]
    top_log = np.take_along_axis(cat_log, take, 1)
    top_idx = np.take_along_axis(cat_idx, take, 1)
    logit_max = np.maximum(logit_max, logit.max(1))
    if a % (CH * 8) == 0:
        print(f"{m} fit {b}/{N}", flush=True)

# order top K
ordr = np.argsort(-top_log, 1)
top_log = np.take_along_axis(top_log, ordr, 1)
top_idx = np.take_along_axis(top_idx, ordr, 1)

# pass 2: softmax mass
Z = np.zeros(len(h), "f8")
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
    Z += np.exp(logit - logit_max[:, None]).sum(1)
mass8 = np.exp(top_log - logit_max[:, None]).sum(1) / Z
print(f"{m} candidates {N}  relatives struck mean {rel_count.mean():.1f}  belief mass in top {K}: median {np.median(mass8):.3f}", flush=True)

# pass 3: samples from the full belief
rng_s = np.random.default_rng(SEED + 7)
u = rng_s.random((len(h), S)) * Z[:, None]
sample = np.full((len(h), S), -1, "i4")
seen = np.zeros(len(h), "f8")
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
    cdf = np.cumsum(np.exp(logit - logit_max[:, None]), 1) + seen[:, None]
    for s in range(S):
        need = sample[:, s] < 0
        if not need.any():
            continue
        hit = need & (u[:, s] <= cdf[:, -1])
        if hit.any():
            # first position where cdf >= u
            j = (cdf[hit] >= u[hit, s][:, None]).argmax(1)
            sample[hit, s] = a + j
    seen = cdf[:, -1]
if (sample < 0).any():
    # a draw that landed on the last floating edge takes the last candidate with mass
    sample[sample < 0] = top_idx[sample < 0, 0]
    print(f"{m} sample fallback {int((sample < 0).sum())}", flush=True)


def pic(ix):
    return np.unpackbits(BT[ix], axis=1).reshape(len(ix), 64, 64).astype("u1") * np.uint8(255)


map_img = pic(top_idx[:, 0])
map_s = ocf(map_img, truth, workers=2)
print(f"{m} MAP crisp official OCF {map_s.mean():.2f}", flush=True)

# MBR expectation: full-alignment score of the drawing bench, on crisp pictures only.
# Checked against official OCF on 128 binary pairs: corr 0.999, mean abs difference 0.28.
# The reported scores below are official OCF.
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
b_ = src.index("shifted = targets")
c_ = src.index("def score(q, tg")
e_ = src.index("def several(")
g = dict(globals())
exec(
    src[a_:c_].replace("int(arg.get('fresh', 20))", "FRESH").replace("int(arg.get('full', 0))", "FULL") + src[c_:e_],
    g,
)
targets, score = g["targets"], g["score"]

exp = np.zeros((len(h), K), "f4")
samp_img = pic(sample.reshape(-1)).reshape(len(h), S, 64, 64).astype("f4") / 255.0
for i in range(len(h)):
    y = torch.as_tensor(samp_img[i][None], device=dev)
    cands = pic(top_idx[i]).astype("f4") / 255.0
    row = []
    for a0 in range(0, K, 16):
        q = torch.as_tensor(cands[a0 : a0 + 16], device=dev)
        yy = y.expand(len(q), -1, -1, -1)
        with torch.no_grad():
            row.append(score(q, targets(q, yy)).mean(1).detach().cpu().numpy())
    exp[i] = np.concatenate(row)
    if i % 40 == 0:
        print(f"{m} MBR shape {i}/{len(h)}", flush=True)
pick = exp.argmax(1)
mbr_img = pic(top_idx[np.arange(len(h)), pick])
mbr_s = ocf(mbr_img, truth, workers=2)
dmap = mbr_s - map_s
print(
    f"{m} MBR crisp official OCF {mbr_s.mean():.2f}  vs MAP {dmap.mean():+.2f} +- {dmap.std(ddof=1) / len(dmap) ** 0.5:.2f}  changed {(pick != 0).mean():.3f}",
    flush=True,
)

base_path = Path(f"/tmp/siclink262/pairtest_check_{m}_21_rcg.npz")
if base_path.exists():
    draw = np.load(base_path)["xx4"]
    assert np.array_equal(np.load(base_path)["h"], h)
    gray = ocf(draw, truth, workers=2)
    hard = ocf(np.where(draw >= 128, 255, 0).astype("u1"), truth, workers=2)
    for name, sc in (("MBR", mbr_s), ("MAP", map_s)):
        dd = sc - gray
        print(
            f"{m} {name} minus gray drawing {gray.mean():.2f}: {dd.mean():+.2f} +- {dd.std(ddof=1) / len(dd) ** 0.5:.2f}",
            flush=True,
        )
    print(f"{m} gray drawing cut128 {hard.mean():.2f}", flush=True)
else:
    print(f"{m} gray drawing baseline missing", flush=True)

np.savez(
    f"/tmp/siclink280/crispmbr_{m}.npz",
    h=h,
    map=map_s,
    mbr=mbr_s,
    pick=pick,
    mass8=mass8,
)
print("done", flush=True)
