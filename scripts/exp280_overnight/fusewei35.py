"""EXP280: weighted two-mouse MAP at temperature 3.5.

Same bench as fusemap.py. Equal-weight fused MAP at temperature 3.5
scored 31.52. The same two weights at temperature 1.0 both lost to the
mice1 drawing. Temperature 3.5 is the belief used by the band checks.

Rules, fixed before scoring, both at temperature 3.5:
- mice1 weight 2, mice2 weight 1
- mice1 weight 1, mice2 weight 2
Strike held pictures and near relatives, take each MAP. Official OCF
against the mice1 drawing and the mice2 x4 drawing.

A gain against the mice2 drawing is not a mice1 KEEP.

usage: fusewei35.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts/exp276_pairtrue"))
from ocfmp import ocf

U = Path("/tmp/siclink262/up_bd")
D = Path("/tmp/siclink260")
TEMP, SEED = 3.5, 21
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

best = {name: np.full(len(h), -1e9, "f4") for name in ("m1x2", "m2x2")}
pick = {name: np.full(len(h), -1, "i4") for name in ("m1x2", "m2x2")}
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
    logits = {}
    for m in MICE:
        Y, P0, extra = mouse[m]
        P = pred_chunk(P0, extra, a, b)
        fit = Y @ P.T - 0.5 * (P * P).sum(1)
        logits[m] = fit / TEMP + LW[a:b]
    weighted = {
        "m1x2": 2.0 * logits["mice1"] + logits["mice2"],
        "m2x2": logits["mice1"] + 2.0 * logits["mice2"],
    }
    for name, logit in weighted.items():
        logit[strike] = -1e9
        j = logit.argmax(1)
        better = logit[np.arange(len(h)), j] > best[name]
        best[name][better] = logit[np.arange(len(h)), j][better]
        pick[name][better] = a + j[better]
    if a % (CH * 8) == 0:
        print(f"fit {b}/{N}", flush=True)

assert (pick["m1x2"] >= 0).all() and (pick["m2x2"] >= 0).all()
gray1 = ocf(np.load("/tmp/siclink262/pairtest_check_mice1_21_rcg.npz")["xx4"], truth, workers=2)
gray2 = np.load("/tmp/siclink280/mice2bandgate.npz")["gray"]
assert abs(float(gray1.mean()) - 32.81197916917345) < 1e-4
assert abs(float(gray2.mean()) - 24.591375536760633) < 1e-6


def report(name, scores, base):
    dlt = scores - base
    se = float(dlt.std(ddof=1) / len(dlt) ** 0.5)
    wins = int((scores > base).sum())
    losses = int((scores < base).sum())
    ties = int(np.isclose(scores, base).sum())
    nz = dlt[~np.isclose(dlt, 0)]
    wp = float(wilcoxon(nz, alternative="greater").pvalue) if len(nz) else 1.0
    sp = float(binomtest(wins, wins + losses, 0.5, alternative="greater").pvalue) if wins + losses else 1.0
    keep = wp < 0.05 and sp < 0.05 and losses <= wins
    print(
        f"{name} official OCF {scores.mean():.2f}  delta {dlt.mean():+.2f} +- {se:.2f}  z {dlt.mean() / se:.2f}  win/loss/tie {wins}/{losses}/{ties}  Wilcoxon p {wp:.4f}  sign p {sp:.4f}  {'KEEP' if keep else 'KILL'}",
        flush=True,
    )


scores = {}
for name in ("m1x2", "m2x2"):
    img = np.unpackbits(BT[pick[name]], axis=1).reshape(len(h), 64, 64).astype("u1") * np.uint8(255)
    scores[name] = ocf(img, truth, workers=2)
    report(f"{name} vs mice1 drawing", scores[name], gray1)
    report(f"{name} vs mice2 drawing", scores[name], gray2)
np.savez(
    "/tmp/siclink280/fusewei35.npz",
    h=h,
    m1x2=scores["m1x2"],
    m2x2=scores["m2x2"],
    pick1=pick["m1x2"],
    pick2=pick["m2x2"],
    gray1=gray1,
    gray2=gray2,
)
print("done", flush=True)
