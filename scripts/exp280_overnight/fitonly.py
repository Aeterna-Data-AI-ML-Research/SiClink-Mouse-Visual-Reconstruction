"""EXP280: crisp MAP from response fit alone, without the family prior.

Same bench as crispmbr.py. Rule, fixed before scoring: strike the held
pictures and near relatives, then pick the candidate with the highest
whitened fit of the stored 5-repeat response. Family weights and the x4
practice-set weight are not used. Official OCF after the pick.

usage: fitonly.py mouse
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
tb = (truth >= 128).reshape(len(h), -1).astype("f4")
tink = tb.sum(1)

map_log = np.full(len(h), -1e9, "f4")
map_idx = np.full(len(h), -1, "i4")
fit_best = np.full(len(h), -1e9, "f4")
fit_idx = np.full(len(h), -1, "i4")
CH = 16384
for a in range(0, N, CH):
    b = min(N, a + CH)
    P = pred_chunk(a, b)
    fit = Y @ P.T - 0.5 * (P * P).sum(1)
    logit = fit / TEMP + LW[a:b]
    if a < len(P0):
        local_held = held_set[a : min(b, len(P0))]
        logit[:, : len(local_held)][:, local_held] = -1e9
        fit[:, : len(local_held)][:, local_held] = -1e9
    pics = np.unpackbits(BT[a:b], axis=1).astype("f4")
    inter = tb @ pics.T
    iou = inter / (tink[:, None] + ink[a:b] - inter + 1e-9)
    strike = iou > 0.5
    logit[strike] = -1e9
    fit[strike] = -1e9
    j = logit.argmax(1)
    better = logit[np.arange(len(h)), j] > map_log
    map_log[better] = logit[np.arange(len(h)), j][better]
    map_idx[better] = a + j[better]
    j = fit.argmax(1)
    better = fit[np.arange(len(h)), j] > fit_best
    fit_best[better] = fit[np.arange(len(h)), j][better]
    fit_idx[better] = a + j[better]
    if a % (CH * 8) == 0:
        print(f"{m} fit {b}/{N}", flush=True)


def pic(ix):
    return np.unpackbits(BT[ix], axis=1).reshape(len(ix), 64, 64).astype("u1") * np.uint8(255)


def se(a):
    return float(a.std(ddof=1) / len(a) ** 0.5)


map_s = ocf(pic(map_idx), truth, workers=2)
fit_s = ocf(pic(fit_idx), truth, workers=2)
print(f"{m} MAP official OCF {map_s.mean():.2f}", flush=True)
print(
    f"{m} fit-only MAP official OCF {fit_s.mean():.2f}  minus MAP {(fit_s - map_s).mean():+.2f} +- {se(fit_s - map_s):.2f}  changed {(fit_idx != map_idx).mean():.3f}",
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
for name, sc in (("fit-only MAP", fit_s), ("MAP", map_s)):
    dd = sc - gray
    print(f"{m} {name} minus {tag}: {dd.mean():+.2f} +- {se(dd):.2f}", flush=True)
np.savez(f"/tmp/siclink280/fitonly_{m}.npz", h=h, map=map_s, fit=fit_s)
print("done", flush=True)
