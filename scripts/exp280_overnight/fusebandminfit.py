"""EXP280: pick the fused band candidate with the higher worst-mouse fit, then gate.

Same bench as fusemap.py. Candidate lists come from the saved fused
temperature-3.5 scan. The band is fused logit within 1.5 nats of MAP,
at most 128 candidates.

Rule, fixed before scoring:
- for each candidate, take the smaller of the two mice's whitened fits
- pick the candidate with the highest such score
- emit that picture only when both mice fit it strictly better than the
  stored mice1 drawing; otherwise keep the drawing

The drawing is not re-optimized. Official OCF after the pick and the gate.

usage: fusebandminfit.py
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
SEED, BAND, CAP = 21, 1.5, 128
MICE = ("mice1", "mice2")
ADD = (("poolnk", "nk", 2), ("pooldn", "dn", 3), ("poolpr", "pr", 4))

bits0 = np.load(U / "b_img.npz")["bits"]
held_all = np.load(U / "b_mice1.npz")["held"]
assert np.array_equal(held_all, np.load(U / "b_mice2.npz")["held"])
rng = np.random.default_rng(SEED)
order = rng.permutation(len(held_all))[:343]
h = held_all[order]
truth = np.unpackbits(bits0[h], axis=1).reshape(-1, 64, 64).astype("u1") * np.uint8(255)

parts = [bits0]
for fname, tag, g0 in ADD:
    img = np.load(D / f"{fname}.npz")["images"][2748:]
    parts.append(np.packbits((img >= 128).reshape(len(img), -1), axis=1))
    del img
BT = np.concatenate(parts)
assert len(BT) == 1006829, len(BT)
del parts

saved = np.load("/tmp/siclink280/fusebandmice1pick.npz")
assert np.array_equal(saved["h"], h)
top_idx, top_log = saved["top_idx"], saved["top_log"]
bp = Path("/tmp/siclink262/pairtest_check_mice1_21_rcg.npz")
assert np.array_equal(np.load(bp)["h"], h)
draw_img = np.load(bp)["xx4"]


def pic(ix):
    return np.unpackbits(BT[ix], axis=1).reshape(len(ix), 64, 64).astype("u1") * np.uint8(255)


def load_preds(m, Lw):
    d = np.load(U / f"b_{m}.npz")
    lin = np.load(U / f"lin_{m}.npz")
    P0 = d["P"].astype("f4") @ Lw
    extra = []
    for fname, tag, _ in ADD:
        pred = np.load(D / f"e_{m}_6_{tag}.npz")["pred"][2748:].astype("f4")
        extra.append(((pred @ lin["lin"] + lin["off"]) @ Lw).astype("f2"))
        del pred
    return [P0, *extra]


def pred_rows(srcs, ix):
    out = np.empty((len(ix), srcs[0].shape[1]), "f4")
    cuts = [0]
    n = 0
    for s in srcs:
        n += len(s)
        cuts.append(n)
    for lo, hi, src in zip(cuts[:-1], cuts[1:], srcs):
        sel = (ix >= lo) & (ix < hi)
        if sel.any():
            out[sel] = src[ix[sel] - lo].astype("f4", copy=False)
    return out


mouse = {}
for m in MICE:
    d = np.load(U / f"b_{m}.npz")
    lin = np.load(U / f"lin_{m}.npz")
    H, noise = d["H"].astype("f8"), d["noise"].astype("f8")
    Lw = np.linalg.cholesky(np.linalg.inv(H @ H.T + np.diag(noise**2 / 5))).astype("f4")
    Y = d["one"][order].astype("f4") @ Lw
    gate = np.load(D / f"e_{m}_6_e280gate.npz")["pred"][2748:3091].astype("f4")
    gate = ((gate @ lin["lin"] + lin["off"]) @ Lw).astype("f4")
    mouse[m] = (Y, load_preds(m, Lw), gate)
    print(f"loaded {m}", flush=True)

pick = np.zeros(len(h), "i4")
band_n = np.zeros(len(h), "i4")
pick_fit = {m: np.empty(len(h), "f8") for m in MICE}
draw_fit = {}
for m in MICE:
    Y, srcs, gate = mouse[m]
    draw_fit[m] = (gate * Y).sum(1) - 0.5 * (gate * gate).sum(1)

for i in range(len(h)):
    n = int(min(CAP, np.sum(top_log[i] >= top_log[i, 0] - BAND)))
    n = max(n, 1)
    band_n[i] = n
    fits = []
    for m in MICE:
        Y, srcs, gate = mouse[m]
        P = pred_rows(srcs, top_idx[i, :n])
        fits.append((P * Y[i]).sum(1) - 0.5 * (P * P).sum(1))
    score = np.minimum(fits[0], fits[1])
    pick[i] = int(score.argmax())
    for j, m in enumerate(MICE):
        pick_fit[m][i] = float(fits[j][pick[i]])
    if i % 50 == 0:
        print(f"min fit {i}/{len(h)} band {n}", flush=True)

gray = ocf(draw_img, truth, workers=2)
pick_img = pic(top_idx[np.arange(len(h)), pick])
pick_s = ocf(pick_img, truth, workers=2)
take = (pick_fit["mice1"] > draw_fit["mice1"]) & (pick_fit["mice2"] > draw_fit["mice2"])
out = draw_img.copy()
out[take] = pick_img[take]
gate_s = ocf(out, truth, workers=2)


def report(name, scores, switched):
    dlt = scores - gray
    se = float(dlt.std(ddof=1) / len(dlt) ** 0.5)
    wins = int((scores > gray).sum())
    losses = int((scores < gray).sum())
    ties = int(np.isclose(scores, gray).sum())
    nz = dlt[~np.isclose(dlt, 0)]
    wp = float(wilcoxon(nz, alternative="greater").pvalue) if len(nz) else 1.0
    sp = float(binomtest(wins, wins + losses, 0.5, alternative="greater").pvalue) if wins + losses else 1.0
    print(
        f"{name} official OCF {scores.mean():.2f}  minus drawing {dlt.mean():+.2f} +- {se:.2f}  z {dlt.mean() / se:.2f}  switched {switched:.3f}  beats drawing {(scores > gray).mean():.3f}  ties {ties}  Wilcoxon p {wp:.4f}  sign {wins}/{losses}/{ties}  sign p {sp:.4f}",
        flush=True,
    )


print(f"mice1 gray drawing official OCF {gray.mean():.2f}", flush=True)
print(f"band size median {np.median(band_n):.0f}  min-fit pick equals MAP {(pick == 0).mean():.3f}", flush=True)
report("worst-mouse fit pick", pick_s, float((pick != 0).mean()))
report("worst-mouse fit pick gate", gate_s, float(take.mean()))
np.savez(
    "/tmp/siclink280/fusebandminfit.npz",
    h=h,
    gray=gray,
    pick_s=pick_s,
    gate=gate_s,
    take=take,
    pick=pick,
    band_n=band_n,
)
print("done", flush=True)
