"""EXP280: fused temperature-3.5 MAP restricted to one unscored pool.

Same bench as fusedense.py. The dense pool already lost to the mice1
drawing. The new-kind pool and the pair pool have not been scored.

Rule, fixed before scoring:
- candidates: poolnk or poolpr pictures from index 2748 onward
- strike near relatives, ink overlap above 0.5
- fused logit is the sum of the two mice's fits, divided by 3.5
- the pool weight is the same constant on every picture in the pool
- emit the highest fused logit picture
- report official OCF against the mice1 drawing and the mice2 drawing

A gain against the mice2 drawing is not a mice1 KEEP.

usage: fusepool.py nk|pr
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
SEED, TEMP = 21, 3.5
MICE = ("mice1", "mice2")
POOL = {"nk": "poolnk", "pr": "poolpr"}

tag = sys.argv[1]
fname = POOL[tag]
bits0 = np.load(U / "b_img.npz")["bits"]
held_all = np.load(U / "b_mice1.npz")["held"]
assert np.array_equal(held_all, np.load(U / "b_mice2.npz")["held"])
rng = np.random.default_rng(SEED)
order = rng.permutation(len(held_all))[:343]
h = held_all[order]
truth = np.unpackbits(bits0[h], axis=1).reshape(-1, 64, 64).astype("u1") * np.uint8(255)
tb = (truth >= 128).reshape(len(h), -1)
tink = tb.sum(1)

img = np.load(D / f"{fname}.npz")["images"][2748:]
bits = np.packbits((img >= 128).reshape(len(img), -1), axis=1)
del img
print(f"{fname} pictures {len(bits)}", flush=True)


def load_white(m):
    d = np.load(U / f"b_{m}.npz")
    lin = np.load(U / f"lin_{m}.npz")
    H, noise = d["H"].astype("f8"), d["noise"].astype("f8")
    Lw = np.linalg.cholesky(np.linalg.inv(H @ H.T + np.diag(noise**2 / 5))).astype("f4")
    Y = d["one"][order].astype("f4") @ Lw
    pred = np.load(D / f"e_{m}_6_{tag}.npz")["pred"][2748:].astype("f4")
    assert len(pred) == len(bits), (len(pred), len(bits))
    P = ((pred @ lin["lin"] + lin["off"]) @ Lw).astype("f2")
    return Y, P


mice = {m: load_white(m) for m in MICE}

best = np.full(len(h), -1e9, "f4")
pick = np.full(len(h), -1, "i4")
CH = 16384
for a in range(0, len(bits), CH):
    b = min(len(bits), a + CH)
    pics = np.unpackbits(bits[a:b], axis=1).astype("f4")
    ink_n = pics.sum(1)
    inter = tb @ pics.T
    iou = inter / (tink[:, None] + ink_n - inter + 1e-9)
    fused = np.zeros((len(h), b - a), "f4")
    for m in MICE:
        Y, P = mice[m]
        Pc = P[a:b].astype("f4")
        fused += (Y @ Pc.T - 0.5 * (Pc * Pc).sum(1)) / TEMP
    fused[iou > 0.5] = -1e9
    local = fused.argmax(1)
    val = fused[np.arange(len(h)), local]
    take = val > best
    best[take] = val[take]
    pick[take] = a + local[take]
    if a % (CH * 8) == 0:
        print(f"{fname} fit {b}/{len(bits)}", flush=True)

assert (pick >= 0).all()
pic = np.unpackbits(bits[pick], axis=1).reshape(len(h), 64, 64).astype("u1") * np.uint8(255)
scores = ocf(pic, truth, workers=2)
gray1 = np.load("/tmp/siclink280/fuseusual.npz")["gray1"]
gray2 = np.load("/tmp/siclink280/fuseusual.npz")["gray2"]
assert abs(float(gray1.mean()) - 32.81197916917345) < 1e-4
assert abs(float(gray2.mean()) - 24.591375536760633) < 1e-6


def report(name, base):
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


report(f"{fname} fused MAP vs mice1 drawing", gray1)
report(f"{fname} fused MAP vs mice2 drawing", gray2)
np.savez(f"/tmp/siclink280/fusepool_{tag}.npz", h=h, scores=scores, pick=pick, gray1=gray1, gray2=gray2)
print("done", flush=True)
