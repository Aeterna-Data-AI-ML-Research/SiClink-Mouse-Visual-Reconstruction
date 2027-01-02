"""EXP280: fused band consensus inside the dense pool, then the fit gate.

Same bench as fusemap.py. The dense-pool fused MAP scored 32.04, below
the mice1 drawing 32.81 and above the full fused MAP 31.52.

Rules, fixed before scoring:
- candidates: fused temperature-3.5 logit within 1.5 nats of the dense MAP,
  at most 128 dense pictures
- references: 16 pictures drawn from that band, probability proportional
  to belief
- pick the candidate with the best mean full-alignment score against the
  references, skipping a reference that is the same candidate
- emit that picture only when its summed two-mouse whitened fit is
  strictly higher than the stored mice1 drawing; otherwise keep the drawing

Official OCF against the mice1 drawing. The mice2 drawing comparison is
reported separately and is not a mice1 result.

usage: fusedenseband.py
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
SEED, TEMP, BAND, CAP, S = 21, 3.5, 1.5, 128, 16
MICE = ("mice1", "mice2")

bits0 = np.load(U / "b_img.npz")["bits"]
held_all = np.load(U / "b_mice1.npz")["held"]
assert np.array_equal(held_all, np.load(U / "b_mice2.npz")["held"])
rng = np.random.default_rng(SEED)
order = rng.permutation(len(held_all))[:343]
h = held_all[order]
truth = np.unpackbits(bits0[h], axis=1).reshape(-1, 64, 64).astype("u1") * np.uint8(255)
tb = (truth >= 128).reshape(len(h), -1)
tink = tb.sum(1)

dense_bits = np.packbits(
    (np.load(D / "pooldn.npz")["images"][2748:] >= 128).reshape(-1, 4096), axis=1
)
print(f"dense pictures {len(dense_bits)}", flush=True)


def load_white(m):
    d = np.load(U / f"b_{m}.npz")
    lin = np.load(U / f"lin_{m}.npz")
    H, noise = d["H"].astype("f8"), d["noise"].astype("f8")
    Lw = np.linalg.cholesky(np.linalg.inv(H @ H.T + np.diag(noise**2 / 5))).astype("f4")
    Y = d["one"][order].astype("f4") @ Lw
    pred = np.load(D / f"e_{m}_6_dn.npz")["pred"][2748:].astype("f4")
    assert len(pred) == len(dense_bits)
    P = ((pred @ lin["lin"] + lin["off"]) @ Lw).astype("f2")
    gate = np.load(D / f"e_{m}_6_e280gate.npz")["pred"][2748:3091].astype("f4")
    gate = ((gate @ lin["lin"] + lin["off"]) @ Lw).astype("f4")
    return Y, P, gate


mice = {m: load_white(m) for m in MICE}
K = 256
top_idx = np.full((len(h), K), -1, "i4")
top_log = np.full((len(h), K), -1e9, "f4")
CH = 16384
for a in range(0, len(dense_bits), CH):
    b = min(len(dense_bits), a + CH)
    pics = np.unpackbits(dense_bits[a:b], axis=1).astype("f4")
    ink_n = pics.sum(1)
    inter = tb @ pics.T
    iou = inter / (tink[:, None] + ink_n - inter + 1e-9)
    fused = np.zeros((len(h), b - a), "f4")
    for m in MICE:
        Y, P, gate = mice[m]
        Pc = P[a:b].astype("f4")
        fused += (Y @ Pc.T - 0.5 * (Pc * Pc).sum(1)) / TEMP
    fused[iou > 0.5] = -1e9
    cat_log = np.concatenate([top_log, fused], 1)
    cat_idx = np.concatenate([top_idx, np.broadcast_to(np.arange(a, b), fused.shape)], 1)
    take = np.argpartition(-cat_log, K, axis=1)[:, :K]
    top_log = np.take_along_axis(cat_log, take, 1)
    top_idx = np.take_along_axis(cat_idx, take, 1)
    if a % (CH * 8) == 0:
        print(f"dense fit {b}/{len(dense_bits)}", flush=True)

ordr = np.argsort(-top_log, 1)
top_idx = np.take_along_axis(top_idx, ordr, 1)
top_log = np.take_along_axis(top_log, ordr, 1)
saved = np.load("/tmp/siclink280/fusedense.npz")
assert np.array_equal(saved["h"], h)
# dense MAP index inside the dense pool
assert np.array_equal(top_idx[:, 0], saved["pick"] - (len(bits0) + len(np.load(D / "poolnk.npz")["images"][2748:])))


def pic(ix):
    return np.unpackbits(dense_bits[ix], axis=1).reshape(len(ix), 64, 64).astype("u1") * np.uint8(255)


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
    mat = np.concatenate(row, 0)
    for s in range(S):
        same = top_idx[i, :n] == top_idx[i, ref_local[s]]
        mat[same, s] = np.nan
    mean = np.nanmean(mat, 1)
    mean[~np.isfinite(mean)] = -1e9
    pick[i] = int(mean.argmax())
    if i % 20 == 0:
        print(f"dense band MBR {i}/{len(h)} band {n}", flush=True)

draw_img = np.load("/tmp/siclink262/pairtest_check_mice1_21_rcg.npz")["xx4"]
band_img = pic(top_idx[np.arange(len(h)), pick])
gray = ocf(draw_img, truth, workers=2)
mbr_s = ocf(band_img, truth, workers=2)
assert abs(float(gray.mean()) - 32.81197916917345) < 1e-4

fit_gap = np.zeros(len(h), "f8")
chosen = top_idx[np.arange(len(h)), pick]
for m in MICE:
    Y, P, gate = mice[m]
    white = P[chosen].astype("f4")
    fit_gap += ((white * Y).sum(1) - 0.5 * (white * white).sum(1)) - (
        (gate * Y).sum(1) - 0.5 * (gate * gate).sum(1)
    )
take = fit_gap > 0
out = draw_img.copy()
out[take] = band_img[take]
gate_s = ocf(out, truth, workers=2)
gray2 = np.load("/tmp/siclink280/mice2bandgate.npz")["gray"]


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


print(f"mice1 drawing official OCF {gray.mean():.2f}  band median {np.median(band_n):.0f}  fit prefers band {take.mean():.3f}", flush=True)
report("dense band consensus vs mice1 drawing", mbr_s, gray)
report("dense band fit gate vs mice1 drawing", gate_s, gray)
report("dense band consensus vs mice2 drawing", mbr_s, gray2)
report("dense band fit gate vs mice2 drawing", gate_s, gray2)
np.savez(
    "/tmp/siclink280/fusedenseband.npz",
    h=h,
    gray=gray,
    mbr=mbr_s,
    gate=gate_s,
    take=take,
    pick=pick,
    band_n=band_n,
)
print("done", flush=True)
