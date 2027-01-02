"""EXP280: band consensus on the 16 most believed fused pictures, then the fit gate.

Same bench as fusemap.py. Candidate lists come from the saved fused
temperature-3.5 scan.

Rule, fixed before scoring:
- candidates: the 16 most believed fused pictures
- references: 16 pictures drawn from those 16, probability proportional to belief
- pick the candidate with the best mean full-alignment score against the
  references, skipping a reference that is the same candidate
- emit that picture only when its summed two-mouse whitened fit is strictly
  higher than the stored mice1 drawing; otherwise keep the drawing

The drawing is not re-optimized. Official OCF after the consensus and the gate.

usage: fuseband16.py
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
SEED, CAP, S = 21, 16, 16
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


def se(a):
    return float(a.std(ddof=1) / len(a) ** 0.5)


import torch
from torch.nn import functional as F

sys.path.insert(0, str(R / "scripts/exp260_task4"))
import ocfdiff
from ocfdiff import PAD, SH, fields, filt, unit

dev = "mps" if torch.backends.mps.is_available() else "cpu"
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
for i in range(len(h)):
    n = min(CAP, top_idx.shape[1])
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
        print(f"top16 MBR {i}/{len(h)}", flush=True)

gray = ocf(draw_img, truth, workers=2)
mbr_img = pic(top_idx[np.arange(len(h)), pick])
mbr_s = ocf(mbr_img, truth, workers=2)


def load_fit(m, ix):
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
    srcs = [P0, *extra]
    Pf = np.empty((len(ix), srcs[0].shape[1]), "f4")
    cuts = [0]
    n = 0
    for src in srcs:
        n += len(src)
        cuts.append(n)
    for lo, hi, src in zip(cuts[:-1], cuts[1:], srcs):
        sel = (ix >= lo) & (ix < hi)
        if sel.any():
            Pf[sel] = src[ix[sel] - lo].astype("f4", copy=False)
    gate = np.load(D / f"e_{m}_6_e280gate.npz")["pred"][2748:3091].astype("f4")
    gate = ((gate @ lin["lin"] + lin["off"]) @ Lw).astype("f4")
    cand_fit = (Pf * Y).sum(1) - 0.5 * (Pf * Pf).sum(1)
    draw_fit = (gate * Y).sum(1) - 0.5 * (gate * gate).sum(1)
    return cand_fit - draw_fit


chosen = top_idx[np.arange(len(h)), pick]
fit_gap = load_fit("mice1", chosen) + load_fit("mice2", chosen)
take = fit_gap > 0
out = draw_img.copy()
out[take] = mbr_img[take]
gate_s = ocf(out, truth, workers=2)


def report(name, scores, switched):
    dlt = scores - gray
    wins = int((scores > gray).sum())
    losses = int((scores < gray).sum())
    ties = int(np.isclose(scores, gray).sum())
    nz = dlt[~np.isclose(dlt, 0)]
    wp = float(wilcoxon(nz, alternative="greater").pvalue) if len(nz) else 1.0
    sp = float(binomtest(wins, wins + losses, 0.5, alternative="greater").pvalue) if wins + losses else 1.0
    print(
        f"{name} official OCF {scores.mean():.2f}  minus drawing {dlt.mean():+.2f} +- {se(dlt):.2f}  z {dlt.mean() / se(dlt):.2f}  switched {switched:.3f}  beats drawing {(scores > gray).mean():.3f}  ties {ties}  Wilcoxon p {wp:.4f}  sign {wins}/{losses}/{ties}  sign p {sp:.4f}",
        flush=True,
    )


print(f"mice1 gray drawing official OCF {gray.mean():.2f}", flush=True)
print(f"top16 pick equals MAP {(pick == 0).mean():.3f}", flush=True)
report("top16 band consensus", mbr_s, float((pick != 0).mean()))
report("top16 fit gate", gate_s, float(take.mean()))
np.savez(
    "/tmp/siclink280/fuseband16.npz",
    h=h,
    gray=gray,
    mbr=mbr_s,
    gate=gate_s,
    take=take,
    pick=pick,
    band_img=mbr_img,
    fit_gap=fit_gap,
)
print("done", flush=True)
