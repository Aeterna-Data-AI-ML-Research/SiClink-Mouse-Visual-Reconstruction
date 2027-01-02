"""EXP280: ink oracle inside the fused temperature-3.5 band. Ceiling, not a method.

Same bench as fusemap.py. Candidate lists come from the saved fused scan.

Rule, fixed before scoring:
- band 1.5: fused logit within 1.5 nats of MAP, at most 128 candidates
- band 3.0: fused logit within 3.0 nats of MAP, at most 128 candidates
- inside each band, pick the candidate with the highest ink overlap with
  the true picture, then score that pick with official OCF

The true picture is used only to choose. This is a ceiling.

usage: fusebandceil.py
"""
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts/exp276_pairtrue"))
from ocfmp import ocf

U = Path("/tmp/siclink262/up_bd")
D = Path("/tmp/siclink260")
SEED, CAP = 21, 128
ADD = (("poolnk", "nk", 2), ("pooldn", "dn", 3), ("poolpr", "pr", 4))

bits0 = np.load(U / "b_img.npz")["bits"]
held_all = np.load(U / "b_mice1.npz")["held"]
assert np.array_equal(held_all, np.load(U / "b_mice2.npz")["held"])
rng = np.random.default_rng(SEED)
order = rng.permutation(len(held_all))[:343]
h = held_all[order]
truth = np.unpackbits(bits0[h], axis=1).reshape(-1, 64, 64).astype("u1") * np.uint8(255)
tb = (truth >= 128).reshape(len(h), -1)
tink = tb.sum(1)

parts = [bits0]
for fname, tag, g0 in ADD:
    img = np.load(D / f"{fname}.npz")["images"][2748:]
    parts.append(np.packbits((img >= 128).reshape(len(img), -1), axis=1))
    del img
BT = np.concatenate(parts)
assert len(BT) == 1006829, len(BT)
del parts

saved = np.load("/tmp/siclink280/fuseband30.npz")
assert np.array_equal(saved["h"], h)
top_idx, top_log = saved["top_idx"], saved["top_log"]
bp = Path("/tmp/siclink262/pairtest_check_mice1_21_rcg.npz")
assert np.array_equal(np.load(bp)["h"], h)
gray = ocf(np.load(bp)["xx4"], truth, workers=2)


def se(a):
    return float(a.std(ddof=1) / len(a) ** 0.5)


def pic(ix):
    return np.unpackbits(BT[ix], axis=1).reshape(len(ix), 64, 64).astype("u1") * np.uint8(255)


def band_oracle(band):
    pick = np.zeros(len(h), "i4")
    band_n = np.zeros(len(h), "i4")
    ranks = np.zeros(len(h), "i4")
    for i in range(len(h)):
        n = int(min(CAP, np.sum(top_log[i] >= top_log[i, 0] - band)))
        n = max(n, 1)
        band_n[i] = n
        pics = np.unpackbits(BT[top_idx[i, :n]], axis=1).astype(bool)
        inter = (pics & tb[i]).sum(1)
        ink = pics.sum(1)
        iou = inter / (tink[i] + ink - inter + 1e-9)
        pick[i] = int(iou.argmax())
        ranks[i] = pick[i]
    scores = ocf(pic(top_idx[np.arange(len(h)), pick]), truth, workers=2)
    dlt = scores - gray
    print(
        f"band {band:.1f} ink oracle official OCF {scores.mean():.2f}  minus drawing {dlt.mean():+.2f} +- {se(dlt):.2f}  beats drawing {(scores > gray).mean():.3f}  band median {np.median(band_n):.0f}  oracle rank median {np.median(ranks):.0f}  rank 0 {(ranks == 0).mean():.3f}",
        flush=True,
    )
    return scores, band_n, ranks


print(f"mice1 gray drawing official OCF {gray.mean():.2f}", flush=True)
s15, n15, r15 = band_oracle(1.5)
s30, n30, r30 = band_oracle(3.0)
np.savez(
    "/tmp/siclink280/fusebandceil.npz",
    h=h,
    gray=gray,
    oracle15=s15,
    oracle30=s30,
    band15=n15,
    band30=n30,
    rank15=r15,
    rank30=r30,
)
print("done", flush=True)
