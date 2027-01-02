"""EXP280: spill correction using the session 6 chain predecessors, official OCF.

Same check-character protocol as spill6b.py: true character and near relatives struck,
best font picture, official scorer. Predecessor comes from chain6.py. A trial with no
recovered predecessor is left unchanged. Control: a random other trial as predecessor.

Check characters are real characters with 5 repeats, so a gain here is not a Task 4
leaderboard claim. A loss or a null closes the correction.

usage: spill6c.py mouse
"""
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts/exp252_neuroclip_t3"))
sys.path.insert(0, str(R / "scripts/exp276_pairtrue"))
import v10_blocks as B
from ocfmp import ocf

m = sys.argv[1]
ROOT = Path(
    "/Volumes/pics/kaggle/SiClink/Untitled/data/raw/task4_release_2026-12-25/"
    "siclink_competition_files/siclink_chinese_character_decoding_dataset"
)
Udir = Path("/tmp/siclink262/up_bd")
nu = {"mice1": 125, "mice2": 68}[m]
raw = dict(np.load(ROOT / f"train/{m}/session6.npz"))
target = raw["target"]
n = len(target)
held = np.load(Udir / f"b_{m}.npz")["held"]
prv = np.load(f"/tmp/siclink280/chain6_{m}.npz")["prv"]

x = B.extract_trial_features(raw, nu, "rc12", "pow75")[0]
mu, sd = x.mean(0), x.std(0)
sd = np.where(sd < 1e-3, 1, sd)
x = ((x - mu) / sd).astype("f4")
flat = x.reshape(n, nu * 12)

K0, K1 = 3, 3
onset = x[:, :, :K0].reshape(n, nu * K0)
offset = x[:, :, -K1:].reshape(n, nu * K1)
train_pair = (prv >= 0) & ~np.isin(target, held)
Xp = offset[prv[train_pair]]
Yp = onset[train_pair]
xm, ym = Xp.mean(0), Yp.mean(0)
Xc, Yc = Xp - xm, Yp - ym
W = np.linalg.solve(Xc.T @ Xc + 30.0 * np.eye(Xc.shape[1]), Xc.T @ Yc).astype("f4")
print(m, "spill train pairs", int(train_pair.sum()), "check trials with pred", int(((prv >= 0) & np.isin(target, held)).sum()), flush=True)

rng = np.random.default_rng(0)


def corrected_means(random_partner=False):
    out = np.zeros((len(held), nu * 12), "f4")
    used = 0
    for j, c in enumerate(held):
        idx = np.flatnonzero(target == c)
        acc = x[idx].copy()
        for t, i in enumerate(idx):
            src = int(rng.integers(0, n)) if random_partner else int(prv[i])
            if src < 0:
                continue
            spill = (offset[src] - xm) @ W + ym
            acc[t, :, :K0] = x[i, :, :K0] - spill.reshape(nu, K0)
            used += 1
        out[j] = acc.mean(0).reshape(-1)
    return out, used


b, l = np.load(Udir / f"b_{m}.npz"), np.load(Udir / f"lin_{m}.npz")
H, noise, one, lin, off = b["H"].astype("f8"), b["noise"].astype("f8"), b["one"].astype("f8"), l["lin"].astype("f8"), l["off"].astype("f8")
nz = np.abs(lin).sum(0) > 0
NB = 2748 + 26880
code = np.load("/tmp/siclink262/base_codes.npz")["code"][:NB]
L0 = np.linalg.cholesky(np.linalg.inv(H @ H.T + np.diag(noise**2 / 5)))
Xcand = ((b["P"][:NB].astype("f8") @ L0)[:, nz]).astype("f4")
zi = np.load(Udir / "b_img.npz")
pk = zi["bits"][:NB]
POP = np.array([bin(i).count("1") for i in range(256)], "u1")
ink = POP[pk].sum(1, dtype="i4").astype("f4")
pic = lambda j: np.unpackbits(pk[j], axis=1).reshape(-1, 64, 64) * np.uint8(255)
Timg = pic(held)


def pick_and_score(counts, tag):
    Zh = counts.astype("f8") @ lin[:, nz]
    O = one[:, nz]
    s_ = ((Zh - Zh.mean(0)) * (O - O.mean(0))).sum(0) / ((Zh - Zh.mean(0)) ** 2).sum(0)
    t_ = O.mean(0) - s_ * Zh.mean(0)
    Yh = np.tile(off, (len(held), 1))
    Yh[:, nz] = s_ * (counts.astype("f8") @ lin[:, nz]) + t_
    fit = (Yh @ L0)[:, nz].astype("f4") @ Xcand.T - 0.5 * (Xcand**2).sum(1)
    fit[:, code <= 0] = -1e9
    for i, c in enumerate(held):
        inter = POP[pk & pk[c]].sum(1, dtype="i4")
        fit[i, inter / (ink + ink[c] - inter + 1e-9) > 0.5] = -1e9
    j = fit.argmax(1)
    s = ocf(pic(j), Timg, workers=2)
    print(f"{m} {tag}: official OCF {s.mean():.2f}", flush=True)
    return s


base = np.stack([flat[target == c].mean(0) for c in held])
s_base = pick_and_score(base, "rebuilt features")
corr, used = corrected_means(False)
corr_r, used_r = corrected_means(True)
print(m, "corrected repeats", used, "random-partner repeats", used_r)
s_corr = pick_and_score(corr, "chain spill corrected")
s_rand = pick_and_score(corr_r, "random partner")
d = s_corr - s_base
dr = s_rand - s_base
print(f"{m} chain spill vs rebuilt: {d.mean():+.2f} +- {d.std()/np.sqrt(len(d)):.2f} | random vs rebuilt: {dr.mean():+.2f} +- {dr.std()/np.sqrt(len(d)):.2f}")
print("done")
