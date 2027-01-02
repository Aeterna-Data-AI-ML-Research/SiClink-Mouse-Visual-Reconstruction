"""EXP280: predecessor-spill correction of session 6 check characters, official OCF.

Features are the same rc12 / pow75 / per-unit z-score as feats.py, kept in trial order.
Predecessor comes from residualized edge matching (edge6r), and only reciprocal pairs are used.
A ridge map from the predecessor's last 3 kernels to this trial's first 3 kernels is fit on
training characters that are not check characters. The predicted spill is subtracted, the
5 repeats are averaged, mapped to the 300-d fit space, and the best font picture is chosen
with the true character and near relatives struck.

Control: the same subtraction using a random other trial as the predecessor.

usage: spill6b.py mouse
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
edge = np.load(f"/tmp/siclink280/edge6r_{m}.npz")
best, recip = edge["best"], edge["recip"].astype(bool)

x = B.extract_trial_features(raw, nu, "rc12", "pow75")[0]  # (N, U, 12)
mu, sd = x.mean(0), x.std(0)
sd = np.where(sd < 1e-3, 1, sd)
x = ((x - mu) / sd).astype("f4")
flat = x.reshape(n, nu * 12)

# stored features are sorted by character; rebuild check means and compare with stored tr
f = np.load(Udir / f"f_{m}_6.npz")
stored = f["tr"].astype("f4").mean(1)
rebuilt = np.stack([flat[target == c].mean(0) for c in range(2748)])
# f_6 in up_bd may be float16 and possibly a copy; correlation is the check
cc = np.corrcoef(rebuilt[held].ravel(), stored[held].ravel())[0, 1]
print(m, "rebuilt vs stored check-character features corr", float(cc), flush=True)

pred = np.full(n, -1, int)
pred[best[recip]] = np.flatnonzero(recip)

# kernels 0..2 = onset, 9..11 = offset. layout (N, U, 12)
K0, K1 = 3, 3
onset = x[:, :, :K0].reshape(n, nu * K0)
offset = x[:, :, -K1:].reshape(n, nu * K1)

train_pair = (pred >= 0) & ~np.isin(target, held)
Xp = offset[pred[train_pair]]
Yp = onset[train_pair]
xm, ym = Xp.mean(0), Yp.mean(0)
Xc, Yc = Xp - xm, Yp - ym
W = np.linalg.solve(Xc.T @ Xc + 30.0 * np.eye(Xc.shape[1]), Xc.T @ Yc).astype("f4")
print(m, "spill train pairs", int(train_pair.sum()), "check trials with pred", int(((pred >= 0) & np.isin(target, held)).sum()), flush=True)

rng = np.random.default_rng(0)


def corrected_means(random_partner=False):
    out = np.zeros((len(held), nu * 12), "f4")
    used = 0
    for j, c in enumerate(held):
        idx = np.flatnonzero(target == c)
        acc = x[idx].copy()
        for t, i in enumerate(idx):
            src = int(rng.integers(0, n)) if random_partner else int(pred[i])
            if src < 0:
                continue
            spill = (offset[src] - xm) @ W + ym
            acc[t, :, :K0] = x[i, :, :K0] - spill.reshape(nu, K0)
            used += 1
        out[j] = acc.mean(0).reshape(-1)
    return out, used


# identification machinery, same as gatecls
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


def pick_and_score(counts1500, tag):
    # match the stored alignment of measured responses to the prediction space
    Zh = counts1500.astype("f8") @ lin[:, nz]
    O = one[:, nz]
    s_ = ((Zh - Zh.mean(0)) * (O - O.mean(0))).sum(0) / ((Zh - Zh.mean(0)) ** 2).sum(0)
    t_ = O.mean(0) - s_ * Zh.mean(0)
    Yh = np.tile(off, (len(held), 1))
    Yh[:, nz] = s_ * (counts1500.astype("f8") @ lin[:, nz]) + t_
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
# stored path uses f tr; score both rebuilt baseline and stored baseline
s_store = pick_and_score(stored[held], "stored features")
s_base = pick_and_score(base, "rebuilt features")
corr, used = corrected_means(False)
corr_r, used_r = corrected_means(True)
print(m, "corrected repeats", used, "random-partner repeats", used_r)
s_corr = pick_and_score(corr, "spill corrected")
s_rand = pick_and_score(corr_r, "random partner")
d = s_corr - s_base
dr = s_rand - s_base
print(f"{m} spill vs rebuilt: {d.mean():+.2f} +- {d.std()/np.sqrt(len(d)):.2f} | random vs rebuilt: {dr.mean():+.2f} +- {dr.std()/np.sqrt(len(d)):.2f}")
np.savez(f"/tmp/siclink280/spill6b_{m}.npz", s_base=s_base, s_corr=s_corr, s_rand=s_rand, s_store=s_store)
print("done")
