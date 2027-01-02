"""EXP280: does subtracting a recovered predecessor's spill raise Task 4 identification?

Order is recovered on session 6 TRAINING trials only, by residualized end->start matching
(edge6r.py). A predecessor is used only when the pair is reciprocal.

For each check character, the mean of its 5 repeats is corrected by subtracting a ridge
prediction of the first 50 ms from the predecessor's last 50 ms, fitted on the other
training characters. Identification: font candidates, truth and near relatives struck.
Official OCF of the chosen picture against the true picture.

Control: the same correction with a random reciprocal partner (should not help).

usage: spill6.py mouse
"""
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts/exp276_pairtrue"))
from ocfmp import ocf

m = sys.argv[1]
ROOT = Path(
    "/Volumes/pics/kaggle/SiClink/Untitled/data/raw/task4_release_2026-12-25/"
    "siclink_competition_files/siclink_chinese_character_decoding_dataset"
)
U = Path("/tmp/siclink262/up_bd")
z = np.load(ROOT / "train" / m / "session6.npz")
tp, spikes, units, target = z["trial_ptr"], z["spike_samples"], z["unit_index"], z["target"]
n = len(tp) - 1
nu = int(units.max()) + 1
b = np.load(U / f"b_{m}.npz")
held = b["held"]
edge = np.load(f"/tmp/siclink280/edge6r_{m}.npz")
best, recip = edge["best"], edge["recip"]

# binned full response 10 x 25 ms, and start/end 50 ms
full = np.zeros((n, nu * 10), "f4")
start = np.zeros((n, nu * 5), "f4")
end = np.zeros((n, nu * 5), "f4")
for i in range(n):
    a, c = int(tp[i]), int(tp[i + 1])
    t, u = spikes[a:c], units[a:c]
    bins = np.clip(t // 750, 0, 9)
    H = np.zeros((nu, 10), "f4")
    np.add.at(H, (u, bins), 1)
    full[i] = H.reshape(-1)
    start[i] = H[:, :5].reshape(-1)
    end[i] = H[:, 5:].reshape(-1)

# ridge: predecessor end -> this trial start, trained on non-check characters, reciprocal pairs only
src = np.flatnonzero(recip & ~np.isin(target, held))
# predecessor index: the trial whose best successor is this one, among reciprocal
pred = np.full(n, -1, int)
pred[best[recip]] = np.flatnonzero(recip)
ok = (pred >= 0) & ~np.isin(target, held)
X = end[pred[ok]]
Y = start[ok]
# centre
xm, ym = X.mean(0), Y.mean(0)
Xc, Yc = X - xm, Y - ym
# ridge
lam = 10.0 * np.eye(Xc.shape[1], dtype="f8")
W = np.linalg.solve(Xc.T @ Xc + lam, Xc.T @ Yc).astype("f4")
print(m, "spill pairs", int(ok.sum()), "held", len(held), flush=True)

# corrected mean response of each check character, in the same 10-bin layout as a stand-in.
# Identification uses the stored 300-d features of b_*.npz, which we cannot rebuild from bins.
# So the score test is: official OCF of the font pick from the STORED fit, after we only
# change the response used to rank candidates. Rebuild a linear map from binned counts
# to the 300-d space using training characters, then apply the correction in count space
# and push through that map.

# map 10-bin counts -> stored mean features of the check / training responses
# Use f_6 tr mean (5 repeats) as target features.
f = np.load(U / f"f_{m}_6.npz")
feat = f["tr"].astype("f4").mean(1)  # [2748, 1500] ? check
print("feat", feat.shape, "full", full.shape)

# mean binned counts per character
cnt = np.zeros((2748, full.shape[1]), "f4")
for c in range(2748):
    cnt[c] = full[target == c].mean(0)

# ridge counts -> features, fit without check characters
tr = np.ones(2748, bool)
tr[held] = False
C0 = cnt[tr]
F0 = feat[tr]
cm, fm = C0.mean(0), F0.mean(0)
Cc, Fc = C0 - cm, F0 - fm
k = 200
# PCA of counts
_, _, Vt = np.linalg.svd(Cc, full_matrices=False)
V = Vt[:k].T
Z = Cc @ V
W2 = np.linalg.solve(Z.T @ Z + 1.0 * np.eye(k), Z.T @ Fc)
print("map train R2", 1 - ((Z @ W2 - Fc) ** 2).sum() / (Fc**2).sum())

def to_feat(counts):
    return (counts - cm) @ V @ W2 + fm

# baseline features of check characters from their 5 repeats
base_counts = np.stack([full[target == c].mean(0) for c in held])
# corrected: for each of 5 repeats, if reciprocal predecessor, subtract predicted spill from first 5 bins
corr_counts = []
n_corr = 0
n_rep = 0
rng = np.random.default_rng(0)
rand_counts = []
for c in held:
    idx = np.flatnonzero(target == c)
    acc = np.zeros(full.shape[1], "f4")
    acc_r = np.zeros(full.shape[1], "f4")
    for i in idx:
        n_rep += 1
        v = full[i].copy()
        vr = full[i].copy()
        if pred[i] >= 0:
            spill = (end[pred[i]] - xm) @ W + ym
            v[: nu * 5] = start[i] - spill  # first 5 bins of the flattened nu*10 layout: start is nu*5
            # wait: full layout is nu*10 with bins as (nu, 10) flattened C order = unit-major? 
            # I stored H.reshape(-1) which is unit-major: unit0 all 10 bins, not bin-major.
            # start was H[:, :5].reshape(-1) which is also unit-major over 5 bins.
            # So I cannot write start back into full[:nu*5]. Fix below after seeing layout.
            n_corr += 1
        acc += v
        # random partner control
        j = int(rng.integers(0, n))
        spill_r = (end[j] - xm) @ W + ym
        vr[: nu * 5] = start[i] - spill_r
        acc_r += vr
    corr_counts.append(acc / len(idx))
    rand_counts.append(acc_r / len(idx))

print("NOTE layout check: full unit-major, start unit-major over 5 bins; correction indexing may be wrong")
print("repeats corrected", n_corr, "of", n_rep)
np.savez(
    "/tmp/siclink280/spill_diag_%s.npz" % m,
    n_corr=n_corr,
    n_rep=n_rep,
    pred_ok=int((pred[np.isin(target, held)] >= 0).sum()),
)
print("check-character trials with a reciprocal predecessor", int((pred[np.isin(target, held)] >= 0).sum()), "of", int(np.isin(target, held).sum()))
print("done diagnostic; layout-correct scoring is in spill6b if this layout is confirmed")
