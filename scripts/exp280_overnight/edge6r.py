"""EXP280: session 6 edge matching after subtracting each trial's character mean.

Training labels of session 6 may be used to reconstruct its order. Subtracting the
character mean removes the shared stimulus drive so the match looks for spillover.

Same checks as edge6.py. No Task 4 test recording.

usage: edge6r.py mouse
"""
import sys
from pathlib import Path

import numpy as np

m = sys.argv[1]
ROOT = Path(
    "/Volumes/pics/kaggle/SiClink/Untitled/data/raw/task4_release_2026-12-25/"
    "siclink_competition_files/siclink_chinese_character_decoding_dataset"
)
z = np.load(ROOT / "train" / m / "session6.npz")
tp, spikes, units, target = z["trial_ptr"], z["spike_samples"], z["unit_index"], z["target"]
n = len(tp) - 1
nu = int(units.max()) + 1
start = np.zeros((n, nu * 5), "f4")
end = np.zeros((n, nu * 5), "f4")
full = np.zeros((n, nu * 10), "f4")
for i in range(n):
    a, b = int(tp[i]), int(tp[i + 1])
    t, u = spikes[a:b], units[a:b]
    bins = np.clip(t // 750, 0, 9)
    H = np.zeros((nu, 10), "f4")
    np.add.at(H, (u, bins), 1)
    full[i] = H.reshape(-1)
    start[i] = H[:, :5].reshape(-1)
    end[i] = H[:, 5:].reshape(-1)

# subtract character mean of start / end / full
for c in np.unique(target):
    w = np.flatnonzero(target == c)
    start[w] -= start[w].mean(0)
    end[w] -= end[w].mean(0)
    full[w] -= full[w].mean(0)


def pca(X, k):
    X = X - X.mean(0, keepdims=True)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    Z = X @ Vt[:k].T
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-6
    return Z.astype("f4")


S, E = pca(start, 40), pca(end, 40)
best = np.full(n, -1, int)
best_pred = np.full(n, -1, int)
score = np.full(n, -1, "f4")
score2 = np.full(n, -1, "f4")
BS = 512
for a in range(0, n, BS):
    C = E[a : a + BS] @ S.T
    C[np.arange(C.shape[0]), np.arange(a, min(a + BS, n))] = -2
    i1 = C.argmax(1)
    s1 = C[np.arange(C.shape[0]), i1]
    C[np.arange(C.shape[0]), i1] = -2
    best[a : a + len(i1)] = i1
    score[a : a + len(i1)] = s1
    score2[a : a + len(i1)] = C.max(1)
    C2 = S[a : a + BS] @ E.T
    C2[np.arange(C2.shape[0]), np.arange(a, min(a + BS, n))] = -2
    best_pred[a : a + C2.shape[0]] = C2.argmax(1)

recip = best_pred[best] == np.arange(n)
rng = np.random.default_rng(0)
ia, ib = rng.integers(0, n, 20000), rng.integers(0, n, 20000)
ok = ia != ib
rand = (E[ia[ok]] * S[ib[ok]]).sum(1)
R = full - full.mean(0, keepdims=True)


def corr_pairs(i, j):
    a, b = R[i], R[j]
    num = (a * b).sum(1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9
    return num / den


rec = corr_pairs(np.arange(n), best)
print(f"{m} residualized: reciprocal {recip.mean():.3f} | best cosine {score.mean():.3f} | random {rand.mean():.3f} | gap {(score-score2).mean():.3f}")
print(f"{m} residualized: recovered neighbour corr {rec.mean():+.4f} | same character {(target[best]==target).mean():.4f}")
hi = (score - score2) >= np.quantile(score - score2, 0.9)
print(f"{m} residualized: top-decile recip {recip[hi].mean():.3f} corr {rec[hi].mean():+.4f} n={int(hi.sum())}")
np.savez(f"/tmp/siclink280/edge6r_{m}.npz", best=best, score=score, recip=recip)
print("done")
