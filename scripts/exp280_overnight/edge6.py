"""EXP280: can the presentation order of session 6 be recovered from spike edges?

Spike times inside each trial are windowed to 0..7499, so file order is not assumed.
A true neighbour pair should match: the end of trial A with the start of trial B.
Score = cosine of PCA features of the last 50 ms of A and the first 50 ms of B.

Checks, training trials of session 6 (labels used only after the matching, to score it):
- reciprocal best-successor rate
- whether the recovered successor's character is stable across the 5 repeats of a character
- residual neighbour correlation after linking, against the stored order

No Task 4 test recording is used.

usage: edge6.py mouse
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
print(m, "trials", n, "units", nu, flush=True)

# 10 ms bins: first 5 = start (50 ms), last 5 = end (50 ms)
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

def pca(X, k):
    X = X - X.mean(0, keepdims=True)
    # economy SVD on the smaller side
    if X.shape[1] < X.shape[0]:
        _, _, Vt = np.linalg.svd(X, full_matrices=False)
        V = Vt[:k].T
    else:
        U, S, _ = np.linalg.svd(X, full_matrices=False)
        V = (X.T @ U[:, :k]) / (S[:k] + 1e-9)
    Z = X @ V
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-6
    return Z.astype("f4")

S = pca(start, 40)
E = pca(end, 40)
print(m, "features ready", flush=True)

# best successor by end->start cosine, excluding self
# chunked to keep memory down
best = np.full(n, -1, int)
best2 = np.full(n, -1, int)
score = np.full(n, -1, "f4")
score2 = np.full(n, -1, "f4")
BS = 512
for a in range(0, n, BS):
    C = E[a : a + BS] @ S.T
    C[np.arange(C.shape[0]), np.arange(a, min(a + BS, n))] = -2
    i1 = C.argmax(1)
    s1 = C[np.arange(C.shape[0]), i1]
    C[np.arange(C.shape[0]), i1] = -2
    i2 = C.argmax(1)
    s2 = C[np.arange(C.shape[0]), i2]
    best[a : a + len(i1)] = i1
    best2[a : a + len(i1)] = i2
    score[a : a + len(i1)] = s1
    score2[a : a + len(i1)] = s2
    if a % 2048 == 0:
        print(f"  matched {a}/{n}", flush=True)

# predecessor: best A for each B by the same end->start score
best_pred = np.full(n, -1, int)
for a in range(0, n, BS):
    C = S[a : a + BS] @ E.T
    C[np.arange(C.shape[0]), np.arange(a, min(a + BS, n))] = -2
    best_pred[a : a + C.shape[0]] = C.argmax(1)
recip = best_pred[best] == np.arange(n)
same_char = target[best] == target
print(f"{m}: reciprocal best pairs {recip.mean():.3f} | mean best cosine {score.mean():.3f} | second {score2.mean():.3f} | gap {(score-score2).mean():.3f}")
print(f"{m}: recovered successor is the same character {same_char.mean():.3f} (chance {1/2748:.4f})")

# chance: cosine of random pairs
rng = np.random.default_rng(0)
ia, ib = rng.integers(0, n, 20000), rng.integers(0, n, 20000)
ok = ia != ib
rand = (E[ia[ok]] * S[ib[ok]]).sum(1)
print(f"{m}: random pair cosine {rand.mean():.3f} | recovered minus random {score.mean()-rand.mean():+.3f}")

# label check: for each character, the 5 recovered successors. If order is recovered AND each pass has a fixed order,
# the 5 successors should be 5 different characters (one per pass). If matching is noise, they collide more? 
# Better: predecessor character consistency is not expected across passes.
# Use residual correlation of recovered neighbours vs stored neighbours.
mu = np.zeros_like(full)
for c in np.unique(target):
    w = target == c
    mu[w] = full[w].mean(0)
R = full - mu
R = R - R.mean(0, keepdims=True)
def corr_pairs(i, j):
    a, b = R[i], R[j]
    num = (a * b).sum(1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9
    return num / den

stored = corr_pairs(np.arange(n - 1), np.arange(1, n))
rec = corr_pairs(np.arange(n), best)
shuf = corr_pairs(np.arange(n), rng.permutation(n))
print(
    f"{m}: residual corr stored {stored.mean():+.4f} | recovered successor {rec.mean():+.4f} | shuffled {shuf.mean():+.4f}"
)

# among high-gap pairs, residual corr
hi = (score - score2) >= np.quantile(score - score2, 0.9)
print(f"{m}: top-decile gap pairs residual corr {rec[hi].mean():+.4f} n={int(hi.sum())} recip {recip[hi].mean():.3f}")

# character of recovered successor: how often the 5 repeats of a character point to the same successor character
same = []
for c in range(2748):
    idx = np.flatnonzero(target == c)
    if len(idx) != 5:
        continue
    succ = target[best[idx]]
    same.append(len(np.unique(succ)))
print(f"{m}: unique successor characters among 5 repeats: mean {np.mean(same):.2f} (5 = all different, 1 = always the same)")
np.savez(f"/tmp/siclink280/edge6_{m}.npz", best=best, score=score, score2=score2, recip=recip)
print("done")
