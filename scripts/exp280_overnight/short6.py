"""EXP280: pair session 6 short windows and see whether the pairs are neighbours.

Short = at least 79 empty samples before the end of the 250 ms window, the cut
found on Tasks 1-3. Stored order does not put short trials next to each other.
Among short trials only, match the end of one residual response to the start of
another (character mean subtracted on the training file). Report reciprocal share
and residual correlation of the chosen pairs, against random short pairs.

usage: short6.py mouse
"""
import sys
from pathlib import Path

import numpy as np

m = sys.argv[1]
ROOT = Path(
    "/Volumes/pics/kaggle/SiClink/Untitled/data/raw/task4_release_2026-12-25/"
    "siclink_competition_files/siclink_chinese_character_decoding_dataset"
)
z = np.load(ROOT / f"train/{m}/session6.npz")
tp, spikes, units, target = z["trial_ptr"], z["spike_samples"], z["unit_index"], z["target"]
n = len(tp) - 1
nu = int(units.max()) + 1
last = np.array([spikes[tp[i + 1] - 1] if tp[i + 1] > tp[i] else -1 for i in range(n)])
gap = 7499 - last
short = gap >= 79
print(m, "short", int(short.sum()), f"{short.mean():.3f}", "gap on short median", float(np.median(gap[short])))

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
for c in np.unique(target):
    w = np.flatnonzero(target == c)
    start[w] -= start[w].mean(0)
    end[w] -= end[w].mean(0)
    full[w] -= full[w].mean(0)


def unit(X):
    X = X - X.mean(0, keepdims=True)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-6)


S, E, R = unit(start), unit(end), unit(full)
idx = np.flatnonzero(short)
# predecessor of a short trial: another short trial whose end matches this start
C = E[idx] @ S[idx].T
np.fill_diagonal(C, -2)
pred = idx[C.argmax(1)]
# reciprocal if the partner's best successor is this trial
C2 = S[idx] @ E[idx].T
np.fill_diagonal(C2, -2)
succ = idx[C2.argmax(1)]
recip = succ[np.searchsorted(idx, pred)] == idx
# searchsorted needs pred values that are in idx; pred is subset of idx
pos = {int(t): k for k, t in enumerate(idx)}
recip = np.array([succ[pos[int(p)]] == t for t, p in zip(idx, pred)])


def corr(i, j):
    return (R[i] * R[j]).sum(1)


rng = np.random.default_rng(0)
ra = rng.choice(idx, 4000)
rb = rng.choice(idx, 4000)
ok = ra != rb
print(
    f"{m} short-pair match: reciprocal {recip.mean():.3f}  "
    f"chosen corr {corr(idx, pred).mean():+.4f}  "
    f"reciprocal corr {corr(idx[recip], pred[recip]).mean():+.4f} n={int(recip.sum())}  "
    f"random short corr {corr(ra[ok], rb[ok]).mean():+.4f}"
)
# same character among chosen pairs? neighbours should usually differ
print(f"{m} chosen pair same character {(target[idx]==target[pred]).mean():.3f}")
np.savez(f"/tmp/siclink280/short6_{m}.npz", idx=idx, pred=pred, recip=recip, gap=gap)
print("done")
