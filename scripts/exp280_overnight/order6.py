"""EXP280: does the stored trial order of session 6 carry neighbour information?

Hosts allow reconstructing the presentation order of session 6 from released spikes.
Before any reconstruction, measure whether the stored order already has the Task 1-3
signature: residual responses of neighbouring trials correlate more than shuffled pairs.

Training trials of session 6 only (labels used only to subtract the character mean).
Then the same measure on the unlabelled Task 4 test trials, grouped as stored.

usage: order6.py mouse
"""
import sys
from pathlib import Path

import numpy as np

m = sys.argv[1]
ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled/data/raw/task4_release_2026-12-25/siclink_competition_files/siclink_chinese_character_decoding_dataset")
BIN = 25  # 10 bins of 25 ms over 250 ms; catalog sample rate 30000, window 7500 samples


def load(split):
    p = ROOT / ("train" if split == "train" else "test/task4") / m / "session6.npz"
    z = np.load(p)
    return z


def binned(z):
    tp = z["trial_ptr"]
    spikes = z["spike_samples"]
    unit_key = [k for k in z.files if "unit" in k and z[k].shape == spikes.shape][0]
    units = z[unit_key]
    n = len(tp) - 1
    nu = int(units.max()) + 1
    X = np.zeros((n, nu, 10), "f4")
    for i in range(n):
        a, b = int(tp[i]), int(tp[i + 1])
        if b <= a:
            continue
        t = spikes[a:b]
        u = units[a:b]
        # window length: use the trial's own span, clipped to 7500 samples from the first spike origin 0
        rel = t - t.min() if t.min() > 0 else t
        # official windows are 7500 samples; keep relative time inside the trial pointer range
        # Use spike_samples as already windowed by the host (0..window).
        bins = np.clip(t // (7500 // 10), 0, 9)
        np.add.at(X[i], (u, bins), 1)
    return X.reshape(n, -1), nu


def neighbour_corr(X, lag=1):
    X = X - X.mean(0, keepdims=True)
    a, b = X[:-lag], X[lag:]
    num = (a * b).sum(1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9
    return num / den


def residual_train(X, target):
    # subtract the mean response of the character
    mu = np.zeros_like(X)
    for c in np.unique(target):
        w = target == c
        mu[w] = X[w].mean(0)
    return X - mu


rng = np.random.default_rng(0)
ztr = load("train")
print(m, "train files", ztr.files)
X, nu = binned(ztr)
target = ztr["target"] if "target" in ztr.files else ztr["label"]
print(m, "train trials", len(X), "units", nu, "target", target.shape, "unique", len(np.unique(target)))
R = residual_train(X, target)
real = neighbour_corr(R)
# shuffle residuals, keep pairing count
shuf = R[rng.permutation(len(R))]
fake = neighbour_corr(shuf)
print(
    f"{m} train residual neighbour corr lag1: stored {real.mean():+.4f} +- {real.std()/np.sqrt(len(real)):.4f} | "
    f"shuffled {fake.mean():+.4f} +- {fake.std()/np.sqrt(len(fake)):.4f} | delta {real.mean()-fake.mean():+.4f}"
)
for lag in (2, 5, 20):
    r = neighbour_corr(R, lag)
    print(f"   lag {lag}: {r.mean():+.4f}")

zte = load("test")
print(m, "test files", zte.files)
Xt, nu2 = binned(zte)
print(m, "test trials", len(Xt), "units", nu2)
# group mean of 20 repeats if group_ptr exists
if "group_ptr" in zte.files:
    gp = zte["group_ptr"]
    G = len(gp) - 1
    print(m, "test groups", G, "repeats", np.diff(gp)[:5], "...")
Rt = Xt - Xt.mean(0, keepdims=True)
real_t = neighbour_corr(Rt)
fake_t = neighbour_corr(Rt[rng.permutation(len(Rt))])
print(
    f"{m} TEST raw neighbour corr lag1: stored {real_t.mean():+.4f} +- {real_t.std()/np.sqrt(len(real_t)):.4f} | "
    f"shuffled {fake_t.mean():+.4f} | delta {real_t.mean()-fake_t.mean():+.4f}"
)
# within a group, consecutive stored trials
if "group_ptr" in zte.files:
    within = []
    for i in range(G):
        a, b = int(gp[i]), int(gp[i + 1])
        if b - a >= 2:
            within.append(neighbour_corr(Rt[a:b]).mean())
    print(f"{m} TEST within-group neighbour corr {np.mean(within):+.4f} over {len(within)} groups")
print("done")
