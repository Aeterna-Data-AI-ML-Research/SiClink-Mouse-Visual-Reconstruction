"""EXP280: ridge character scores as a second clue for uncertain Task 3 trials.

Ridge is fit on the labelled repeats of recording 1 only. The mix weight is chosen
on recording 2. Recordings 3-4 are the held score. Query features are rc12 / pow75,
z-scored within the recording. The live pick is kept when its certainty is above 0.8;
below that the mix may change the pick among all characters.

Official OCF table, full hidden set. A ridge is a clue beside the locked decode,
not a replacement for it.

usage: t3ridge.py mice1|mice2
"""
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts/exp252_neuroclip_t3"))
import v10_blocks as B

mouse = sys.argv[1]
name, nu = {"mice1": ("b33w", 134), "mice2": ("b24w", 78)}[mouse]
OUT = Path("/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2")
DATA = Path("/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset")
TAB = np.load("/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp252_neuroclip_t3/table2.npy").astype("f4")
G = 2748
hidden = lambda m, j: np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[: int(0.2 * G)])


def session(j):
    raw = dict(np.load(DATA / f"train/{mouse}/session{j}.npz"))
    x = B.extract_trial_features(raw, nu, "rc12", "pow75")[0].astype("f4")
    mu, sd = x.mean(0), x.std(0)
    sd = np.where(sd < 1e-3, 1, sd)
    x = ((x - mu) / sd).reshape(len(x), -1)
    tgt = raw["target"]
    by = np.argsort(tgt, kind="stable").reshape(G, 4)
    assert np.all(tgt[by] == np.arange(G)[:, None])
    return x, by, tgt


def live_pack(j):
    h = hidden(mouse, j)
    P = np.load(OUT / f"ctx_{name}_{mouse}_{j}.npy").astype("f4")[G:]
    P = np.maximum(P, 0)
    P /= P.sum(1, keepdims=True)
    live = P.argmax(1)
    k = np.flatnonzero(P.max(1) <= 0.5)
    if len(k):
        live[k] = (P[k] @ TAB.T).argmax(1)
    return h, live, P


x1, by1, tgt1 = session(1)
# labelled trials of recording 1: every repeat except the hidden fourth of hidden characters
h1 = hidden(mouse, 1)
hide = np.zeros(len(tgt1), bool)
hide[by1[h1, 3]] = True
X = x1[~hide]
Y = np.eye(G, dtype="f4")[tgt1[~hide]]
# ridge, dual form is large; primal with 936 features is fine
lam = 30.0
W = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y).astype("f4")
print(mouse, "ridge train trials", len(X), "features", X.shape[1], flush=True)


def zrows(a):
    return (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-6)


def score_rec(j, wmix):
    x, by, tgt = session(j)
    h, live, P = live_pack(j)
    q = x[by[h, 3]]
    ridge = q @ W
    mix = zrows(np.log(P + 1e-9)) + wmix * zrows(ridge)
    pick = live.copy()
    unsure = P.max(1) <= 0.8
    pick[unsure] = mix[unsure].argmax(1)
    return TAB[pick, h], TAB[live, h], unsure.mean(), TAB[ridge.argmax(1), h].mean()


best_w, best = 0.0, -1e9
for wmix in (0.0, 0.15, 0.3, 0.6, 1.0):
    s, base, share, alone = score_rec(2, wmix)
    print(
        f"{mouse} rec 2 w={wmix:g}: mix {s.mean():.2f} live {base.mean():.2f} "
        f"delta {s.mean()-base.mean():+.2f} unsure {share:.2f} ridge-alone {alone:.2f}",
        flush=True,
    )
    if s.mean() > best:
        best, best_w = float(s.mean()), wmix

base, alt = [], []
for j in (3, 4):
    s, b, share, alone = score_rec(j, best_w)
    base.append(b)
    alt.append(s)
    print(
        f"{name} {mouse} rec {j}: live {b.mean():.2f} mix {s.mean():.2f} "
        f"delta {s.mean()-b.mean():+.2f} ridge-alone {alone:.2f}",
        flush=True,
    )
base, alt = np.concatenate(base), np.concatenate(alt)
d = alt - base
print(
    f"{name} {mouse} HELD w={best_w:g}: live {base.mean():.2f} mix {alt.mean():.2f} "
    f"delta {d.mean():+.2f} +- {d.std(ddof=1)/np.sqrt(len(d)):.2f}"
)
print("done")
