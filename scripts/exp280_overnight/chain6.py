"""EXP280: grow session 6 chains from residual edge matches, with short-window pairs preferred.

Training trials only. Character means are subtracted. A link is kept when the match is
reciprocal, or when both trials are short and the match is reciprocal among short trials.
Chains use each trial once. Score of a recovered order: residual correlation of neighbours,
and the share of short trials whose stored... no, stored order is not the presentation order.
The check is neighbour correlation against a shuffle, and whether short trials sit next to
another short trial more often than chance.

usage: chain6.py mouse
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
short = (7499 - last) >= 79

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
    return (X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-6)).astype("f4")


S, E, R = unit(start), unit(end), unit(full)

# best successor and predecessor, blocked
succ = np.full(n, -1, int)
pred = np.full(n, -1, int)
ss = np.full(n, -2, "f4")
ps = np.full(n, -2, "f4")
BS = 400
for a in range(0, n, BS):
    b = min(a + BS, n)
    C = E[a:b] @ S.T
    C[np.arange(b - a), np.arange(a, b)] = -2
    succ[a:b] = C.argmax(1)
    ss[a:b] = C.max(1)
    C2 = S[a:b] @ E.T
    C2[np.arange(b - a), np.arange(a, b)] = -2
    pred[a:b] = C2.argmax(1)
    ps[a:b] = C2.max(1)
recip = pred[succ] == np.arange(n)
print(m, "reciprocal", float(recip.mean()), "short", int(short.sum()), flush=True)

# candidate links: reciprocal, score at least the median reciprocal score
keep = recip & (ss >= np.median(ss[recip]))
# prefer short-short reciprocal links even if the unrestricted match disagrees
idx = np.flatnonzero(short)
Cs = E[idx] @ S[idx].T
np.fill_diagonal(Cs, -2)
s_succ = idx[Cs.argmax(1)]
Cs2 = S[idx] @ E[idx].T
np.fill_diagonal(Cs2, -2)
s_pred = idx[Cs2.argmax(1)]
pos = {int(t): k for k, t in enumerate(idx)}
s_recip = np.array([s_succ[pos[int(p)]] == t for t, p in zip(idx, s_pred)])
print(m, "short reciprocal", float(s_recip.mean()), "n", int(s_recip.sum()), flush=True)

# build successor array: short reciprocal first, then other reciprocal
nxt = np.full(n, -1, int)
prv = np.full(n, -1, int)


def link(a, b):
    if a == b or nxt[a] >= 0 or prv[b] >= 0:
        return False
    # refuse a cycle
    x = b
    seen = 0
    while x >= 0 and seen < n:
        if x == a:
            return False
        x = nxt[x]
        seen += 1
    nxt[a] = b
    prv[b] = a
    return True


order_short = np.argsort(-Cs.max(1))
for k in order_short:
    if s_recip[k]:
        link(int(s_pred[k]), int(idx[k]))
# unrestricted reciprocal, strongest first
for i in np.argsort(-ss):
    if keep[i]:
        link(int(i), int(succ[i]))

# neighbour residual correlation along recovered links
ii = np.flatnonzero(nxt >= 0)
corr = (R[ii] * R[nxt[ii]]).sum(1)
rng = np.random.default_rng(0)
sh = rng.permutation(n)
sh_corr = (R * R[sh]).sum(1)
both_short = short[ii] & short[nxt[ii]]
print(
    f"{m} links {len(ii)}  neighbour corr {corr.mean():+.4f}  shuffle {sh_corr.mean():+.4f}  "
    f"short-short links {int(both_short.sum())}  "
    f"short trials with a recovered neighbour {((nxt >= 0) | (prv >= 0))[short].mean():.3f}"
)
# chain lengths
heads = np.flatnonzero(prv < 0)
lens = []
for h0 in heads:
    L, x = 1, h0
    while nxt[x] >= 0:
        x = nxt[x]
        L += 1
        if L > n:
            break
    lens.append(L)
lens = np.array(lens)
print(m, "chains", len(lens), "median length", float(np.median(lens)), "max", int(lens.max()), "trials in chains of 5+", int(lens[lens >= 5].sum()))
np.savez(f"/tmp/siclink280/chain6_{m}.npz", nxt=nxt, prv=prv, short=short)
print("done")
