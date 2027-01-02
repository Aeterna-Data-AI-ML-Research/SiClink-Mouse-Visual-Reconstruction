"""EXP280: linear re-rank of the Task 3 top 5 on uncertain rehearsal trials.

Trained on recordings 1-2, judged on recordings 3-4. Features of a candidate are
its log posterior, its certainty gap, and its expected official score against the
other top candidates. The live pick is kept unless the re-rank margin clears a
threshold chosen on the training recordings. Official OCF table, full hidden set.

usage: t3rank.py
"""
from pathlib import Path

import numpy as np

OUT = Path("/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2")
TAB = np.load("/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp252_neuroclip_t3/table2.npy").astype("f4")
G = 2748
hidden = lambda m, j: np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[: int(0.2 * G)])


def pack(name, mouse, j):
    h = hidden(mouse, j)
    P = np.load(OUT / f"ctx_{name}_{mouse}_{j}.npy").astype("f4")[G:]
    P = np.maximum(P, 0)
    P /= P.sum(1, keepdims=True)
    live = P.argmax(1)
    k = np.flatnonzero(P.max(1) <= 0.5)
    if len(k):
        live[k] = (P[k] @ TAB.T).argmax(1)
    top = np.argsort(-P, 1)[:, :5]
    post = np.take_along_axis(P, top, 1)
    # expected score of each top candidate against the top-5 posterior mass
    mass = post / post.sum(1, keepdims=True)
    exp = np.einsum("nk,nkl->nl", mass, TAB[top[:, :, None], top[:, None, :]])
    gap = post[:, :1] - post
    feat = np.stack([np.log(post + 1e-9), gap, exp / 100.0, mass], -1)
    y = (top == h[:, None]).astype("f4")
    return h, live, top, feat, y, P.max(1)


def fit(feat, y, steps=400, lr=0.2):
    # feat (N, 5, F), y one-hot or zero if truth outside top 5
    w = np.zeros(feat.shape[-1], "f8")
    use = y.sum(1) > 0
    X, Y = feat[use], y[use]
    for _ in range(steps):
        s = X @ w
        s -= s.max(1, keepdims=True)
        e = np.exp(s)
        p = e / e.sum(1, keepdims=True)
        g = np.einsum("nk,nkf->f", p - Y, X) / len(X)
        w -= lr * g
    return w


def apply(live, top, feat, w, margin):
    s = feat @ w
    pick = s.argmax(1)
    best = s.max(1)
    second = np.partition(s, -2, axis=1)[:, -2]
    out = live.copy()
    take = (best - second) >= margin
    out[take] = top[np.arange(len(top)), pick][take]
    return out, take


for name, mouse in (("b33w", "mice1"), ("b24w", "mice2")):
    tr = [pack(name, mouse, j) for j in (1, 2)]
    feat = np.concatenate([t[3] for t in tr])
    y = np.concatenate([t[4] for t in tr])
    w = fit(feat, y)
    print(mouse, "weights", np.round(w, 3), "train trials with truth in top5", int((y.sum(1) > 0).sum()), flush=True)
    best_m, best = 0.0, -1e9
    for margin in (0.0, 0.2, 0.5, 1.0, 2.0):
        sc = []
        for h, live, top, feat_j, yj, cert in tr:
            pick, take = apply(live, top, feat_j, w, margin)
            sc.append(TAB[pick, h].mean())
        m = float(np.mean(sc))
        print(f"   train margin {margin:g}: {m:.2f}")
        if m > best:
            best, best_m = m, margin
    base, alt, takes = [], [], []
    for j in (3, 4):
        h, live, top, feat_j, yj, cert = pack(name, mouse, j)
        pick, take = apply(live, top, feat_j, w, best_m)
        base.append(TAB[live, h])
        alt.append(TAB[pick, h])
        takes.append(take)
        print(
            f"{name} {mouse} rec {j}: live {TAB[live, h].mean():.2f} rerank {TAB[pick, h].mean():.2f} "
            f"changed {take.mean():.3f}",
            flush=True,
        )
    base, alt = np.concatenate(base), np.concatenate(alt)
    d = alt - base
    print(
        f"{name} {mouse} HELD margin {best_m:g}: live {base.mean():.2f} rerank {alt.mean():.2f} "
        f"delta {d.mean():+.2f} +- {d.std(ddof=1)/np.sqrt(len(d)):.2f} changed {np.concatenate(takes).mean():.3f}"
    )
print("done")
