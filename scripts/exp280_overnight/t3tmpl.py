"""EXP280: re-rank the Task 3 top 5 by similarity to labelled repeats of each candidate.

Rehearsal of the locked decode (b33w / b24w): the fourth stored repeat of 549 characters
is hidden; the other repeats of that recording, and every repeat of the other recordings,
keep their labels. Query = features of the hidden repeat. Templates use labelled trials only.

Baseline is the live rule in pack7.choose: the likeliest character above 50% certainty,
otherwise the character with the best expected official score.

Arms, official OCF table, all 4 recordings, both mice:
- live rule
- among the top 5, highest cosine to the candidate's labelled repeats in this recording
- among the top 5, highest cosine to the candidate's repeats in the other recordings
- live score mixed with each cosine, weight chosen on recordings 1-2 and scored on 3-4

usage: t3tmpl.py
"""
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts/exp252_neuroclip_t3"))
import v10_blocks as B

OUT = Path("/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2")
X2 = Path("/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp252_neuroclip_t3")
DATA = Path("/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset")
G = 2748
TAB = np.load(X2 / "table2.npy").astype("f4")
hidden = lambda m, j: np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[: int(0.2 * G)])


def live(P):
    P = np.maximum(P.astype("f4"), 0)
    P /= P.sum(1, keepdims=True)
    c = P.argmax(1)
    k = np.flatnonzero(P.max(1) <= 0.5)
    if len(k):
        c[k] = (P[k] @ TAB.T).argmax(1)
    return c, P


def session(mouse, j, nu):
    raw = dict(np.load(DATA / f"train/{mouse}/session{j}.npz"))
    x = B.extract_trial_features(raw, nu, "rc12", "pow75")[0].astype("f4")
    mu, sd = x.mean(0), x.std(0)
    sd = np.where(sd < 1e-3, 1, sd)
    x = ((x - mu) / sd).reshape(len(x), -1)
    tgt = raw["target"]
    order = np.argsort(tgt, kind="stable")
    counts = np.bincount(tgt, minlength=G)
    assert counts.min() == 4 and counts.max() == 4, (mouse, j, counts.min(), counts.max())
    by = order.reshape(G, 4)
    assert np.all(tgt[by] == np.arange(G)[:, None])
    return x, by


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-6)


def zrows(a):
    return (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-6)


for name, mouse, nu in (("b33w", "mice1", 134), ("b24w", "mice2", 78)):
    feats, groups = {}, {}
    for j in range(1, 5):
        feats[j], groups[j] = session(mouse, j, nu)
        print(f"{mouse} session {j} features {feats[j].shape}", flush=True)
    held = {j: {} for j in range(1, 5)}
    for j in range(1, 5):
        h = hidden(mouse, j)
        rawP = np.load(OUT / f"ctx_{name}_{mouse}_{j}.npy").astype("f4")[G:]
        base, P = live(rawP)
        q = unit(feats[j][groups[j][h, 3]])
        # this recording: mean of the labelled repeats (all but repeat 3 of hidden characters)
        same = np.zeros((G, feats[j].shape[1]), "f4")
        hide = np.zeros(G, bool)
        hide[h] = True
        for c in range(G):
            idx = groups[j][c, :3] if hide[c] else groups[j][c]
            same[c] = feats[j][idx].mean(0)
        same = unit(same)
        other = np.zeros_like(same)
        for s in range(1, 5):
            if s == j:
                continue
            for c in range(G):
                other[c] += feats[s][groups[s][c]].mean(0)
        other = unit(other)
        top = np.argsort(-P, 1)[:, :5]
        post = np.take_along_axis(np.log(P + 1e-9), top, 1)
        cos_s = np.einsum("nd,nkd->nk", q, same[top])
        cos_o = np.einsum("nd,nkd->nk", q, other[top])
        # template alone over the whole gallery, diagnostic
        alone_s = (q @ same.T).argmax(1)
        alone_o = (q @ other.T).argmax(1)
        sc = {
            "live": TAB[base, h],
            "top5_same": TAB[top[np.arange(len(h)), cos_s.argmax(1)], h],
            "top5_other": TAB[top[np.arange(len(h)), cos_o.argmax(1)], h],
            "alone_same": TAB[alone_s, h],
            "alone_other": TAB[alone_o, h],
        }
        print(
            f"{name} {mouse} rec {j}: live {sc['live'].mean():.2f}  "
            f"top5-same {sc['top5_same'].mean():.2f}  top5-other {sc['top5_other'].mean():.2f}  "
            f"alone-same {sc['alone_same'].mean():.2f}  alone-other {sc['alone_other'].mean():.2f}  "
            f"live-right {100*(base==h).mean():.1f}%",
            flush=True,
        )
        mixes = {}
        for tag, cos in (("same", cos_s), ("other", cos_o)):
            for w in (0.25, 0.5, 1.0, 2.0):
                pick = top[np.arange(len(h)), (zrows(post) + w * zrows(cos)).argmax(1)]
                mixes[(tag, w)] = TAB[pick, h]
                print(f"   mix {tag} w={w:g}: {mixes[(tag, w)].mean():.2f}  delta {mixes[(tag, w)].mean()-sc['live'].mean():+.2f}")
        held[j] = {"live": sc["live"], "mixes": mixes, "h": h}
    # weight chosen on recordings 1-2, judged on 3-4
    for tag in ("same", "other"):
        best_w, best_s = None, -1e9
        for w in (0.25, 0.5, 1.0, 2.0):
            s = np.mean([held[j]["mixes"][(tag, w)].mean() for j in (1, 2)])
            if s > best_s:
                best_s, best_w = s, w
        judge = np.concatenate([held[j]["mixes"][(tag, best_w)] for j in (3, 4)])
        base = np.concatenate([held[j]["live"] for j in (3, 4)])
        d = judge - base
        print(
            f"{name} {mouse} HELD {tag}: w={best_w:g} chosen on rec 1-2 ({best_s:.2f}); "
            f"rec 3-4 live {base.mean():.2f} mix {judge.mean():.2f} delta {d.mean():+.2f} +- {d.std(ddof=1)/np.sqrt(len(d)):.2f}"
        )
print("done")
