"""EXP280: can a layout/part reading of the response pick a better pair picture than the two-stage consensus?

The January 1 consensus-pair rule lost 5.7 OCF per changed shape on the leaderboard. This test asks a different
question: among the 12 pair pictures already kept by the networks (stage2), does a classifier of layout and parts,
trained without the check characters, choose a picture closer to the truth?

Check characters with a clean cut only (the pairtrue set). Official OCF is already stored in stage2_*_n100.npz
for those 12 pictures against the true picture. Two arms: 'in' (own halves in the stock) and 'out' (own halves struck).
The 'out' arm is the one that matters for novel glyphs.

usage: paircls.py mouse
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts/exp276_pairtrue"))

m = sys.argv[1]
U = Path("/tmp/siclink262/up_bd")
CL = R / "runs/exp262/cloud17"
T = Path("/tmp/siclink262")
N, NB = 2748, 2748 + 26880
code = np.load("/tmp/siclink262/base_codes.npz")["code"][:NB]
ids = {}
for line in open("/tmp/siclink262/dl_ids/ids.txt", encoding="utf-8"):
    f = line.rstrip("\n").split("\t")
    if len(f) >= 3 and f[0].startswith("U+"):
        ids[int(f[0][2:], 16)] = f[2].split("[")[0]
OPS = "⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻"


def parse(s):
    if not s or s[0] not in OPS:
        return ("whole", s[:1], "")
    out, i = [], 1
    for _ in range(3 if s[0] in "⿲⿳" else 2):
        j, need = i, 1
        while need and j < len(s):
            need += (2 if s[j] in "⿲⿳" else 1) if s[j] in OPS else 0
            need -= 1
            j += 1
        out.append(s[i:j])
        i = j
    return (
        "beside" if s[0] in "⿰⿲" else "above" if s[0] in "⿱⿳" else "enclosing" if s[0] in "⿴⿵⿶⿷⿸⿹⿺" else "other",
        out[0],
        out[-1],
    )


lab = [parse(ids.get(int(c), "")) if c > 0 else ("?", "", "") for c in code]
lay = np.array([x[0] for x in lab])
A = np.array([x[1] for x in lab])
B = np.array([x[2] for x in lab])

b = np.load(U / f"b_{m}.npz")
f = np.load(U / f"f_{m}_6.npz")
held = b["held"]
mu = f["tr"].astype("f4").mean(1)
trn_ok = np.ones(N, bool)
trn_ok[held] = False
trn_ok &= code[:N] > 0
zs = lambda a: (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-9)


def clf(y, rows, k=300):
    cls, yi = np.unique(y[rows], return_inverse=True)
    X0 = mu[rows]
    c = X0.mean(0)
    sd = X0.std(0) + 1e-6
    Xn = (X0 - c) / sd
    _, s, Vt = np.linalg.svd(Xn, full_matrices=False)
    k = min(k, len(rows) // 3)
    V = Vt[:k].T
    Z = Xn @ V
    Y = np.eye(len(cls))[yi]
    Y = Y - Y.mean(0)
    W = np.linalg.solve(Z.T @ Z + 0.1 * (s[:k] ** 2).mean() * np.eye(k), Z.T @ Y)
    return cls, zs(((mu[held] - c) / sd) @ V @ W)


# classifier scores for every check character, then mapped onto the pairtrue subset
rows = np.flatnonzero(trn_ok & np.isin(lay[:N], ["whole", "beside", "above", "enclosing"]))
cls_l, sc_l = clf(lay, rows)
part_maps = []
for arr in (A, B):
    for L_ in ("beside", "above", "enclosing"):
        cnt = Counter(arr[:N][trn_ok & (lay[:N] == L_)])
        keep = [k_ for k_, v in cnt.items() if v >= 8 and k_]
        rows = np.flatnonzero(trn_ok & (lay[:N] == L_) & np.isin(arr[:N], keep))
        if len(keep) < 3 or len(rows) < 60:
            continue
        part_maps.append((arr, L_, clf(arr, rows, k=200)))

p = np.load(T / f"pairtrue_{m}_n100.npz")
st = np.load(T / f"stage2_{m}_n100.npz")
draw = np.load(T / f"mbrpair_{m}.npz")["s_draw"]
sel = p["sel"]
n = len(sel)
held_pos = {int(c): i for i, c in enumerate(held)}
row = np.array([held_pos[int(held[j])] for j in sel])  # pairtrue sel indexes the held list

zi = np.load(U / "b_img.npz")
base = np.unpackbits(zi["bits"][:NB], axis=1).reshape(-1, 64, 64)
z = np.load(CL / "hv_index.npz")
side, src, cutp = z["side"], z["src"], z["cut"]
g = np.arange(64)
x = np.where((side < 2)[:, None, None], (np.unpackbits(zi["bits"][src], axis=1).reshape(-1, 64, 64)), (np.unpackbits(zi["bits"][src], axis=1).reshape(-1, 64, 64)).transpose(0, 2, 1))
mask = np.where((side % 2 == 0)[:, None], g[None] < cutp[:, None], g[None] >= cutp[:, None])
Simg = x * mask[:, None, :].astype("u1")
Simg = np.where((side < 2)[:, None, None], Simg, Simg.transpose(0, 2, 1))
del x

# 16x16 pooled ink of every font character, for nearest-neighbour labels of pair pictures
font = base.copy()
pool = font.reshape(NB, 16, 4, 16, 4).mean((2, 4)).reshape(NB, 256).astype("f4")
ok_font = code > 0


def labels_of(pics):
    q = pics.reshape(len(pics), 16, 4, 16, 4).mean((2, 4)).reshape(len(pics), 256).astype("f4")
    # cosine to font characters with a known code
    qn = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-6)
    pn = pool[ok_font] / (np.linalg.norm(pool[ok_font], axis=1, keepdims=True) + 1e-6)
    nn = (qn @ pn.T).argmax(1)
    idx = np.flatnonzero(ok_font)[nn]
    return lay[idx], A[idx], B[idx]


def term_of(pics, r):
    L, a, bb = labels_of(pics)
    t = np.zeros(len(pics), "f4")
    for j, c_ in enumerate(cls_l):
        t[L == c_] += sc_l[r, j]
    for arr, L_, (cls, sc) in part_maps:
        hit = L == L_
        for j, c_ in enumerate(cls):
            t[hit & (arr_of(arr, a, bb) == c_)] += sc[r, j]
    return t


def arr_of(arr, a, bb):
    return a if arr is A else bb


def report(name, scores, base_scores):
    d = scores - base_scores
    se = d.std() / np.sqrt(len(d))
    print(f"  {name}: {scores.mean():.2f}  delta {d.mean():+.2f} +- {se:.2f}  better {np.mean(d > 0):.2f}  n={len(d)}")


print(f"{m}: {n} check characters with a clean cut; pair re-rank by layout/parts")
for arm in ("in", "out"):
    o = st[f"o_{arm}"]
    fit = np.take_along_axis(st[f"fit_{arm}"], o, 1)
    ocf12 = st[f"st_{arm}"]
    G = st[f"G_{arm}"]
    cons = ocf12[np.arange(n), G.mean(2).argmax(1)]
    fitbest = ocf12[:, 0]  # kept in fit order? stage2 stores kept in argsort fit, so column 0 is best fit
    # confirm: o is argsort of fit, column 0 should be highest fit among kept
    pics = np.maximum(Simg[p[f"a_{arm}"][np.arange(n)[:, None], o]], Simg[p[f"b_{arm}"][np.arange(n)[:, None], o]])
    terms = np.zeros((n, 12), "f4")
    for i in range(n):
        terms[i] = term_of(pics[i], row[i])
    print(f"{m} arm {arm}: drawing {draw.mean():.2f} | consensus {cons.mean():.2f} | best-fit pair {fitbest.mean():.2f} | oracle of 12 {ocf12.max(1).mean():.2f}")
    report("consensus vs drawing", cons, draw)
    for w in (0.5, 1.0, 2.0):
        pick = (zs(fit) + w * zs(terms)).argmax(1)
        sc = ocf12[np.arange(n), pick]
        report(f"fit+parts w={w:g} vs consensus", sc, cons)
        report(f"fit+parts w={w:g} vs drawing", sc, draw)
    pick = terms.argmax(1)
    sc = ocf12[np.arange(n), pick]
    report("parts only vs consensus", sc, cons)
    # gate: use parts pick only when its part-term lead over the consensus picture is above a threshold chosen before looking? report a few
    cons_k = G.mean(2).argmax(1)
    for thr in (0.5, 1.0, 1.5):
        pick = np.where(terms.max(1) - terms[np.arange(n), cons_k] >= thr, terms.argmax(1), cons_k)
        sc = ocf12[np.arange(n), pick]
        report(f"parts gate {thr:g} vs consensus", sc, cons)
        report(f"parts gate {thr:g} vs drawing", sc, draw)

np.savez(f"/tmp/siclink280/paircls_{m}.npz", sel=sel)
print("done")
