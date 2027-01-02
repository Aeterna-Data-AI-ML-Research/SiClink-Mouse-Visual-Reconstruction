"""EXP280: layout/part reading as a gated replacement of the best-fitting font character.

Check characters of recording 6, 5 repeats. Candidates: font characters with a known structure.
True character and near relatives (ink overlap above .5) struck out, as in compdec2.py.
Official OCF of the chosen picture against the true picture.

Arms:
- fit alone
- fit + layout/parts (w=1), the EXP278 setting
- gated: use fit+parts only when the layout classifier's margin is at least G, otherwise fit alone
G is reported at 0.5, 1.0, 1.5. The out-of-fold rule is: keep a gate only if it beats fit alone
by more than two standard errors AND does not lose on the beside/above subset.

usage: gatecls.py mouse
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts/exp276_pairtrue"))
from ocfmp import ocf

m = sys.argv[1]
U = Path("/tmp/siclink262/up_bd")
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
b, l, f = np.load(U / f"b_{m}.npz"), np.load(U / f"lin_{m}.npz"), np.load(U / f"f_{m}_6.npz")
mu = f["tr"].astype("f4").mean(1)
held = b["held"]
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
    raw = ((mu[held] - c) / sd) @ V @ W
    return cls, raw, zs(raw)


term = np.zeros((len(held), NB), "f4")
rows = np.flatnonzero(trn_ok & np.isin(lay[:N], ["whole", "beside", "above", "enclosing"]))
cls, raw_l, sc = clf(lay, rows)
for j, c_ in enumerate(cls):
    term[:, lay == c_] += sc[:, [j]]
# layout margin: best minus second
part = np.sort(raw_l, 1)
margin = part[:, -1] - part[:, -2]
for arr in (A, B):
    for L_ in ("beside", "above", "enclosing"):
        cnt = Counter(arr[:N][trn_ok & (lay[:N] == L_)])
        keep = [k_ for k_, v in cnt.items() if v >= 8 and k_]
        rows = np.flatnonzero(trn_ok & (lay[:N] == L_) & np.isin(arr[:N], keep))
        if len(keep) < 3 or len(rows) < 60:
            continue
        cls, _, sc = clf(arr, rows, k=200)
        for j, c_ in enumerate(cls):
            term[:, (lay == L_) & (arr == c_)] += sc[:, [j]]

H, noise, one, lin, off = b["H"].astype("f8"), b["noise"].astype("f8"), b["one"].astype("f8"), l["lin"].astype("f8"), l["off"].astype("f8")
nz = np.abs(lin).sum(0) > 0
Zh = f["tr"][held].mean(1).astype("f8") @ lin[:, nz]
O = one[:, nz]
s_ = ((Zh - Zh.mean(0)) * (O - O.mean(0))).sum(0) / ((Zh - Zh.mean(0)) ** 2).sum(0)
t_ = O.mean(0) - s_ * Zh.mean(0)
L0 = np.linalg.cholesky(np.linalg.inv(H @ H.T + np.diag(noise**2 / 5)))
X = ((b["P"][:NB].astype("f8") @ L0)[:, nz]).astype("f4")
zi = np.load(U / "b_img.npz")
pk = zi["bits"][:NB]
POP = np.array([bin(i).count("1") for i in range(256)], "u1")
ink = POP[pk].sum(1, dtype="i4").astype("f4")
Yh = np.tile(off, (len(held), 1))
Yh[:, nz] = s_ * (mu[held].astype("f8") @ lin[:, nz]) + t_
fit = (Yh @ L0)[:, nz].astype("f4") @ X.T - 0.5 * (X**2).sum(1)
fit[:, code <= 0] = -1e9
for i, c in enumerate(held):
    inter = POP[pk & pk[c]].sum(1, dtype="i4")
    fit[i, inter / (ink + ink[c] - inter + 1e-9) > 0.5] = -1e9

pic = lambda j: np.unpackbits(pk[j], axis=1).reshape(-1, 64, 64) * np.uint8(255)
Timg = pic(held)
j0 = fit.argmax(1)
j1 = (fit + 1.0 * term).argmax(1)
s0 = ocf(pic(j0), Timg, workers=2)
s1 = ocf(pic(j1), Timg, workers=2)
print(f"{m}: n={len(held)} fit alone {s0.mean():.2f} | fit+parts {s1.mean():.2f} | delta {s1.mean()-s0.mean():+.2f} +- {(s1-s0).std()/np.sqrt(len(held)):.2f}")
print(f"  layout margin mean {margin.mean():.2f}  p50 {np.median(margin):.2f}")
for G in (0.5, 1.0, 1.5, 2.0):
    use = margin >= G
    j = np.where(use, j1, j0)
    s = np.where(use, s1, s0)
    d = s - s0
    print(
        f"  gate {G:g}: open {int(use.sum())}/{len(held)}  score {s.mean():.2f}  delta {d.mean():+.2f} +- {d.std()/np.sqrt(len(d)):.2f}  "
        f"open-subset delta {(s1[use]-s0[use]).mean() if use.any() else 0:+.2f}"
    )
# also report the complement: where the gate is shut, would parts have helped?
print("done")
