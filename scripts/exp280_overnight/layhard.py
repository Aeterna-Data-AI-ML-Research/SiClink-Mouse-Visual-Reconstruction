"""EXP280: hard layout constraint on the font-character pick.

Same setup as gatecls.py: 343 check characters, truth and near relatives struck.
Arms, official OCF against the true picture:
- fit alone
- fit + parts (w=1)
- hard layout: among candidates whose layout equals the classifier's top layout, take the best fit
- hard layout only when the classifier's z-scored margin is at least G

usage: layhard.py mouse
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
pred_lay = cls[raw_l.argmax(1)]
zmargin = np.sort(sc, 1)[:, -1] - np.sort(sc, 1)[:, -2]
for arr in (A, B):
    for L_ in ("beside", "above", "enclosing"):
        cnt = Counter(arr[:N][trn_ok & (lay[:N] == L_)])
        keep = [k_ for k_, v in cnt.items() if v >= 8 and k_]
        rows = np.flatnonzero(trn_ok & (lay[:N] == L_) & np.isin(arr[:N], keep))
        if len(keep) < 3 or len(rows) < 60:
            continue
        cls_p, _, sc_p = clf(arr, rows, k=200)
        for j, c_ in enumerate(cls_p):
            term[:, (lay == L_) & (arr == c_)] += sc_p[:, [j]]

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
j1 = (fit + term).argmax(1)
# hard layout
fit_h = fit.copy()
for i in range(len(held)):
    fit_h[i, lay != pred_lay[i]] = -1e9
j2 = fit_h.argmax(1)
s0 = ocf(pic(j0), Timg, workers=2)
s1 = ocf(pic(j1), Timg, workers=2)
s2 = ocf(pic(j2), Timg, workers=2)
acc_lay = float(np.mean(pred_lay == lay[held]))
print(f"{m}: layout classifier right {acc_lay:.3f} | zmargin p50 {np.median(zmargin):.2f}")
print(f"  fit alone {s0.mean():.2f} | fit+parts {s1.mean():.2f} ({s1.mean()-s0.mean():+.2f}) | hard layout {s2.mean():.2f} ({s2.mean()-s0.mean():+.2f} +- {(s2-s0).std()/np.sqrt(len(s2)):.2f})")
print(f"  hard layout, layout right subset: n={int((pred_lay==lay[held]).sum())} delta {(s2-s0)[pred_lay==lay[held]].mean():+.2f}")
print(f"  hard layout, layout wrong subset: n={int((pred_lay!=lay[held]).sum())} delta {(s2-s0)[pred_lay!=lay[held]].mean():+.2f}")
for G in (0.5, 1.0, 1.5):
    use = zmargin >= G
    s = np.where(use, s2, s0)
    d = s - s0
    print(f"  hard gate z>={G:g}: open {int(use.sum())} score {s.mean():.2f} delta {d.mean():+.2f} +- {d.std()/np.sqrt(len(d)):.2f}")
print("done")
