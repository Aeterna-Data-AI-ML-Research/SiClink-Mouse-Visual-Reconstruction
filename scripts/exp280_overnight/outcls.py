"""EXP280: layout and part reading on the out arm, official OCF.

Check characters of recording 6, 5 repeats. The true character, near relatives
(ink overlap above .5), and every candidate that shares the true character's first
or second part are struck. That is the novel-glyph analogue: the parts of the
answer are not in the candidate list as the true halves.

Arms: fit alone, and fit + layout/parts at w=1, the EXP278 setting.
A gain on this arm would still be a check-character result, not a leaderboard claim.

usage: outcls.py mouse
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

# relatives
for i, c in enumerate(held):
    inter = POP[pk & pk[c]].sum(1, dtype="i4")
    fit[i, inter / (ink + ink[c] - inter + 1e-9) > 0.5] = -1e9
    fit[i, c] = -1e9

fit_out = fit.copy()
n_share = []
for i, c in enumerate(held):
    lay_c, a_c, b_c = lay[c], A[c], B[c]
    share = np.zeros(NB, bool)
    if a_c:
        share |= A == a_c
    if b_c:
        share |= B == b_c
    # only strike shared parts of the same layout; a part name can recur in another layout
    share &= lay == lay_c
    fit_out[i, share] = -1e9
    n_share.append(int(share.sum()))

pic = lambda j: np.unpackbits(pk[j], axis=1).reshape(-1, 64, 64) * np.uint8(255)
Timg = pic(held)


def score(F, tag):
    j0 = F.argmax(1)
    j1 = (F + term).argmax(1)
    s0 = ocf(pic(j0), Timg, workers=2)
    s1 = ocf(pic(j1), Timg, workers=2)
    d = s1 - s0
    print(
        f"{m} {tag}: n={len(held)} fit {s0.mean():.2f} | fit+parts {s1.mean():.2f} | "
        f"delta {d.mean():+.2f} +- {d.std()/np.sqrt(len(d)):.2f} | changed {(j0!=j1).mean():.2f}",
        flush=True,
    )
    return s0, s1


print(m, "shared-part candidates struck, median", float(np.median(n_share)), flush=True)
score(fit, "relatives struck")
score(fit_out, "out arm, own parts struck")
print("done")
