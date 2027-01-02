"""EXP280: does each check-character repeat prefer its own 1-pixel shift?

Task 4 idea left untested in the EXP262 report: eye position, each repeat its
own shift. Pool /tmp/siclink260/exp280shift.npz holds the 2748 training pictures
and, from index 2748, 343 held characters times 9 shifts, order
for dy in (-1, 0, 1) for dx in (-1, 0, 1). Responses were predicted by
fastpred.py into e_{mouse}_6_e280shift.npz.

This script does not draw and does not call OCF. It only asks whether the five
measured repeats of one character match different shifted predictions. A real
per-repeat shift must beat two nulls: (1) picking the luckiest of 9 shifts of a
wrong character, and (2) the disagreement expected when every repeat sees the
same mean response plus its own noise.

usage: shiftfit.py mouse
"""
import sys

import numpy as np

m = sys.argv[1]
T = "/tmp/siclink260"
N = 2748
SH = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
CENTRE = 4

e = np.load(f"{T}/e_{m}_6_e280shift.npz")
f = np.load(f"{T}/f_{m}_6.npz")
held = e["held"]
assert len(held) == 343
W = e["W"].astype("f4")
pred = e["pred"].astype("f4")
Y = f["tr"].astype("f4")[held]  # (343, 5, units)
assert Y.shape[0] == 343 and Y.shape[1] == 5

# whitened, then unit-centred, for correlation
def whiten(a):
    z = a @ W
    z = z - z.mean(-1, keepdims=True)
    n = np.linalg.norm(z, axis=-1, keepdims=True) + 1e-9
    return z / n

Pw = whiten(pred[N:].reshape(343, 9, -1))  # (343, 9, d)
Yw = whiten(Y)  # (343, 5, d)
# corr[c, r, s]
corr = np.einsum("crd,csd->crs", Yw, Pw)

# also the 5-repeat mean
Mw = whiten(Y.mean(1))
corr_mean = np.einsum("cd,csd->cs", Mw, Pw)

best = corr.argmax(-1)  # (343, 5)
best_mean = corr_mean.argmax(-1)
gain_own = corr.max(-1) - corr[:, :, CENTRE]  # (343, 5)

# selection null: each repeat against the 9 shifts of the next held character
nxt = np.roll(np.arange(343), -1)
corr_wrong = np.einsum("crd,csd->crs", Yw, Pw[nxt])
gain_wrong = corr_wrong.max(-1) - corr_wrong[:, :, CENTRE]

# transfer: shift chosen by the other four repeats, scored on the left-out repeat
gain_xfer = np.zeros((343, 5), "f4")
for r in range(5):
    others = Mw_others = whiten(np.delete(Y, r, axis=1).mean(1))
    pick = np.einsum("cd,csd->cs", others, Pw).argmax(-1)
    gain_xfer[:, r] = corr[np.arange(343), r, pick] - corr[:, r, CENTRE]

# split-half agreement of the preferred shift
h1 = whiten(Y[:, :3].mean(1))
h2 = whiten(Y[:, 3:].mean(1))
p1 = np.einsum("cd,csd->cs", h1, Pw).argmax(-1)
p2 = np.einsum("cd,csd->cs", h2, Pw).argmax(-1)

# profile agreement: correlation of the 9-shift score vectors across repeats
def profile_corr(C):
    # C: (343, 5, 9)
    X = C - C.mean(-1, keepdims=True)
    X = X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-9)
    # mean over the 10 repeat pairs
    vals = []
    for i in range(5):
        for j in range(i + 1, 5):
            vals.append((X[:, i] * X[:, j]).sum(-1))
    return np.stack(vals, 1)

obs_pc = profile_corr(corr)

# noise null: same character mean, residuals shuffled across the 5 repeats
rng = np.random.default_rng(280)
resid = Y - Y.mean(1, keepdims=True)
null_pc = []
null_agree = []
null_gain = []
for _ in range(40):
    Ys = Y.mean(1, keepdims=True) + resid[:, rng.permutation(5)]
    # permutation of residual slots keeps each residual once; also add a fresh signless draw
    Cs = np.einsum("crd,csd->crs", whiten(Ys), Pw)
    null_pc.append(profile_corr(Cs).mean())
    bs = Cs.argmax(-1)
    agree = []
    for i in range(5):
        for j in range(i + 1, 5):
            agree.append((bs[:, i] == bs[:, j]).mean())
    null_agree.append(float(np.mean(agree)))
    null_gain.append(float((Cs.max(-1) - Cs[:, :, CENTRE]).mean()))

obs_agree = []
for i in range(5):
    for j in range(i + 1, 5):
        obs_agree.append(float((best[:, i] == best[:, j]).mean()))

# population preferred shift of the 5-repeat mean
dy = np.array([s[0] for s in SH])
dx = np.array([s[1] for s in SH])

def se(a):
    a = np.asarray(a, "f8").ravel()
    return a.std(ddof=1) / np.sqrt(len(a))

print(f"{m}: check characters {len(held)}, repeats 5, shifts 9")
print(f"  5-repeat mean prefers centre: {(best_mean == CENTRE).mean():.3f}  mean shift dy {dy[best_mean].mean():+.3f} dx {dx[best_mean].mean():+.3f}")
print(f"  5-repeat mean corr centre {corr_mean[:, CENTRE].mean():.4f}  best {corr_mean.max(-1).mean():.4f}  gain {(corr_mean.max(-1) - corr_mean[:, CENTRE]).mean():+.4f} +- {se(corr_mean.max(-1) - corr_mean[:, CENTRE]):.4f}")
print(f"  single repeat prefers centre: {(best == CENTRE).mean():.3f}")
print(f"  own-shift corr gain {gain_own.mean():+.4f} +- {se(gain_own):.4f}   wrong-character selection null {gain_wrong.mean():+.4f} +- {se(gain_wrong):.4f}")
print(f"  own minus null {(gain_own - gain_wrong).mean():+.4f} +- {se(gain_own.mean(1) - gain_wrong.mean(1)):.4f}")
print(f"  transfer from other 4 repeats {gain_xfer.mean():+.4f} +- {se(gain_xfer.mean(1)):.4f}  share positive {(gain_xfer.mean(1) > 0).mean():.3f}")
print(f"  split-half preferred shift agrees: {(p1 == p2).mean():.3f}  both centre {((p1 == CENTRE) & (p2 == CENTRE)).mean():.3f}")
print(f"  repeat-pair preferred-shift agreement {np.mean(obs_agree):.3f}  noise-null {np.mean(null_agree):.3f} +- {np.std(null_agree, ddof=1):.3f}")
print(f"  repeat-pair shift-profile corr {obs_pc.mean():.3f}  noise-null {np.mean(null_pc):.3f} +- {np.std(null_pc, ddof=1):.3f}")
print(f"  own gain noise-null {np.mean(null_gain):.4f}  observed {gain_own.mean():.4f}")
# per-repeat mean preferred shift, to see a systematic drift across the 5
for r in range(5):
    print(f"  repeat {r}: centre {(best[:, r] == CENTRE).mean():.3f}  mean dy {dy[best[:, r]].mean():+.3f} dx {dx[best[:, r]].mean():+.3f}  corr centre {corr[:, r, CENTRE].mean():.4f}")
print("  preferred shift counts of the 5-repeat mean:")
for s, (a, b) in enumerate(SH):
    print(f"    dy {a:+d} dx {b:+d}: {(best_mean == s).sum()}")
