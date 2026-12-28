"""EXP266: are TRAINING characters wrongly attractive candidates for shapes the networks never saw? Their predictions are in-sample (nearly the measured responses), those of all other candidates are
out-of-sample and shrunk, and the error model treats both alike (unit111.py: 16 new shapes are pulled to the training character 灼). Tested where the truth is known: the 343 check characters
(never seen by the networks, 5 real repeats, their own pictures struck out of the candidates). Best candidate under three rules, official OCF of its picture against the true picture:
  as now (one error model for all) / training characters left out / training characters with their OWN, smaller error model (in-sample residuals), log-determinant included.
Training recordings only.      usage: trainpull.py mouse"""
import sys, time
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data, official
m = sys.argv[1]; t0 = time.time()
d = data(m, 6, '_famb', 300, .5, None, 'oofu'); P, noise, H, Y, held = d['P'], d['noise'], d['H'], d['Y'], d['held']; K = 5
I = np.load(T / 'pool.npz')['images']; q = Y[held]; istr = np.zeros(len(P), bool); istr[:2748] = True; istr[held] = False; out = np.zeros(len(P), bool); out[held] = True
So = H @ H.T + np.diag(noise**2 / K); r = Y[istr[:2748]] - P[:2748][istr[:2748]]; Ci = np.cov(r.T) - np.diag(noise**2 / 5); l, B = np.linalg.eigh(Ci); Ci = (B * l.clip(1e-4)) @ B.T; St = Ci + np.diag(noise**2 / K)
print(f'{m}: model error, mean variance per direction: others {np.diag(H @ H.T).mean():.3f}, training characters in-sample {np.diag(Ci).mean():.3f} (noise of 5 trials {(noise**2 / 5).mean():.3f})', flush=True)
def ev(S, C):
    L = np.linalg.cholesky(np.linalg.inv(S).astype('f8')); W = (C @ L).astype('f4'); ql = (q @ L).astype('f4'); return ql @ W.T - .5 * (W**2).sum(1)[None] - .5 * (ql**2).sum(1)[:, None] - .5 * np.linalg.slogdet(S)[1]
e0 = ev(So, P); e0[:, out] = -1e9; e1 = e0.copy(); e1[:, istr] = -1e9; e2 = e0.copy(); e2[:, istr] = ev(St, P[istr])
t = [e.argmax(1) for e in (e0, e1, e2)]; lead_tr = istr[t[0]]
print(f'   best candidate is a training character: as now {lead_tr.mean():.3f}, with their own error model {istr[t[2]].mean():.3f} (they are {istr.sum() / (~out).sum():.3f} of the candidates)', flush=True)
gt = (I[held] >= 128).astype('f4'); sc = {}
def score(idx):
    key = idx.tobytes()
    if key not in sc: sc[key] = np.asarray(official((I[idx].astype('f4') / 255, gt)))
    return sc[key]
s0 = score(t[0]); print(f'   official OCF of the best candidate\'s picture, as now: {s0.mean():.2f} ({time.time() - t0:.0f} s)', flush=True)
for name, tt in (('training characters left out', t[1]), ('their own error model', t[2])):
    ch = tt != t[0]; s = s0.copy()
    if ch.any(): s[ch] = np.asarray(official((I[tt[ch]].astype('f4') / 255, gt[ch])))
    dd = s - s0; print(f'   {name}: {s.mean():.2f}, difference {dd.mean():+.2f} +- {dd.std() / np.sqrt(len(dd)):.2f} | changed for {int(ch.sum())} characters, among them {dd[ch].mean() if ch.any() else 0:+.2f} +- {dd[ch].std() / max(1, np.sqrt(ch.sum())):.2f} ({time.time() - t0:.0f} s)', flush=True)
# the characters whose response is extreme in some unit-like direction: are they the ones pulled?
z = np.abs((q - Y.mean(0)) / Y.std(0)).max(1); hi = z > np.quantile(z, .8)
print(f'   characters with the most extreme response (top fifth): best candidate is a training character {lead_tr[hi].mean():.3f}, others {lead_tr[~hi].mean():.3f}')
