"""EXP263: how much does ONE trial hold about its character if each character's mean response were known exactly? (known training trials only, no model)
Features: square roots of unit counts in NB parts of the window, per recording: level removed, then whitened by the covariance of the trials around their character mean.
Signal covariance without bias: covariance over the characters between the mean of trials 1, 2 and the mean of trials 3, 4 (their trial noise is independent).
Directions from the even characters, signal along them measured on the odd ones (so nothing is counted twice); only the first K directions are kept, the rest counts as zero (a lower limit).
Then 2,748 templates with this signal (a) drawn as Gaussians, (b) the measured character means shrunk to the unbiased size, plus unit trial noise: share named right = the limit for a decoder
that knows the character means exactly and reads neither the neighbours nor the place. Also: how much of the signal of one day is there on another day.
A DIAGNOSIS on this computer; nothing is fed back.      usage: ceiling2.py mouse [NB=5]"""
import sys
import time
import numpy as np
t0, m = time.time(), sys.argv[1]
NB = int(sys.argv[2]) if len(sys.argv) > 2 else 5
G = 2748
rng = np.random.default_rng(0)
Y = []
for j in range(1, 5):
    d = np.load(f'/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/train/{m}/session{j}.npz')
    tp, u, s, tg = d['trial_ptr'], d['unit_index'].astype('i8'), d['spike_samples'].astype('i8'), d['target']
    nt, nu = len(tp) - 1, int(u.max()) + 1
    X = np.zeros((nt, nu * NB), 'f8')
    np.add.at(X, (np.repeat(np.arange(nt), np.diff(tp)), u * NB + np.minimum(s * NB // 7500, NB - 1)), 1)
    X = np.sqrt(X)
    Xc = X[np.argsort(tg, kind='stable')].reshape(G, 4, -1)
    Xc = Xc - Xc.mean((0, 1))
    r = (Xc - Xc.mean(1, keepdims=True)).reshape(-1, Xc.shape[2])
    S = r.T @ r / (G * 3)
    S = .95 * S + .05 * np.diag(np.diag(S)) + 1e-6 * np.eye(len(S))
    w, V = np.linalg.eigh(S)
    Y.append(Xc @ (V / np.sqrt(w)) @ V.T)                                   # trial noise is the unit matrix now
Y = np.stack(Y)                                                             # [4, G, 4, F]
F = Y.shape[3]
ev, od = np.arange(0, G, 2), np.arange(1, G, 2)
print(f'{m}: {nu} units, {F} features, NB {NB} | {time.time() - t0:.0f}s', flush=True)


def cross(A, B, idx):
    a, b = A[idx] - A[idx].mean(0), B[idx] - B[idx].mean(0)
    C = a.T @ b / (len(idx) - 1)
    return (C + C.T) / 2


out = []
for j in range(4):
    A, B = Y[j, :, :2].mean(1), Y[j, :, 2:].mean(1)
    Ce, Co = cross(A, B, ev), cross(A, B, od)
    w, V = np.linalg.eigh(Ce)
    V = V[:, ::-1]
    s_od = np.einsum('ik,ij,jk->k', V, Co, V)                               # signal along the directions of the even characters, measured on the odd ones
    tr = np.trace(Co)
    cum = np.cumsum(s_od)
    K = int(np.argmax(cum)) + 1                                             # where adding directions stops adding signal
    sK = np.clip(s_od[:K], 0, None)
    # the same signal on other days: covariance between this day's 4-trial mean and another day's, along the same directions
    day = []
    for i in range(4):
        if i != j:
            Cd = cross(Y[j].mean(1), Y[i].mean(1), od)
            day.append(np.einsum('ik,ij,jk->k', V[:, :K], Cd, V[:, :K]).sum() / s_od[:K].sum())
    acc = {}
    for nm in ('gauss', 'shape'):
        if nm == 'gauss':
            T = rng.normal(size=(G, K)) * np.sqrt(sK)
        else:
            P = (Y[j].mean(1) - Y[j].mean((0, 1))) @ V[:, :K]               # measured means of 4 trials along the directions: signal + noise / 4
            T = P * np.sqrt(sK / np.maximum(P.var(0), 1e-9))                 # shrunk to the unbiased size, the likenesses between characters kept
        a = []
        for rep in range(3):
            x = T + rng.normal(size=T.shape)
            d2 = (T**2).sum(1)[None, :] - 2 * x @ T.T
            a.append(np.mean(d2.argmin(1) == np.arange(G)))
        acc[nm] = np.mean(a)
    out.append((tr, s_od[:K].sum(), K, np.mean(day), acc['gauss'], acc['shape'], sK[:5]))
    print(f'   recording {j + 1}: signal in units of the trial noise, all directions {tr:.1f}, first {K} directions {s_od[:K].sum():.1f} (largest {np.round(sK[:5], 2)}); '
          f'on another day {np.mean(day):.2f} of it | one trial named right with exact means: Gaussian templates {acc["gauss"]:.3f}, measured likenesses {acc["shape"]:.3f}', flush=True)
o = np.array([x[:6] for x in out], float).mean(0)
print(f'{m}: mean signal {o[1]:.1f} in {o[2]:.0f} directions (mean d\'^2 between two characters {2 * o[1]:.0f}), {o[3]:.2f} of it on another day; limit for one trial with exact means and no context: {o[4]:.3f} / {o[5]:.3f} | {time.time() - t0:.0f}s')
