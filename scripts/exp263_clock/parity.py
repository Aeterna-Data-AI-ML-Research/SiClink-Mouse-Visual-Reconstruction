"""EXP263: the catalogue of the dataset says how the windows were cut: time_rule = rising_interval_halves_cap250_round_end. The sync patch changes polarity at every character, so the
photodiode gives a RISING edge at every second character only; the stretch between two rising edges was cut into two halves (each at most 250 ms). So trials strictly alternate between
"first half" (starts at a real edge, patch bright?) and "second half" (starts at the middle), and a short stretch gives TWO short trials in a row, first half first.
1. Along the recovered order: which alignment (even or odd places = first half) do the pairs of short trials pick, per chain? How clear is it?
2. With the parity of every known trial fixed that way: do the responses differ between the two kinds (the patch may be visible to the mouse)? Per unit, and a cross-validated classifier
   on unit counts in 25 ms steps: share named right and bits about the parity of one trial.
Training trials only; a DIAGNOSIS.      usage: parity.py mouse session"""
import sys
import numpy as np
m, ses = sys.argv[1], int(sys.argv[2])
rng = np.random.default_rng(0)
R = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2/'
J = np.load(R + 'joint_g3r.npz')
names = [str(x) for x in J['names']]
post = J['post'][names.index(f'{m}_{ses}')]
nx = np.where(J['p'] > .5, J['j'], -1)
z = np.load(f'/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/train/{m}/session{ses}.npz')
tp, s, u, tg = z['trial_ptr'], z['spike_samples'].astype('i8'), z['unit_index'].astype('i8'), z['target']
n, nu = len(tp) - 1, int(u.max()) + 1
L = 7499 - np.array([s[tp[i + 1] - 1] if tp[i + 1] > tp[i] else 0 for i in range(n)])
o = np.argsort(tg, kind='stable')
ps, sure = post.argmax(2), post.max(2) > .9
trial = np.full((5, 2748), -1)
for c in range(2748):
    for k in range(4):
        if sure[c, k]:
            trial[ps[c, k], c] = o[4 * c + k]
seqs = []
for p in range(5):
    hp = np.zeros(2748, bool); hp[nx[p][nx[p] >= 0]] = True
    for c0 in np.flatnonzero(~hp):
        q, c, seen = [], c0, 0
        while c >= 0 and seen < 2748:
            q.append(trial[p, c]); c = nx[p, c]; seen += 1
        if len(q) >= 60:
            seqs.append((p, np.array(q)))
par = np.full(n, -1)
print(f'{m} session {ses}: pairs of short neighbours (both known, 79 or more empty samples at the end) that start at an even / odd place of their chain:')
for p, q in sorted(seqs, key=lambda t: -len(t[1])):
    k = q >= 0
    sh = k & (L[np.clip(q, 0, None)] >= 79)
    both = np.flatnonzero(sh[:-1] & sh[1:])
    ev, od = int((both % 2 == 0).sum()), int((both % 2 == 1).sum())
    # the smaller of the two tails of a pair: where does it begin?
    a = int(ev < od)                                                        # place parity of the first halves in this chain
    mn = np.minimum(L[q[both[both % 2 == a]]], L[q[both[both % 2 == a] + 1]])
    print(f'   pass {p}, chain of {len(q):4d}: even {ev:3d}, odd {od:3d}' + (f'; smaller tail of the pairs on the winning side: lowest {np.sort(mn)[:6].tolist()}, share exactly equal tails {np.mean(L[q[both[both % 2 == a]]] == L[q[both[both % 2 == a] + 1]]):.2f}' if len(mn) else ''))
    if max(ev, od) >= 3 * max(min(ev, od), 1) and max(ev, od) >= 8:
        pos = np.arange(len(q))
        par[q[k]] = ((pos[k] - a) % 2)                                      # 0 = first half, 1 = second half
ok = par >= 0
print(f'   known trials with a parity: {ok.sum()} of {n} ({(par == 0).sum()} first halves, {(par == 1).sum()} second halves); share short: first {np.mean(L[par == 0] >= 79):.3f}, second {np.mean(L[par == 1] >= 79):.3f}')
# responses by parity
B = 750                                                                     # 25 ms
tr = np.repeat(np.arange(n), np.diff(tp))
X = np.zeros((n, nu, 10), 'f4')
np.add.at(X, (tr, u, np.minimum(s // B, 9)), 1)
cnt = X.sum(2)
d = cnt[par == 0].mean(0) - cnt[par == 1].mean(0)
se = np.sqrt(cnt[par == 0].var(0) / (par == 0).sum() + cnt[par == 1].var(0) / (par == 1).sum())
zz = d / np.maximum(se, 1e-9)
print(f'   spikes per trial, first minus second half: all units {cnt[par == 0].sum(1).mean() - cnt[par == 1].sum(1).mean():+.2f} (of {cnt[ok].sum(1).mean():.0f}); units with |z| above 3: {int((np.abs(zz) > 3).sum())} of {nu} (chance {nu * .0027:.1f}); largest z: ' + ' '.join(f'{v:+.1f}' for v in zz[np.argsort(-np.abs(zz))[:8]]))
Xb = X.reshape(n, -1)
db = Xb[par == 0].mean(0) - Xb[par == 1].mean(0)
sb = np.sqrt(Xb[par == 0].var(0) / (par == 0).sum() + Xb[par == 1].var(0) / (par == 1).sum())
zb = (db / np.maximum(sb, 1e-9)).reshape(nu, 10)
print(f'   unit x 25 ms step: |z| above 3 in {int((np.abs(zb) > 3).sum())} of {nu * 10} cells (chance {nu * 10 * .0027:.1f}), above 5 in {int((np.abs(zb) > 5).sum())}; mean z^2 by step: ' + ' '.join(f'{v:.2f}' for v in (zb ** 2).mean(0)))
# cross-validated classifier (ridge-logistic by Newton steps on standardised sqrt counts)
idx = np.flatnonzero(ok)
F = np.sqrt(Xb[idx]); F = (F - F.mean(0)) / (F.std(0) + 1e-6)
y = par[idx].astype('f8')
fold = rng.integers(0, 5, len(idx))
P = np.zeros(len(idx))
for f in range(5):
    tr_, te = fold != f, fold == f
    A = np.c_[F[tr_], np.ones(tr_.sum())]
    w = np.zeros(A.shape[1])
    for _ in range(12):
        pr = 1 / (1 + np.exp(-A @ w))
        g = A.T @ (pr - y[tr_]) + 300 * np.r_[w[:-1], 0]
        Hh = (A * (pr * (1 - pr))[:, None]).T @ A + 300 * np.eye(A.shape[1])
        w -= np.linalg.solve(Hh, g)
    P[te] = 1 / (1 + np.exp(-np.c_[F[te], np.ones(te.sum())] @ w))
acc = np.mean((P > .5) == (y > .5))
bits = 1 + np.mean(np.where(y > .5, np.log2(np.clip(P, 1e-6, 1)), np.log2(np.clip(1 - P, 1e-6, 1))))
print(f'   classifier of the parity from one trial ({F.shape[1]} features, 5 folds): named right {acc:.3f} (chance .5), {bits:+.3f} bits of 1')
np.save(f'/tmp/siclink262/parity_{m}_{ses}.npy', par)
# timing of the population response by parity (1/6 ms bins, 10 to 130 ms): is one kind of window shifted against the other?
Bq, T0, T1 = 5, 300, 3900
NB = (T1 - T0) // Bq
sel = (s >= T0) & (s < T1) & ok[tr]
H = np.zeros((2, NB))
np.add.at(H, (par[tr[sel]], (s[sel] - T0) // Bq), 1)
H /= np.array([(par == 0).sum(), (par == 1).sum()])[:, None]
sm = lambda x: np.convolve(x, np.ones(9) / 9, 'same')
a, b = sm(H[0]), sm(H[1])
best = max(range(-60, 61), key=lambda k: np.dot(b[80 + k:NB - 80 + k] - b.mean(), a[80:NB - 80] - a.mean()))
print(f'   population response of the second halves against the first halves: shift {best * Bq:+d} samples (+ = later); rate by 20 ms step from 10 ms, first / second (spikes a second): ' + ' '.join(f'{H[0][i:i + 120].sum() * 50:.0f}/{H[1][i:i + 120].sum() * 50:.0f}' for i in range(0, NB, 120)))
