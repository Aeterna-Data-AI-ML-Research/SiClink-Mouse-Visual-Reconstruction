"""EXP262: what happens at the exact boundary of two trials that follow each other? Training trials only, places from the recovered order.
For known neighbours (trial k, trial k + 1) and every unit: all differences d = (time in trial k + 1) + 7500 - (time in trial k), in samples of 1/30 ms. If the cuts touch each other, d is the true interval:
hardly any below 1 ms (refractory), a burst peak after it. If the cuts overlap, copies of the same spike pile up at one d < 0. If there is a gap, the refractory hole lies at another d. Control: the same trial k with the trial 2 places later.
Also: the same histogram for DIFFERENT units (exact synchrony, shared artefacts).      usage: edge.py mouse recording"""
import csv
import sys
import numpy as np
R = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2/'
S = '/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad/bundle4/'
m, j = sys.argv[1], int(sys.argv[2])
z = np.load(S + 'order.npz')
o = (0 if m == 'mice1' else 4) + j - 1
pas, cer = z['pass_of_trial'][o].astype(int), z['pass_certainty'][o].astype(float)
place = np.full((5, 2748), -1)
at, last = 0, None
for r in csv.DictReader(open(S + 'presentation_order.csv')):
    k = (r['pass'], r['run'])
    if k != last:
        at, last = at + 100, k
    place[int(r['pass']) - 1, int(r['character_index'])] = at
    at += 1
a = np.load(R + f'ev_{m}_{j}.npz')
tr = np.flatnonzero(a['kind'] == 0)
t, u, lab = a['t'][tr].astype(int), a['u'][tr].astype(int), a['label'][tr]
row = np.argsort(lab, kind='stable').reshape(2748, 4)
L = np.full(at + 100, -1)
c, i = np.nonzero(cer > .95)
L[place[pas[c, i], c]] = row[c, i]
print(m, j, 'time range', t[t >= 0].min(), t.max(), '| spikes in the first and last 10 samples per trial', ((t >= 0) & (t < 10)).sum(1).mean().round(4), (t >= 7490).sum(1).mean().round(4), 'expected', round((t >= 0).sum(1).mean() / 750, 4), flush=True)
W = 900                                                                                  # 30 ms on both sides
for name, lag in (('neighbours', 1), ('two places apart', 2)):
    k = np.flatnonzero((L[:-lag] >= 0) & (L[lag:] >= 0))
    A, B = L[k], L[k + lag]
    H, G = np.zeros(2 * W, int), np.zeros(2 * W, int)
    for s in range(0, len(k), 400):
        ta, ua, tb, ub = t[A[s:s + 400]], u[A[s:s + 400]], t[B[s:s + 400]], u[B[s:s + 400]]
        ka, kb = ta >= 7500 - W, (tb >= 0) & (tb < W)
        na, nb = ka.sum(1).max(), kb.sum(1).max()
        # pack the few spikes near the edge
        ia, ib = np.argsort(~ka, 1, kind='stable')[:, :na], np.argsort(~kb, 1, kind='stable')[:, :nb]
        g = lambda x, i: np.take_along_axis(x, i, 1)
        d = g(tb, ib)[:, None] + 7500 - g(ta, ia)[:, :, None]
        ok = g(kb, ib)[:, None] & g(ka, ia)[:, :, None]
        same = g(ub, ib)[:, None] == g(ua, ia)[:, :, None]
        H += np.bincount(d[ok & same].clip(0, 2 * W - 1), minlength=2 * W)
        G += np.bincount(d[ok & ~same].clip(0, 2 * W - 1), minlength=2 * W)
    b = [0, 5, 10, 15, 20, 30, 45, 60, 75, 90, 120, 150, 200, 300, 450, 600, 900]
    # d small needs both spikes at the very edge: the number of possible pairs grows like d, so divide by it
    f = lambda H: ' '.join(f'{H[x:y].sum() / max(1, sum(range(x + 1, y + 1))) / len(k) * 1e6:.2f}' for x, y in zip(b[:-1], b[1:]))
    print(f'{name}: {len(k)} pairs; pairs of spikes per million sample pairs and trial, d in samples ' + ' '.join(f'{x}-' for x in b[:-1]))
    print('   same unit      ', f(H))
    print('   different units', f(G), flush=True)
