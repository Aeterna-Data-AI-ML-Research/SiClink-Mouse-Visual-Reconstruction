"""EXP263: what happens around a run of trials that were cut short? Events = two neighbouring known trials with 79 or more empty samples at the end (chance alone gives few such pairs).
Around each event (places -6 .. +7): the share of short trials, the number of spikes, and the timing of the response (shift of the population rate against the mean over all trials).
A jump of the timing reference shows as a step in the shift across the event. Training trials only; a DIAGNOSIS.      usage: event.py mouse session"""
import sys
import numpy as np
m, ses = sys.argv[1], int(sys.argv[2])
R = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2/'
J = np.load(R + 'joint_g3r.npz')
names = [str(x) for x in J['names']]
post = J['post'][names.index(f'{m}_{ses}')]
nx = np.where(J['p'] > .5, J['j'], -1)
z = np.load(f'/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/train/{m}/session{ses}.npz')
tp, s, tg = z['trial_ptr'], z['spike_samples'].astype('i8'), z['target']
n = len(tp) - 1
cntsp = np.diff(tp)
last = np.array([s[tp[i + 1] - 1] if tp[i + 1] > tp[i] else 0 for i in range(n)])
first = np.array([s[tp[i]] if tp[i + 1] > tp[i] else 0 for i in range(n)])
L = 7499 - last
o = np.argsort(tg, kind='stable')
ps, sure = post.argmax(2), post.max(2) > .9
trial = np.full((5, 2748), -1)
for c in range(2748):
    for k in range(4):
        if sure[c, k]:
            trial[ps[c, k], c] = o[4 * c + k]
seqs = []
for p in range(5):
    has_prev = np.zeros(2748, bool)
    has_prev[nx[p][nx[p] >= 0]] = True
    for c0 in np.flatnonzero(~has_prev):
        q, c, seen = [], c0, 0
        while c >= 0 and seen < 2748:
            q.append(trial[p, c]); c = nx[p, c]; seen += 1
        if len(q) >= 100:
            seqs.append(np.array(q))
B, T0, T1 = 5, 300, 3900
NB = (T1 - T0) // B
OFF = np.arange(-6, 8)
rel = {d: [] for d in OFF}
ev = 0
for q in seqs:
    sh = (q >= 0) & (L[np.clip(q, 0, None)] >= 79)
    for i in np.flatnonzero(sh[:-1] & sh[1:]):
        if i < 6 or i + 8 > len(q) or (i > 0 and sh[i - 1]):
            continue
        ev += 1
        for d in OFF:
            if q[i + d] >= 0:
                rel[d].append(q[i + d])
tr = np.repeat(np.arange(n), np.diff(tp))
H = np.zeros((n, NB), 'f4')
sel = (s >= T0) & (s < T1)
np.add.at(H, (tr[sel], (s[sel] - T0) // B), 1)
sm = lambda x: np.convolve(x, np.ones(9) / 9, 'same')
ref = sm(H.mean(0))
print(f'{m} session {ses}: {ev} events (two short neighbours, first of a run) in {len(seqs)} chains; mean spikes a trial {cntsp.mean():.0f}')
print('   place: known trials | share short | empty samples at the end (median) | first spike (median) | spikes | shift of the response, samples (+ = later)')
for d in OFF:
    t = np.array(rel[d])
    a = sm(H[t].mean(0))
    best = max(range(-40, 41), key=lambda k: np.dot(a[60 + k:NB - 60 + k] - a.mean(), ref[60:NB - 60] - ref.mean()))
    print(f'   {d:+d}: {len(t):4d} | {np.mean(L[t] >= 79):.2f} | {np.median(L[t]):4.0f} | {np.median(first[t]):4.0f} | {cntsp[t].mean():.0f} | {best * B:+d}')
