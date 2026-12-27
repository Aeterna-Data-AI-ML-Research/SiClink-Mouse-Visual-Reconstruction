"""EXP263: the trials cut short by 79 samples come back every 32.4 places of the presentation order (comb.py): two free-running clocks beat against each other. If the cut is a jump in the
timing reference (the photodiode edge), the reference drifts between jumps, and EVERY trial carries the phase of the beat as a small shift (0 to 79 samples) of all its spike times.
Test: along the longest chains of the recovered order, fit period and phase of the short trials; then the mean response of the known trials by phase (8 groups) and its shift in time against the
mean over all trials (best shift of the population rate, 20 to 120 ms after the start, 1/6 ms steps). A sawtooth of about 79 samples = 2.6 ms would confirm it.
Training trials only; a DIAGNOSIS.      usage: saw.py mouse session"""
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
last = np.array([s[tp[i + 1] - 1] if tp[i + 1] > tp[i] else 0 for i in range(n)])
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
        if len(q) >= 300:
            seqs.append(np.array(q))
B = 5                                                                       # samples per bin: 1/6 ms
T0, T1 = 600, 3600                                                          # 20 to 120 ms
NB = (T1 - T0) // B
NPH = 8
acc, cnt = np.zeros((NPH, NB)), np.zeros(NPH)
allP = []
phase_of = np.full(n, np.nan)
for q in seqs:
    k = q >= 0
    pos = np.flatnonzero(k & (L[np.clip(q, 0, None)] >= 79))
    Ps = np.arange(31.8, 33.0001, .001)
    Rr = np.array([np.abs(np.exp(2j * np.pi * pos / P).mean()) for P in Ps])
    P = Ps[Rr.argmax()]
    ph0 = np.angle(np.exp(2j * np.pi * pos / P).mean()) / 2 / np.pi
    th = (np.arange(len(q)) / P - ph0) % 1                                  # 0 = the place of the short trials
    allP.append((len(q), P, Rr.max()))
    phase_of[q[k]] = th[k]
print(f'{m} session {ses}: chains of 300 or more: ' + ', '.join(f'{a} places, period {b:.3f}, strength {c:.2f}' for a, b, c in allP))
ok = ~np.isnan(phase_of)
tr = np.repeat(np.arange(n), np.diff(tp))
sel = ok[tr] & (s >= T0) & (s < T1)
g = np.minimum((phase_of[tr[sel]] * NPH).astype(int), NPH - 1)
np.add.at(acc, (g, (s[sel] - T0) // B), 1)
cnt = np.bincount(np.minimum((phase_of[ok] * NPH).astype(int), NPH - 1), minlength=NPH)
rate = acc / cnt[:, None]
mean = rate.mean(0)
print(f'   known trials with a phase: {ok.sum()}; per phase group: {cnt.tolist()}; share short per group: ' + ' '.join(f'{np.mean(L[ok][np.minimum((phase_of[ok] * NPH).astype(int), NPH - 1) == i] >= 79):.2f}' for i in range(NPH)))
sm = lambda x: np.convolve(x, np.ones(7) / 7, 'same')
ref = sm(mean)
out = []
for i in range(NPH):
    a = sm(rate[i])
    best = max(range(-40, 41), key=lambda d: np.dot(a[60 + d:NB - 60 + d] - a.mean(), ref[60:NB - 60] - ref.mean()))
    out.append(best * B)
print('   shift of the response in time by phase group (samples; + = later), phase 0 = the short trials: ' + ' '.join(f'{v:+d}' for v in out))
half = np.argmax(ref[:int(60e-3 * 30000 / B)] > (ref[:900 // B].mean() + ref.max()) / 2)
print(f'   the population rate crosses half of its rise {(T0 + half * B) / 30:.1f} ms after the start; rate before {ref[:20].mean() * 30000 / B:.0f} spikes/s, peak {ref.max() * 30000 / B:.0f}')
np.savez(f'/tmp/siclink262/saw_{m}_{ses}.npz', rate=rate, cnt=cnt, phase=phase_of)
