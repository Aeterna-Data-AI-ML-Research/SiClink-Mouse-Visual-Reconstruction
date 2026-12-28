"""EXP263: about a tenth of the trials have no spike in their last 79 samples (tail.py): they were cut short by 79 samples. Where do these trials sit in the presentation order?
If the cut comes from two free-running clocks (screen and something with a period of 79 samples), short trials come at regular distances: a clock for the position of a trial.
Order from our solver (joint_g3r.npz: successor of every character per pass, pass of every known trial). Training trials only; a DIAGNOSIS.      usage: comb.py mouse session"""
import sys
import numpy as np
m, ses = sys.argv[1], int(sys.argv[2])
R = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2/'
J = np.load(R + 'joint_g3r.npz')
names = [str(x) for x in J['names']]
post = J['post'][names.index(f'{m}_{ses}')]                                 # [character, known trial, pass]
nx = np.where(J['p'] > .5, J['j'], -1)                                      # [pass, character] -> the character after it
z = np.load(f'/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/train/{m}/session{ses}.npz')
tp, s, tg = z['trial_ptr'], z['spike_samples'].astype('i8'), z['target']
n = len(tp) - 1
last = np.array([s[tp[i + 1] - 1] if tp[i + 1] > tp[i] else 0 for i in range(n)])
L = 7499 - last
o = np.argsort(tg, kind='stable')                                           # the four known trials of character c are o[4c .. 4c+3]
assert (np.bincount(tg, minlength=2748) == 4).all()
gap = np.full((5, 2748), -1)                                                # [pass, character] -> empty samples at the end, -1 if that trial is hidden here
ps = post.argmax(2)
sure = post.max(2) > .9
for c in range(2748):
    for k in range(4):
        if sure[c, k]:
            gap[ps[c, k], c] = L[o[4 * c + k]]
print(f'{m} session {ses}: known trials placed in a pass with certainty above .9: {sure.mean():.1%}; links known: {np.mean(nx >= 0):.1%}')
# chains: follow the successors
seqs = []
for p in range(5):
    has_prev = np.zeros(2748, bool)
    has_prev[nx[p][nx[p] >= 0]] = True
    for c0 in np.flatnonzero(~has_prev):
        q, c, seen = [], c0, 0
        while c >= 0 and seen < 2748:
            q.append(gap[p, c]); c = nx[p, c]; seen += 1
        if len(q) >= 30:
            seqs.append((p, np.array(q)))
tot = sum(len(q) for _, q in seqs)
print(f'   chains of 30 or more trials: {len(seqs)}, {tot} places, longest {max(len(q) for _, q in seqs)}')
al = np.concatenate([q for _, q in seqs])
known = al >= 0
short = al >= 79
print(f'   places with a known trial {known.mean():.1%}; of these short (79 or more empty samples at the end): {short[known].mean():.1%}')
# distances between a short trial and the next short trial along a chain, and the share of short trials at each distance after a short one
D = 60
num, den = np.zeros(D + 1), np.zeros(D + 1)
for _, q in seqs:
    k, sh = q >= 0, q >= 79
    for d in range(1, D + 1):
        a, b = sh[:-d] & k[:-d], k[d:]
        num[d] += (a & b & sh[d:]).sum(); den[d] += (a & b).sum()
r = num / den.clip(1)
print('   share of short trials d places after a short trial, d = 1..60 (overall ' + f'{short[known].mean():.3f}):')
print('      ' + ' '.join(f'{v:.2f}' for v in r[1:]))
# the same for "the gap before the end" as a number: correlation at distance d
x = np.where(al >= 0, np.minimum(al, 200), np.nan)
print('   empty samples at the end by place in a chain, first 80 places of the longest chain (-1 = hidden trial):')
lq = max(seqs, key=lambda t: len(t[1]))[1]
print('      ' + ' '.join(str(int(v)) for v in lq[:80]))
# ---- how regular is it? the longest chains, places of short trials folded with a period P
print('   peaks further out: share of short trials at d = 32k-1, 32k, 32k+1 after a short trial:')
for kk in (1, 2, 3, 5, 10, 20, 40, 80):
    out = []
    for d in (32 * kk - 2, 32 * kk - 1, 32 * kk, 32 * kk + 1, 32 * kk + 2):
        a = b = 0
        for _, q in seqs:
            if len(q) > d:
                k, sh = q >= 0, q >= 79
                a += (sh[:-d] & k[:-d] & k[d:] & sh[d:]).sum(); b += (sh[:-d] & k[:-d] & k[d:]).sum()
        out.append(a / max(b, 1))
    print(f'      k = {kk:2d}: ' + ' '.join(f'{v:.2f}' for v in out))
for p, q in sorted(seqs, key=lambda t: -len(t[1]))[:5]:
    pos = np.flatnonzero(q >= 79)
    Ps = np.arange(31.0, 33.0001, .002)
    R = np.array([np.abs(np.exp(2j * np.pi * pos / P).mean()) for P in Ps])
    i = R.argmax()
    ph = np.angle(np.exp(2j * np.pi * pos / Ps[i]).mean()) / 2 / np.pi * Ps[i]
    print(f'   pass {p}, chain of {len(q)}: {len(pos)} short trials; best period {Ps[i]:.3f} places, strength {R[i]:.2f} (1 = perfectly regular; at 32.000: {R[np.abs(Ps - 32).argmin()]:.2f}); first event near place {ph % Ps[i]:.1f}')
    print('      places of short trials modulo 32, first 60: ' + ' '.join(str(int(v % 32)) for v in pos[:60]))
