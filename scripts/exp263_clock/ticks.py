"""EXP263: how much does the tick mark tell about the place of a trial? Along the long chains of the recovered order: fit period and phase of the pairs of short trials on 80% of the known trials,
then ask of the other 20%: how much more likely is their short / not short under their true place than under a place at random (bits per trial).
Model: places a + k P and the one after are tick places; a trial is short with probability p1 on a tick place and p0 elsewhere. The phase may drift: fitted in blocks of 600 places.
Training trials only; a DIAGNOSIS.      usage: ticks.py mouse session"""
import sys
import numpy as np
m, ses = sys.argv[1], int(sys.argv[2])
rng = np.random.default_rng(1)
R = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2/'
J = np.load(R + 'joint_g3r.npz')
names = [str(x) for x in J['names']]
post = J['post'][names.index(f'{m}_{ses}')]
nx = np.where(J['p'] > .5, J['j'], -1)
z = np.load(f'/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/train/{m}/session{ses}.npz')
tp, s, tg = z['trial_ptr'], z['spike_samples'].astype('i8'), z['target']
n = len(tp) - 1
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
    hp = np.zeros(2748, bool)
    hp[nx[p][nx[p] >= 0]] = True
    for c0 in np.flatnonzero(~hp):
        q, c, seen = [], c0, 0
        while c >= 0 and seen < 2748:
            q.append(trial[p, c]); c = nx[p, c]; seen += 1
        if len(q) >= 600:
            seqs.append(np.array(q))
tot_bits, tot_n, hit, nshort, tick_share = 0., 0, 0, 0, []
Pbest = []
for q in seqs:
    N = len(q)
    known = np.flatnonzero(q >= 0)
    sh = L[q[known]] >= 79
    test = rng.random(len(known)) < .2
    pos = np.arange(N)
    # period from the whole chain (training part), then the phase per block of 600 places
    ptr, str_ = known[~test], sh[~test]
    best = (-1e18, 0, 0)
    for P in np.arange(30, 40.001, .01):
        ph = (ptr[:, None] - np.arange(0, P, .5)[None]) % P                 # [trial, phase]
        on = ph < 2
        k1, n1 = (on & str_[:, None]).sum(0), on.sum(0)
        k0, n0 = str_.sum() - k1, len(ptr) - n1
        p1, p0 = (k1 + 1) / (n1 + 2), (k0 + 1) / (n0 + 2)
        ll = k1 * np.log(p1) + (n1 - k1) * np.log(1 - p1) + k0 * np.log(p0) + (n0 - k0) * np.log(1 - p0)
        i = ll.argmax()
        if ll[i] > best[0]:
            best = (ll[i], P, i * .5, p1[i], p0[i])
    _, P, a, p1, p0 = best
    Pbest.append(P)
    tick = np.zeros(N, bool)
    for b in range(0, N, 600):
        blk = (ptr >= b - 300) & (ptr < b + 900)
        cand = np.arange(0, P, .25)
        on = ((ptr[blk][:, None] - cand[None]) % P) < 2
        sc = (on & str_[blk][:, None]).sum(0) * np.log(p1 / p0) + (on & ~str_[blk][:, None]).sum(0) * np.log((1 - p1) / (1 - p0))
        ab = cand[sc.argmax()]
        tick[b:b + 600] = ((pos[b:b + 600] - ab) % P) < 2
    f = tick.mean()
    pt, st = known[test], sh[test]
    ptrue = np.where(tick[pt], np.where(st, p1, 1 - p1), np.where(st, p0, 1 - p0))
    pm = f * p1 + (1 - f) * p0
    pmar = np.where(st, pm, 1 - pm)
    tot_bits += np.log2(ptrue / pmar).sum(); tot_n += len(pt)
    hit += (st & tick[pt]).sum(); nshort += st.sum(); tick_share.append(f)
    print(f'   chain of {N}: period {P:.2f} places, short on a tick place {p1:.2f}, elsewhere {p0:.3f}; held-out known trials {len(pt)}: short {st.mean():.3f}, of the short ones on a predicted tick {np.mean(tick[pt][st]):.2f}, of the trials on a tick short {np.mean(st[tick[pt]]):.2f}', flush=True)
print(f'{m} session {ses}: {len(seqs)} chains; tick places {np.mean(tick_share):.3f} of all; information about the place: {tot_bits / tot_n:.3f} bits per held-out trial ({tot_n} trials); periods {np.round(Pbest, 2).tolist()}')
