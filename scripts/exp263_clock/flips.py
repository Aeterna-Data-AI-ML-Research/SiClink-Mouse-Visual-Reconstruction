"""EXP263: where along a chain of the recovered order does the side of the short pairs flip (first half on even places <-> on odd places)? A flip in the SAME place in several recordings
is a property of the sequence: a break in the screen's stream, or one place too many or too few in the recovered order. Pools the pairs of all eight recordings (the order is shared).
Training trials only; a DIAGNOSIS.      usage: flips.py"""
import numpy as np
R = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2/'
J = np.load(R + 'joint_g3r.npz')
names = [str(x) for x in J['names']]
nx = np.where(J['p'] > .5, J['j'], -1)
chains = []
for p in range(5):
    hp = np.zeros(2748, bool); hp[nx[p][nx[p] >= 0]] = True
    for c0 in np.flatnonzero(~hp):
        q, c = [], c0
        while c >= 0 and len(q) < 2748:
            q.append(c); c = nx[p, c]
        if len(q) >= 60:
            chains.append((p, np.array(q)))
print(f'{len(chains)} chains of 60 or more places: ' + ' '.join(f'{p}:{len(q)}' for p, q in chains) + f'; total {sum(len(q) for _, q in chains)}')
ev = {i: [] for i in range(len(chains))}                                    # (place of the pair's first trial, recording)
for r, nm in enumerate(names):
    m, ses = nm.split('_')
    z = np.load(f'/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/train/{m}/session{ses}.npz')
    tp, s, tg = z['trial_ptr'], z['spike_samples'], z['target']
    n = len(tp) - 1
    L = 7499 - np.array([s[tp[i + 1] - 1] if tp[i + 1] > tp[i] else 0 for i in range(n)])
    post = J['post'][r]
    o = np.argsort(tg, kind='stable')
    ps, sure = post.argmax(2), post.max(2) > .9
    trial = np.full((5, 2748), -1)
    for c in range(2748):
        for k in range(4):
            if sure[c, k]:
                trial[ps[c, k], c] = o[4 * c + k]
    for i, (p, q) in enumerate(chains):
        t = trial[p, q]
        sh = (t >= 0) & (L[np.clip(t, 0, None)] >= 79)
        for b in np.flatnonzero(sh[:-1] & sh[1:]):
            ev[i].append((int(b), r))
for i, (p, q) in enumerate(chains):
    e = sorted(ev[i])
    if not e:
        continue
    pos = np.array([x[0] for x in e]); side = pos % 2
    # best single flip point (or none): maximise agreement with side = a before, 1-a after
    best = (max(side.sum(), len(side) - side.sum()), -1, int(side.mean() > .5))
    cs = np.concatenate([[0], np.cumsum(side)])
    for k in range(1, len(side)):
        for a in (0, 1):
            left = cs[k] if a else k - cs[k]
            right = (len(side) - k) - (cs[-1] - cs[k]) if a else cs[-1] - cs[k]
            if left + right > best[0]:
                best = (left + right, k, a)
    agree, k, a = best
    txt = f'no flip, first halves on {"odd" if a else "even"} places' if k < 0 else f'one flip between places {pos[k - 1]} and {pos[k]} ({"odd" if a else "even"} before)'
    print(f'   pass {p}, chain of {len(q):4d}: {len(pos):3d} pairs from 8 recordings, even {int((side == 0).sum())} / odd {int(side.sum())}; best reading: {txt}, {agree} of {len(pos)} pairs agree ({agree / len(pos):.2f})')
    if k >= 0 and agree / len(pos) > .8:
        lo, hi = pos[k - 1], pos[k]
        print(f'      characters around the flip (places {lo}..{hi}): ' + ' '.join(str(c) for c in q[max(lo - 1, 0):hi + 3][:24]) + f'; link certainty there: ' + ' '.join(f'{J["p"][p, c]:.2f}' for c in q[max(lo - 1, 0):hi + 2][:24]))
