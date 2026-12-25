"""EXP259: do the spike-prediction networks settle the uncertain groups of Task 2? A group is four trials of one character in four different passes.

score of a character = a * log(old probability) + log mean over the 120 ways to place the four trials of exp(b * sum of their log likelihoods); then one group per free character.
In a rehearsal a and b are fitted on one half of the uncertain groups and judged on the other. Real session: fixed=a,b save=SUFFIX writes groups_{mouse}_5{SUFFIX}.npz.
usage: t2fuse.py mouse session qfile tag[,tag2,...] [control=1] [fixed=a,b save=SUFFIX]"""
import itertools
import sys
import numpy as np
from scipy.special import logsumexp
from nce import OUT
G = 2748
m, js, qfile, tags = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4].split(',')
opt = dict(q.split('=') for q in sys.argv[5:])
Z = [np.load(OUT / f'argt2_{t}_{m}_{js}.npz') for t in tags]
z = Z[0]
assert all((q['grp'] == z['grp']).all() and (q['cand'] == z['cand']).all() for q in Z)
ll = np.mean([q['ll'] - q['ll'].mean((1, 3), keepdims=True) for q in Z], 0).astype('f8')      # [group, candidate, trial, pass]
PM = np.array(list(itertools.permutations(range(5), 4)))
S = sum(ll[:, :, k][:, :, PM[:, k]] for k in range(4))                                             # [group, candidate, way]
old, cand = np.log(z['old'].astype('f8') + 1e-7), z['cand']
if 'control' in opt:  # the network's evidence goes to a random other candidate of the group: must gain nothing
    S = np.take_along_axis(S, np.random.default_rng(0).random(S.shape[:2]).argsort(1)[:, :, None], 1)


def post(a, b, match=True):
    s = a * old + (logsumexp(b * S, 2) - np.log(120) if b else 0)
    chars, col = np.unique(cand, return_inverse=True)
    D = np.tile((s.min(1) - 5)[:, None], (1, len(chars)))
    np.put_along_axis(D, col.reshape(cand.shape), s, 1)
    v = np.zeros(len(chars))
    for _ in range(60 if match else 1):
        u = -logsumexp(D + v, axis=1)
        if match:
            v = np.minimum(-logsumexp(D + u[:, None], axis=0), 30)
    q = np.exp(D + u[:, None] + v)
    return chars, q / q.sum(1, keepdims=True)


if 'fixed' in opt:
    a, b = map(float, opt['fixed'].split(','))
    chars, q = post(a, b)
    f = dict(np.load(OUT / f'groups_{m}_{js}{qfile}.npz'))
    R = f['R'].astype('f4')
    R /= R.sum(1, keepdims=True)
    new = R.copy()
    new[z['grp']] = 0
    new[np.ix_(z['grp'], chars)] = q
    f['R'] = new.astype('f2')
    np.savez(OUT / f"groups_{m}_{js}{opt['save']}.npz", **f)
    print(f"{m} Task 2: {len(z['grp'])} groups looked at again, {int((R.argmax(1) != new.argmax(1)).sum())} answers changed, their certainty {R[z['grp']].max(1).mean():.3f} -> {q.max(1).mean():.3f}, all groups {R.max(1).mean():.3f} -> {new.max(1).mean():.3f}")
else:
    t = z['true']
    half = np.random.default_rng(3).permutation(len(t)) % 2

    def judge(a, b):
        chars, q = post(a, b)
        p = np.array([q[i, chars == c][0] if (chars == c).any() else 0 for i, c in enumerate(t)])
        return chars[q.argmax(1)] == t, np.log(p + 1e-4)
    A = {(a, b): judge(a, b) for a in (.5, 1., 2., 3., 4.5, 6.) for b in (0, .1, .2, .3, .45, .7, 1., 1.4)}
    old_ok, new_ok, ch = np.zeros(len(t), bool), np.zeros(len(t), bool), []
    for h in (0, 1):
        best = lambda ks: max(ks, key=lambda k: A[k][1][half != h].mean())
        k0, k1 = best([k for k in A if k[1] == 0]), best(A)
        ch.append((k0, k1))
        old_ok[half == h], new_ok[half == h] = A[k0][0][half == h], A[k1][0][half == h]
    d = new_ok.astype(float) - old_ok
    print(f'{m} session {js} as Task 2, {len(t)} uncertain groups, truth in the list {np.mean([c in q for c, q in zip(t, cand)]):.3f}: right {old_ok.mean():.4f} -> {new_ok.mean():.4f}, difference {d.mean():+.4f} +- {d.std() / len(d)**.5:.4f}; chosen {ch}')
    print('   network alone', round(float(A[(.5, .3)][0].mean()), 3), '| of all 2,748 groups the errors go from', int((~old_ok).sum()), 'to', int((~new_ok).sum()), '(plus errors among the certain ones)')
