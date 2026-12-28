"""EXP265, diagnosis on the Mac (Task 4 test recordings, nothing fed back): does the evidence of the real responses grow when a building program has MORE pictures? From the per-picture evidence of post.py kinds=2:
every program keeps its share of the prior, but only a random part of its pictures (1/8, 1/4, 1/2, all) at an equally larger weight each. If more pictures only repeat what is there, the evidence stays; if some new picture is closer
to the true shape, it grows. The growth per doubling, carried on, says what ten times the pictures may bring.      usage: density.py mouse [tag=k5]"""
import sys
import numpy as np
from scipy.special import logsumexp
m = sys.argv[1]; tag = sys.argv[2] if len(sys.argv) > 2 else 'k5'
z = np.load(f'/tmp/siclink262/picmass_{tag}_{m}.npz'); code, L = z['code'], z['lp'].astype('f8'); pr = np.unique(code); rng = np.random.default_rng(0)
print(f'{m}: {L.shape[1]} pictures of {len(pr)} programs, {L.shape[0]} shapes')
def run(share, name):
    out = {}
    for fr in (8, 4, 2, 1):
        v = []
        for rep in range(1 if fr == 1 else 6):
            M = np.full((len(L), len(pr)), -np.inf)
            for j, g in enumerate(pr):
                c = np.flatnonzero(code == g); k = rng.choice(c, max(1, len(c) // fr), replace=False) if fr > 1 else c
                M[:, j] = logsumexp(L[:, k], 1) - np.log(len(k))
            v.append(logsumexp(M + np.log(share), 1))
        out[fr] = np.mean(v, 0)
    d = [(out[a] - out[b]) for a, b in ((4, 8), (2, 4), (1, 2))]
    print(f'   {name}: evidence per shape with 1/8, 1/4, 1/2, all pictures: ' + ' '.join(f'{out[f].mean():.2f}' for f in (8, 4, 2, 1)) + ' | gain per doubling ' + ' '.join(f'{x.mean():+.3f}' for x in d) + f' (last +- {d[-1].std() / len(L)**.5:.3f})')
    return out
u = run(np.full(len(pr), 1 / len(pr)), 'all programs alike')
try:
    e = np.load(f'/tmp/siclink262/emw_k4_{m}.npz'); s = dict(zip(e['sub'].tolist(), e['share'].tolist())); sh = np.array([s.get(48000 + int(g), 0.) for g in pr]); sh = (sh + 1e-9) / (sh + 1e-9).sum()
    run(sh, 'programs weighted as learned  ')
except FileNotFoundError: pass
bp = code[L.argmax(1)]; srt = np.sort(L, 1)[:, ::-1]
print(f'   best picture against the 10th and the 100th best (log evidence, per shape): {np.mean(srt[:, 0] - srt[:, 9]):.2f}, {np.mean(srt[:, 0] - srt[:, 99]):.2f}; inside the best program, best against its 2nd and 5th: ' + ', '.join(f'{np.mean([np.sort(L[i, code == bp[i]])[-1] - np.sort(L[i, code == bp[i]])[-k] for i in range(len(L))]):.2f}' for k in (2, 5)))
if 'best' in z.files:
    B, sub = z['best'].astype('f8'), z['sub']; grp = {'training characters': sub == 0, 'usual set': (sub > 0) & (sub < 45000), 'broad': sub // 1000 == 46, 'new kinds': sub // 1000 == 47, 'programs': sub // 1000 == 48, 'dense': sub // 1000 == 49, 'rare Unicode': sub >= 50000}
    bb = np.stack([B[:, k].max(1) if k.any() else np.full(len(B), -np.inf) for k in grp.values()], 1); w = bb.argmax(1)
    print('   the single best picture of a shape comes from: ' + ', '.join(f'{g} {np.mean(w == i):.2f}' for i, g in enumerate(grp)) + ' | best programs picture against the best picture of all other sets: %+.2f' % np.mean(bb[:, 4] - np.delete(bb, 4, 1).max(1)))
