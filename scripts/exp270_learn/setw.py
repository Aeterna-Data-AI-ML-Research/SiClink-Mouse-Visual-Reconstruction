"""EXP270 (Dec 28, after the hosts' FAQ 773616 allowed learning from the unlabelled Task 4 recordings): learn only a FEW weights from the 300 real responses of a mouse.
Input: /tmp/siclink262/kindmass_{tag}_{mouse}.npz (post.py kinds=1): log mass per shape and finer kind without weights.
Sets: usual set (its inner weights stay as they are), rare Unicode, broad set, three new kinds, programs, dense set. One share per set learned by EM (5 free numbers),
optionally the programs split into their five source files (9 free numbers). Judged half to half (learned on 150 shapes, evidence of the other 150), 40 splits.
Printed as the multiple of the weight of one font character per picture, which is what post.py rare=pool:tag:weight takes.      usage: setw.py mouse [tag=k4] [split=0|1]"""
import sys
import numpy as np
from scipy.special import logsumexp
m = sys.argv[1]; arg = dict(tag='k4', split='0'); arg.update(a.split('=') for a in sys.argv[2:])
z = np.load(f'/tmp/siclink262/kindmass_{arg["tag"]}_{m}.npz'); sub, L, n, w0 = z['sub'], z['without'].astype('f8'), z['n'].astype('f8'), z['w'].astype('f8')
pw = w0 / n; font = pw[sub == 1][0]                                           # present weight per picture; kind 1 = font characters
names = ['usual', 'rare', 'broad', 'new kinds', 'programs', 'dense']
grp = np.where(sub < 45, 0, np.where(sub >= 50000, 1, sub // 1000 - 44)).astype(int)
if arg['split'] == '1':
    c = sub % 1000; pg = (sub // 1000 == 48) & (sub < 50000); cut = [1, 17, 56, 80, 115, 150]
    for i in range(5): grp[pg & (c >= cut[i]) & (c < cut[i + 1])] = 6 + i
    grp[grp == 4] = 6; names += [f'programs{i + 1}' for i in range(5)]
used = np.unique(grp); S = len(used)
inner = np.where(grp == 0, np.log(pw.clip(1e-300)), 0.)                        # inside the usual set the present weights; inside an added set every picture alike
M = np.stack([logsumexp(L[:, grp == g] + inner[grp == g], 1) for g in used], 1)   # log mass of each set per shape (unnormalised inside)
N = np.array([(pw[grp == g] * n[grp == g]).sum() if g == 0 else n[grp == g].sum() for g in used])   # normaliser of the inner weights
M = M - np.log(N)                                                             # now: mean evidence of a picture drawn from the set
def em(Ms, steps=500):
    lp = np.full(S, -np.log(S))
    for _ in range(steps):
        r = np.exp(Ms + lp - logsumexp(Ms + lp, 1, keepdims=True)); lp = np.log(r.mean(0).clip(1e-9)); lp -= logsumexp(lp)
    return lp
ev = lambda Ms, lp: logsumexp(Ms + lp, 1).mean()
def share(f):                                                                # prior share when every added picture has f[g] times the weight of a font character
    s = np.array([N[i] if g == 0 else f[i] * font * N[i] for i, g in enumerate(used)]); return np.log(s / s.sum())
def factor(lp): return np.exp(lp - lp[0]) * N[0] / (N * font)                 # multiple of a font character's weight per picture
for lab, f in (('all added x1', np.ones(S)), ('all added x4', np.full(S, 4.)), ('all added x8', np.full(S, 8.))):
    f = f.copy(); f[np.array([names[g] for g in used]) == 'rare'] = 1.; print(f'{m} {lab} (rare x1): evidence {ev(M, share(f)):.3f} | shares ' + ' '.join(f'{names[g]} {v:.3f}' for g, v in zip(used, np.exp(share(f)))))
lp = em(M); fa = factor(lp)
print(f'{m} learned ({S - 1} free numbers): evidence {ev(M, lp):.3f} | shares ' + ' '.join(f'{names[g]} {v:.3f}' for g, v in zip(used, np.exp(lp))))
print('   weight per picture, in font characters: ' + ' '.join(f'{names[g]} x{v:.2f}' for g, v in zip(used, fa)))
rng = np.random.default_rng(0); now = share(np.where(np.array([names[g] for g in used]) == 'rare', 1., 4. if m == 'mice1' else 8.)); g_, h_ = [], []
for _ in range(40):
    p = rng.permutation(len(M)); a, b = p[:len(M) // 2], p[len(M) // 2:]; l_ = em(M[a]); g_.append(ev(M[b], l_) - ev(M[b], now)); h_.append(ev(M[b], .5 * (l_ + now) - logsumexp(.5 * (l_ + now))) - ev(M[b], now))
print(f'   half to half against the weights in use: {np.mean(g_):+.3f} +- {np.std(g_):.3f} nats per shape; half-way weights {np.mean(h_):+.3f}')
r = np.exp(M + lp - logsumexp(M + lp, 1, keepdims=True)); r0 = np.exp(M + now - logsumexp(M + now, 1, keepdims=True))
print('   belief per set, in use -> learned: ' + ' '.join(f'{names[g]} {a:.2f}->{b:.2f}' for g, a, b in zip(used, r0.mean(0), r.mean(0))) + f' | shapes with more than half of the belief in the programs: {(r0[:, [i for i, g in enumerate(used) if names[g].startswith("programs")]].sum(1) > .5).sum()} -> {(r[:, [i for i, g in enumerate(used) if names[g].startswith("programs")]].sum(1) > .5).sum()}')
np.savez(f'/tmp/siclink262/setw_{m}_{arg["split"]}.npz', names=[names[g] for g in used], factor=fa, share=np.exp(lp))
