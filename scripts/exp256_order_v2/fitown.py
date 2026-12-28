"""EXP264: fitq.py with weights that lean towards the recording itself: half of its hidden trials (counted k times) join the three other recordings, the other half is judged. (EXP264: quick measure for clues of assign6.py: held-out bits (fit on three recordings, the fourth judged) of the true character within the 160 listed places, hidden rehearsal trials only, without the one-to-one matching.
usage: fitown.py mouse SPEC SPEC ...     SPEC = file tag:columns joined with +, e.g. 8c:0,1,2+7:0,1   ('' = nothing added); D = dump columns (dumpcols.py)"""
import sys
import numpy as np
from scipy.special import logsumexp
m, specs = sys.argv[1], sys.argv[2:]
TAGS = dict(mice2='cf0P,crfP,cf2P,crf2P,gf0,grf,k8f,k9f', mice1='cf0P,crfP,c0P,cr0P,k8f,k9f')[m]
sys.argv = ['assign6.py', m, TAGS, 'reh=p2', 'free=t2', 'cut=hmm']
import assign6 as A
from nce import OUT
from passchain import G
D = A.load('p2', TAGS.split(','), 't2'); X0 = [d['X'] for d in D]


def col(tag, j, n):
    f = {'6': f'clue6_p2_t2_{m}_{j}.npy', '7': f'clue7_p2_t2_{m}_{j}.npy'}.get(tag, f'clue{tag}_p2_t2_{m}_{j}.npy'); c = np.load(OUT / f).astype('f8'); return c if len(c) == n else np.concatenate([np.zeros((n - len(c),) + c.shape[1:]), c])



sp = specs[0]
for i, d in enumerate(D):
    C = [X0[i]]
    for q in [q for q in sp.split('+') if q]: t, k = q.split(':'); c = col(t, i + 1, len(X0[i]))[:, :, [int(a) for a in k.split(',')]]; C.append(c - c.mean(1, keepdims=True))
    d['X'] = np.concatenate(C, 2)
part = lambda d, s: dict(d, X=np.concatenate([d['X'][:G], d['X'][G:][s]]), logp=np.concatenate([d['logp'][:G], d['logp'][G:][s]]), gap=np.concatenate([d['gap'][:G], d['gap'][G:][s]]), hid=d['hid'][s], clue=(np.broadcast_to(d['clue'], (len(d['X']), 160))[np.concatenate([np.arange(G), G + s])]))
res = {}
for k in (0, 1, 3, 8):
    b = []
    for j in range(4):
        n = len(D[j]['hid']); pm = np.random.default_rng(j).permutation(n); bb = np.zeros(n) * np.nan
        for f in (0, 1):
            tr, te = np.sort(pm[f::2]), np.sort(pm[1 - f::2]); L = [D[i] for i in range(4) if i != j] + [part(D[j], tr)] * k; w = A.fit(L, range(len(L))); d = part(D[j], te); x = d['X'][G:].copy(); x[:, :, 0] = d['logp'][G:]; s = x @ w + d['clue'][G:]; h = d['gap'][G:] % G == d['hid'][:, None]; ok = h.any(1)
            lp = s - logsumexp(s, 1, keepdims=True); bb[te[ok]] = np.log2(np.where(h, np.exp(lp), 0).sum(1) + 1e-12).clip(-9)[ok]
        b.append(bb[~np.isnan(bb)])
    res[k] = np.concatenate(b); e = res[k] - res[0]; print(f'{m} own recording counted {k} times: bits {res[k].mean():+.4f} ({e.mean():+.4f} +- {e.std() / len(e)**.5:.4f}), per recording {[round(float(q.mean()), 3) for q in b]}', flush=True)
