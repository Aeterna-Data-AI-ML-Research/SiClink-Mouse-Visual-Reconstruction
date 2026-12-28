"""EXP264: quick measure for clues of assign6.py: held-out bits (fit on three recordings, the fourth judged) of the true character within the 160 listed places, hidden rehearsal trials only, without the one-to-one matching.
usage: fitq.py mouse SPEC SPEC ...     SPEC = file tag:columns joined with +, e.g. 8c:0,1,2+7:0,1   ('' = nothing added); D = dump columns (dumpcols.py)"""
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


base = None
for sp in specs:
    for i, d in enumerate(D):
        C = [X0[i]]
        for q in [q for q in sp.split('+') if q]: t, k = q.split(':'); c = col(t, i + 1, len(X0[i]))[:, :, [int(a) for a in k.split(',')]]; C.append(c - c.mean(1, keepdims=True))
        d['X'] = np.concatenate(C, 2)
    b, r, W = [], [], []
    for j in range(4):
        w = A.fit(D, [i for i in range(4) if i != j]); d = D[j]; x = d['X'][G:].copy(); x[:, :, 0] = d['logp'][G:]; s = x @ w + np.broadcast_to(d['clue'], (len(d['X']), 160))[G:]; h = d['gap'][G:] % G == d['hid'][:, None]; ok = h.any(1); s, h = s[ok], h[ok]
        lp = s - logsumexp(s, 1, keepdims=True); b.append(np.log2(np.where(h, np.exp(lp), 0).sum(1) + 1e-12).clip(-9)); r.append(h[np.arange(len(s)), s.argmax(1)]); W.append(w[X0[0].shape[2]:])
    b, r = np.concatenate(b), np.concatenate(r); base = b if base is None else base; print(f'{m} {sp or "nothing added":34s} bits {b.mean():+.4f} ({(b - base).mean():+.4f} +- {(b - base).std() / len(b)**.5:.4f}), first in the list {100 * r.mean():.2f}% | weights {np.round(np.mean(W, 0), 2)}', flush=True)
