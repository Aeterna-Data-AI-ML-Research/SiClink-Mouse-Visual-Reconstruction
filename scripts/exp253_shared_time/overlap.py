"""EXP253: do any two trials of a session share the same recorded spikes (overlapping windows)?

Hashes runs of four consecutive spikes: units plus exact 30 kHz intervals. Real overlap would repeat such runs across trials.
"""
import json
import numpy as np
from drift import D, cat


def grams(z, k=4):
    p, t, u = z['trial_ptr'], z['spike_samples'].astype(np.int64), z['unit_index'].astype(np.int64)
    n = len(p) - 1; tr = np.repeat(np.arange(n), np.diff(p)); o = np.lexsort((u, t, tr)); t, u, tr = t[o], u[o], tr[o]
    ok = tr[k - 1:] == tr[:-(k - 1)]
    h = np.zeros(len(t) - k + 1, dtype=np.uint64)
    for a in range(k):
        h = h * np.uint64(1000003) + u[a:len(u) - k + 1 + a].astype(np.uint64)
        if a: h = h * np.uint64(1000003) + (t[a:len(t) - k + 1 + a] - t[a - 1:len(t) - k + a]).astype(np.uint64)
    return h[ok], tr[:-(k - 1)][ok], t[:-(k - 1)][ok]


for m in ('mice1', 'mice2'):
    for s in range(1, 6):
        H, F, S, info = [], [], [], []
        for b in cat['blocks']:
            if b['mouse'] == m and b['session'] == f'session{s}':
                with np.load(D / b['path']) as q: z = {k: q[k] for k in q.files}
                h, tr, t = grams(z); H.append(h); F.append(tr + 1000000 * len(info)); S.append(t)
                info.append((b['split'], b.get('task'), len(z['trial_ptr']) - 1, int(z['spike_samples'].min()), int(z['spike_samples'].max())))
        H, F, S = map(np.concatenate, (H, F, S)); o = np.argsort(H, kind='stable'); H, F, S = H[o], F[o], S[o]
        e = np.flatnonzero((H[1:] == H[:-1]) & (F[1:] != F[:-1]))
        d = np.abs(S[e + 1] - S[e]) / 30
        print(m, s, info, '| 4-spike runs', len(H), 'repeated in another trial', len(e), 'median time offset ms', round(float(np.median(d)), 1) if len(e) else None, flush=True)
