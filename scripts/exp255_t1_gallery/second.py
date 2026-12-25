"""EXP255: second opinion on the two disputed characters from the EXP227 kernel-regression encoder, which shares nothing with CrossMouse
except the recordings. Same calibration on the 300 known characters."""
import json
import numpy as np
from audit import OUT, R, pool, X2, M
P = R.parent / 'Untitled/runs/exp227_cleanroom_t1'; ch, im = pool(); z = np.load(OUT / 'audit.npz'); gal = z['gal']; ix = {c: i for i, c in enumerate(ch)}
key = {(p >= 128).tobytes(): i for i, p in reversed(list(enumerate(im)))}; v = np.load(X2 / 'v10_t1t2.npz'); L = [np.load(P / f'block{b}.npz')['full'][:, :len(ch)] for b in range(8)]
lab = {(m, s): np.array([key[(x >= 128).tobytes()] for x in v[f'task1_{m}_session{s+1}']]) for m in M for s in range(4)}
# find which block belongs to which recording by how well its scores support that recording's labels
S = np.array([[(l - l.mean(1, keepdims=True))[np.arange(340), lab[k]].mean() for k in lab] for l in L]); ks = list(lab); order = S.argmax(1); print('block -> recording', [ks[i] for i in order], 'unique', len(set(order)) == 8, 'margin over next best', (np.sort(S, 1)[:, -1] - np.sort(S, 1)[:, -2]).round(1).tolist())
tot = np.zeros((len(gal), len(ch))); per = {m: np.zeros_like(tot) for m in M}
for l, i in zip(L, order):
    l = l - l.mean(0); l = l - l.mean(1, keepdims=True)                       # remove each candidate's general appeal, estimated without labels
    for r, g in enumerate(gal):
        q = l[lab[ks[i]] == g].sum(0); tot[r] += q; per[ks[i][0]][r] += q
kn = np.flatnonzero(gal < 300); nw = np.flatnonzero(gal >= 300); rk = lambda t, i: (t[i] > t[i, gal[i]][:, None]).sum(1)
print('known ranked first', (rk(tot, kn) == 0).mean().round(3), 'inferred ranked first', (rk(tot, nw) == 0).mean().round(3), '| not first:', [ch[gal[i]] for i in nw if rk(tot, [i])[0]])
lead = np.array([np.delete(tot[r], gal[r]).max() - tot[r, gal[r]] for r in kn]); print('known: misleading leads', np.sort(lead[lead > 0]).round(1).tolist()[-8:], 'typical margin', np.median(lead).round(1))
for a, b in (('杄', '䄭'), ('圸', '㢫'), ('妟', '旻'), ('奻', '砇'), ('杍', '㺭')):
    r = int(np.flatnonzero(gal == ix[a])[0]); print(f'  {b} over {a}: kernel encoder {tot[r, ix[b]] - tot[r, ix[a]]:+.1f} (m1 {per["mice1"][r, ix[b]] - per["mice1"][r, ix[a]]:+.1f}, m2 {per["mice2"][r, ix[b]] - per["mice2"][r, ix[a]]:+.1f}) | CrossMouse {z["tot"][r, ix[b]] - z["tot"][r, ix[a]]:+.1f} (m1 {z["m1"][r, ix[b]] - z["m1"][r, ix[a]]:+.1f}, m2 {z["m2"][r, ix[b]] - z["m2"][r, ix[a]]:+.1f}) | pixels differing {((im[ix[a]] >= 128) != (im[ix[b]] >= 128)).sum()}')
