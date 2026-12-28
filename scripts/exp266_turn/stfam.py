"""EXP266: sheet per kind of structure: the shapes whose best structure picture is of that kind and leads the best practice picture most (believed picture / best structure picture / best practice picture).
Kinds: frames closed (囗), frames open (门 冂 匚 凵 勹 几), half frames (厂 广 尸 疒 虍), line below, line above. A DIAGNOSIS on this computer.      usage: stfam.py mouse out.png [per=10]"""
import sys
import numpy as np
from pathlib import Path
from PIL import Image
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
m, out = sys.argv[1], sys.argv[2]; per = int(sys.argv[3]) if len(sys.argv) > 3 else 10
d = data(m, 6, '_famb', 300, .5, None, 'oofu'); P, noise, H, Q = d['P'], d['noise'], d['H'], d['Q']
lin = np.load(f'/tmp/siclink262/up_e/lin_{m}.npz'); CX = (np.load(T / f'e_{m}_6_st.npz')['pred'].astype('f4') @ lin['lin'] + lin['off'])[2748:]
zx = np.load(T / 'poolst.npz'); IX = zx['images'][2748:]; part = zx['code'][2748:] // 1000; IP = np.load(T / 'pool.npz')['images']
L = np.linalg.cholesky(np.linalg.inv(H @ H.T + np.diag(noise**2 / 20)).astype('f8')).astype('f4'); ql, WP, WX = Q @ L, P @ L, CX @ L
ep, ex = ql @ WP.T - .5 * (WP**2).sum(1), ql @ WX.T - .5 * (WX**2).sum(1); bp = ep.max(1)
K = {'closed frame': [0], 'open frame': [1, 2, 3, 4, 11, 12], 'half frame': [5, 6, 7, 8, 13], 'line below': [14], 'line above': [15], 'radical left': list(range(16, 34)), 'part above': list(range(34, 43)), 'part below': list(range(43, 51))}
z = np.load(f'/tmp/siclink260/states_r4_{m}.npz'); bel = lambda s: (z['images'][z['idx'][s]] >= 128).mean(0)
S = np.zeros((len(K) * 3 * 66, per * 66), 'u1')
for a, (name, ks) in enumerate(K.items()):
    sel = np.isin(part, ks); e = ex[:, sel]; lead = e.max(1) - bp; j = np.flatnonzero(sel)[e.argmax(1)]; o = np.argsort(-lead)[:per]
    print(f'{m} {name:13s} ({int(sel.sum())} pictures): shapes with a lead > 0: {int((lead > 0).sum())}, > 5: {int((lead > 5).sum())}, > 10: {int((lead > 10).sum())} | ten largest leads ' + ' '.join(f'{x:+.0f}' for x in lead[o][:10]))
    for b, s in enumerate(o):
        for r, pic in enumerate((bel(s) / max(bel(s).max(), 1e-6) * 255, IX[j[s]], IP[ep[s].argmax()])):
            S[(a * 3 + r) * 66 + 1:(a * 3 + r) * 66 + 65, b * 66 + 1:b * 66 + 65] = pic
Image.fromarray(S).save(out)
