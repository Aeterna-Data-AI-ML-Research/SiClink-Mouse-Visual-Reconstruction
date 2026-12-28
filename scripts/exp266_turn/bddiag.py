"""EXP266, guess sixteen: per set of border sides, how many new shapes does the best bordered picture (border.py) explain better than the best picture of the practice set AND of the structure set,
with a sheet per set of sides (believed picture / best bordered picture / best other picture). Control: responses simulated from bordered pictures themselves (true one kept, and struck out),
and the real 343 check characters (ordinary characters: should not prefer borders).      A DIAGNOSIS on this computer.      usage: bddiag.py mouse out.png [per=12]"""
import sys
import numpy as np
from pathlib import Path
from PIL import Image
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
from border import SIDES
m, out = sys.argv[1], sys.argv[2]; per = int(sys.argv[3]) if len(sys.argv) > 3 else 12; rng = np.random.default_rng(2)
d = data(m, 6, '_famb', 300, .5, None, 'oofu'); P, noise, H, Q = d['P'], d['noise'], d['H'], d['Q']
lin = np.load(f'/tmp/siclink262/up_e/lin_{m}.npz'); cx = lambda tag: (np.load(T / f'e_{m}_6_{tag}.npz')['pred'].astype('f4') @ lin['lin'] + lin['off'])[2748:]
CB, CS = cx('bd'), cx('st'); zb = np.load(T / 'poolborder.npz'); IB = zb['images'][2748:]; code = zb['code'][2748:]; side = code // 100000; IP = np.concatenate([np.load(T / 'pool.npz')['images'], np.load(T / 'poolst.npz')['images'][2748:]])
PO = np.concatenate([P, CS])


def ev(q, C, K):
    L = np.linalg.cholesky(np.linalg.inv(H @ H.T + np.diag(noise**2 / K)).astype('f8')).astype('f4'); W = C @ L; return (q @ L) @ W.T - .5 * (W**2).sum(1)


eo, eb = ev(Q, PO, 20), ev(Q, CB, 20); bo = eo.max(1); lead = eb.max(1) - bo; j = eb.argmax(1)
print(f'{m}: {len(CB)} bordered pictures against {len(PO)} others | lead of the best bordered picture: mean {lead.mean():+.1f}, shapes > 0: {int((lead > 0).sum())}, > 5: {int((lead > 5).sum())}, > 10: {int((lead > 10).sum())}, > 20: {int((lead > 20).sum())}')
z = np.load(f'/tmp/siclink260/states_r4_{m}.npz'); bel = lambda s: (lambda b: b / max(b.max(), 1e-6) * 255)((z['images'][z['idx'][s]] >= 128).mean(0))
S = np.zeros((len(SIDES) * 3 * 66, per * 66), 'u1'); tot = np.zeros(300, bool)
for a, name in enumerate(SIDES):
    sel = side == a; e = eb[:, sel]; ld = e.max(1) - bo; jj = np.flatnonzero(sel)[e.argmax(1)]; o = np.argsort(-ld)[:per]; tot |= ld > 5
    print(f'   sides {name:5s}: shapes with a lead > 0: {int((ld > 0).sum()):3d}, > 5: {int((ld > 5).sum()):3d}, > 10: {int((ld > 10).sum()):3d} | largest ' + ' '.join(f'{x:+.0f}' for x in ld[o][:8]) + ' | gap .11 / .20 among the best with a lead > 0: ' + ' / '.join(str(int(((code[jj[ld > 0]] // 10000) % 10 == g).sum())) for g in (0, 1)))
    for b, s in enumerate(o):
        for r, pic in enumerate((bel(s), IB[jj[s]], IP[eo[s].argmax()])): S[(a * 3 + r) * 66 + 1:(a * 3 + r) * 66 + 65, b * 66 + 1:b * 66 + 65] = pic
print(f'   shapes with a lead > 5 for some set of sides: {int(tot.sum())} of 300')
Image.fromarray(S).save(out); np.savez(f'/tmp/siclink262/bdlead_{m}.npz', lead=lead, best=j, code=code[j])
# controls
Lh = np.linalg.cholesky(H @ H.T + np.diag(noise**2 / 20) + 1e-6 * np.eye(len(H)))
i = rng.choice(len(CB), 300, replace=False); q = CB[i] + rng.standard_normal((300, H.shape[0])).astype('f4') @ Lh.T.astype('f4'); e1, e2 = ev(q, PO, 20), ev(q, CB, 20); l1 = e2.max(1) - e1.max(1); e2[np.arange(300), i] = -1e9; l2 = e2.max(1) - e1.max(1)
print(f'   control, simulated from bordered pictures: lead with the true one among them: mean {l1.mean():+.1f}, share > 5: {np.mean(l1 > 5):.2f} | true one struck out: mean {l2.mean():+.1f}, share > 5: {np.mean(l2 > 5):.2f}')
held = d['held']; keep = np.ones(len(PO), bool); e1, e2 = ev(d['Y'][held], PO, 5), ev(d['Y'][held], CB, 5); l3 = e2.max(1) - e1.max(1)
print(f'   control, real check characters (ordinary, 5 repeats): lead of the best bordered picture: mean {l3.mean():+.1f}, share > 0: {np.mean(l3 > 0):.2f}, > 5: {np.mean(l3 > 5):.3f}')
