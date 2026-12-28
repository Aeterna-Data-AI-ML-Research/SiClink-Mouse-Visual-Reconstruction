"""EXP266: per shape, the best picture of last night's structure set (structure.py: simple characters in frames, under roofs, above or below a line, beside radicals; poolst.npz) against the best practice
picture: lead, which structure, and a sheet of the shapes with the largest lead (believed picture, best structure picture, best practice picture).
A DIAGNOSIS on this computer.      usage: stsheet.py mouse out.png [n=20]"""
import sys
import numpy as np
from pathlib import Path
from PIL import Image
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
m, out = sys.argv[1], sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 20
d = data(m, 6, '_famb', 300, .5, None, 'oofu'); P, noise, H, Q = d['P'], d['noise'], d['H'], d['Q']
lin = np.load(f'/tmp/siclink262/up_e/lin_{m}.npz'); CX = (np.load(T / f'e_{m}_6_st.npz')['pred'].astype('f4') @ lin['lin'] + lin['off'])[2748:]
zx = np.load(T / 'poolst.npz'); IX = zx['images'][2748:]; code = zx['code'][2748:]; IP = np.load(T / 'pool.npz')['images']; part = code // 1000
NAMES = ['囗', '门', '冂', '匚', '凵', '厂', '广', '尸', '疒', '辶', '廴', '勹', '几', '虍', 'line below', 'line above'] + ['left ' + c for c in '亻氵扌口讠木土月目石山虫女日火王'] + ['top ' + c for c in '艹宀⺮人穴山口日田'] + ['bottom ' + c for c in '口日土木心皿山女']
A = np.linalg.inv(H @ H.T + np.diag(noise**2 / 20)).astype('f4'); L = np.linalg.cholesky(A.astype('f8')).astype('f4')
ql, WP, WX = Q @ L, P @ L, CX @ L
ep, ex = ql @ WP.T - .5 * (WP**2).sum(1), ql @ WX.T - .5 * (WX**2).sum(1); lr = ex.max(1) - ep.max(1); j = ex.argmax(1); o = np.argsort(-lr)[:n]
print(f'{m}: {len(CX)} structure pictures | lead of the best over the best practice picture: mean {lr.mean():+.1f}, share > 0 {np.mean(lr > 0):.2f}, > 5 {np.mean(lr > 5):.2f}, > 10 {np.mean(lr > 10):.3f}')
pk = part[j]; print('   best structure per shape (count; mean lead): ' + ', '.join(f'{NAMES[k]} {int((pk == k).sum())} ({lr[pk == k].mean():+.1f})' for k in np.argsort(-np.bincount(pk, minlength=len(NAMES)))[:16]))
print('   top:', ' | '.join(f'{s}: {lr[s]:+.1f} {NAMES[part[j[s]]]} {"bold" if code[j[s]] % 1000 >= 500 else "light"} #{code[j[s]] % 500}' for s in o))
z = np.load(f'/tmp/siclink260/states_r4_{m}.npz'); B = np.stack([(z['images'][r] >= 128).mean(0) for r in z['idx'][o]])
S = np.zeros((3 * 66, n * 66), 'u1')
for a, s in enumerate(o):
    for r, pic in enumerate((B[a] * 255, IX[j[s]], IP[ep[s].argmax()])):
        S[r * 66 + 1:r * 66 + 65, a * 66 + 1:a * 66 + 65] = pic
Image.fromarray(S).resize((n * 66 * 2, 3 * 66 * 2), Image.NEAREST).save(out)
np.savez(f'/tmp/siclink262/stlead_{m}.npz', lead=lr, best=j, part=pk)
