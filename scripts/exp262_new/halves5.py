"""EXP262: a sheet of the halves that the real Task 4 shapes choose most often (halves4.py), to SEE the stock of parts. A DIAGNOSIS on this computer.   usage: halves5.py mouse out.png"""
import sys
import numpy as np
from pathlib import Path
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp260_task4'))
import halves3
m = sys.argv[1]
base = np.load('/tmp/siclink262/up_h/train2748.npz')['images']
rows = []
for v, axis, word in ((0, 1, ('left', 'right')), (2, 0, ('upper', 'lower'))):
    z = np.load(f'/tmp/siclink262/halves_{m}_{v}.npz')
    pos = halves3.cut(base, axis)[0]
    cl = z['clean']
    for side, t in ((0, z['ta']), (1, z['tb'])):
        n = np.bincount(t, minlength=len(cl))
        top = np.argsort(-n)[:20]
        print(f'{word[side]} halves chosen most often: ' + ' '.join(str(int(n[k])) for k in top), '| shapes covered by the 20 most frequent:', int(n[top].sum()), 'by the 60 most frequent:', int(np.sort(n)[::-1][:60].sum()))
        pics = []
        for k in top:
            x = base[cl[k]].copy()
            g = np.arange(64)
            keep = (g < pos[cl[k]]) if side == 0 else (g >= pos[cl[k]])
            x = x * (keep[None, :] if axis == 1 else keep[:, None])          # only the half that was chosen
            pics.append(x)
        rows.append(np.stack(pics))
sheet = np.zeros((len(rows) * 68, 20 * 68), 'uint8')
for r, pics in enumerate(rows):
    for q, x in enumerate(pics):
        sheet[r * 68 + 2:r * 68 + 66, q * 68 + 2:q * 68 + 66] = x
Image.fromarray(sheet).resize((20 * 68 * 2, len(rows) * 68 * 2), Image.NEAREST).save(sys.argv[2])
