"""EXP266: do the believed pictures of the 300 shapes share halves in a few big groups (a small stock of parts)? Per half (left, right, top, bottom, and the whole) the shapes are clustered by the correlation of
that half of the believed average picture (average linkage, cut at .75); printed: sizes of the largest groups and how many shapes sit in groups of 4 or more. Sheet: per half the average picture of its 12 largest groups.
Control: the TRUE pictures of 300 random training characters, blurred to the same sharpness is not possible here, so the control is the believed pictures of ... none; read it against the whole-picture row.
A DIAGNOSIS on this computer.      usage: parts.py mouse out.png"""
import sys
import numpy as np
from PIL import Image
from scipy.cluster.hierarchy import linkage, fcluster
m, out = sys.argv[1], sys.argv[2]
z = np.load(f'/tmp/siclink262/grid_r4_{m}.npz'); A = z['A']
rows = []
for k in ('left', 'right', 'top', 'bottom', 'W'):
    C = z[k]; D = 1 - C; np.fill_diagonal(D, 0); iu = np.triu_indices(len(C), 1)
    lab = fcluster(linkage(D[iu], 'average'), .25, 'distance'); n = np.bincount(lab); o = np.argsort(-n)
    print(f'{m} {k:6s}: groups {len(n) - 1}, largest {list(n[o][:14])}, shapes in groups of 4 or more {n[n >= 4].sum()}, of 8 or more {n[n >= 8].sum()}')
    rows.append([A[lab == g].mean(0) for g in o[:12]])
S = np.zeros((5 * 66, 12 * 66), 'u1')
for r, row in enumerate(rows):
    for a, p in enumerate(row):
        S[r * 66 + 1:r * 66 + 65, a * 66 + 1:a * 66 + 65] = (p / max(p.max(), 1e-6) * 255).astype('u1')
Image.fromarray(S).resize((12 * 66 * 2, 5 * 66 * 2), Image.NEAREST).save(out)
