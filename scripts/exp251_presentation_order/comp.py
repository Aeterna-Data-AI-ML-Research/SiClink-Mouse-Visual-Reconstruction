# compact per-trial features sorted by glyph (row = glyph*4+rep in file order)
import numpy as np, sys
m, s = sys.argv[1], sys.argv[2]
z = np.load(f'train_{m}_{s}.npz')
o = np.argsort(z['y'], kind='stable')
C = z['C']
np.savez(f'c_{m}_{s}.npz', e=C[..., :8].sum(-1, dtype=np.uint8)[o], l=C[..., 40:].sum(-1, dtype=np.uint8)[o],
         a=C.sum(-1, dtype=np.uint8)[o], row=o)
