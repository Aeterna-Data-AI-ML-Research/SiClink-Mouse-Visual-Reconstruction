import numpy as np
from pathlib import Path
O = Path('../../runs/exp254_t1_cross_session')
for f in ('ll_mice1.npz', 'll2_mice1.npz', 'data_mice1.npz'):
    z = np.load(O / f, allow_pickle=True); print(f, {k: z[k].shape for k in z.files})
