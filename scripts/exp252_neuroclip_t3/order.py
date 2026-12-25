"""EXP252: rank glyphs by how often they compete to be the output, so the exact OCF table fills useful rows first."""
import sys, numpy as np
from siclink.exp121_core.common import fold_ctx, util_t3
use = np.zeros(2748)
for f in (0, 1):
    ids = np.asarray(fold_ctx(f)['ids']); u = util_t3(f)
    for m in ('mice1', 'mice2'):
        for j in range(3):
            e = np.load(f'.cache_tmp/exp216_220/outer_ref_f{f}_{m}_s{j}.npy') @ u.T
            r = (-e).argpartition(30, 1)[:, :30]; np.add.at(use, ids[r].ravel(), 1); np.add.at(use, ids[e.argmax(1)], 30)
o = np.argsort(-use, kind='stable'); np.save(sys.argv[1] + '/order.npy', o)
print('rows covering 90/99% of use', [(np.cumsum(use[o]) / use.sum() < q).sum() for q in (.9, .99)])
