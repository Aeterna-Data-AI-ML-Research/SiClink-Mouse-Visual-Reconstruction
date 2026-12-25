"""EXP256: early and late vectors kept apart (twe5 = 0-50 ms, twl5 = 50-100 ms cleaned), for calibration"""
import numpy as np, torch; from nce import OUT, dev; from nce5 import load5, vectors; from evoked import remove, mouse_tokens; from vec5 import compress
for m in ('mice1', 'mice2'):
    R, T = mouse_tokens(m); ne, nl = load5('A', m, R[0].U), load5('L', m, R[0].U); lv = [vectors(nl, r) for r in R]; lb = remove([x[1] for x in lv], T, '')
    for j, r in enumerate(R):
        a, b = vectors(ne, r); a, b, k1 = compress(a, b); c, d, k2 = compress(lv[j][0], lb[j] * lv[j][1].std(0)); np.savez(OUT / f'twel_{m}_{j+1}.npz', ae=a.numpy(), be=b.numpy(), al=c.numpy(), bl=d.numpy(), label=r.label, kind=r.kind); print(m, j + 1, round(k1, 5), round(k2, 5), flush=True)
