"""EXP256: which pass does the missing repeat of a character come from; is it the same pass in different recordings? Also mouse 1 Task 2."""
import numpy as np
from nce import OUT
J = np.load(OUT / 'joint_t1.npz'); names = [str(n) for n in J['names']]; G = 2748; M = []
for r in range(8): P = J['post'][r]; M.append(P.sum(1).argmin(1))          # pass not used by the four training repeats
z = np.load(OUT / 'groups_mice1_5.npz'); g = z['R'].argmax(1); w = z['passes'].reshape(G, 4, 5).sum(1).argmin(1); x = np.zeros(G, int); x[g] = w; M.append(x); names.append('mice1_5'); M = np.array(M)
print(names); print('share of characters with the same missing pass (chance .20)'); print(np.round((M[:, None] == M[None]).mean(2), 3)); print('missing pass counts', [np.bincount(q, minlength=5).tolist() for q in M])
print('pass order of repeats 0-3 (share of trials of repeat k in pass p), recording 1'); print(np.round(J['post'][0].mean(0), 2))
