"""EXP268: the scaffold along the session, real data (all four training trials known, passes t3). Per part of the session and recording:
known = share of places holding a sure known trial; cont = how alike the rests (activity minus the character's usual response) of direct neighbours are, as correlation, 100 = session mean;
cont2 = the same two places apart; spk = mean spikes of the known trials there.   A wrong stretch of the recovered order shows as a drop of cont with spk and known unchanged.
usage: scaffprof.py mouse [parts=40]"""
import sys
import numpy as np
sys.path.insert(0, '../exp256_order_v2')
from passchain import G
from clues6 import CH
from clues7 import rests
m = sys.argv[1]; NB = int(sys.argv[2]) if len(sys.argv) > 2 else 40
seq = np.concatenate([p * G + ch for p, ch in CH]); brk = np.cumsum([len(ch) for p, ch in CH])[:-1]
rows = {k: [] for k in ('known', 'cont', 'cont2', 'spk')}
for j in range(1, 5):
    E, M, mean, T, share = rests(m, j, {i: np.array([], int) for i in range(1, 5)}, 't3', 2)
    F = E.shape[2]; e = E.reshape(5 * G, F)[seq]; k = M.reshape(-1)[seq] > 0; e = e / (e.std(0) + 1e-9)
    part = np.arange(5 * G) * NB // (5 * G)
    def co(lag):
        ok = k[:-lag] & k[lag:]; ok[np.clip(np.r_[[b - q for b in brk for q in range(1, lag + 1)]], 0, len(ok) - 1)] = False      # no pairs across the end of a chain
        d = (e[:-lag] * e[lag:]).sum(1) / F
        return np.array([d[ok & (part[:-lag] == i)].mean() for i in range(NB)]), d[ok].mean()
    c1, m1 = co(1); c2, m2 = co(2)
    rows['known'].append([k[part == i].mean() for i in range(NB)]); rows['cont'].append(100 * c1 / m1); rows['cont2'].append(100 * c2 / m1)
    # spikes: sqrt counts in 2 halves -> counts
    print(f'{m} recording {j}: share of the rest explained by the character {share:.3f}; mean neighbour correlation of rests {m1:.4f}, two apart {m2:.4f}; known places {k.mean():.4f}', flush=True)
R = {a: np.array(b) for a, b in rows.items() if b}
print('part: places | known (4 recordings) | neighbours alike, 100 = mean (4 recordings) | two apart')
for i in range(NB):
    f = lambda a, fmt: ' '.join(fmt % x for x in R[a][:, i])
    lo = ' *' if (R['cont'][:, i] < 70).sum() >= 2 else ''
    print(f'  {i:2d}: {i * 5 * G // NB:5d}-{(i + 1) * 5 * G // NB - 1:5d} | {f("known", "%.2f")} | {f("cont", "%4.0f")} | {f("cont2", "%4.0f")}{lo}')
