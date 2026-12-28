"""EXP262: are the new Task 4 shapes ordinary characters in another font style or weight (fonts.py)? Predicted responses of the 21,000 pictures (job92 on a rented machine), added to the practice set.
Per group of shapes: best image of all is one of the new-font pictures (by font); lead of the best such picture over the best practice image.
Yardsticks at 20 repeats: shapes simulated from each font (truth among the new pictures) and from font characters of the practice set; check characters (5 repeats, truth is a training picture).
A DIAGNOSIS on this computer; nothing is fitted to the test recordings.      usage: fonts2.py mouse cloud_dir file_number"""
import sys
import time
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
t0, m, CL, k = time.time(), sys.argv[1], Path(sys.argv[2]), sys.argv[3]
rng = np.random.default_rng(4)
z = np.load('/tmp/siclink262/fonts.npz')
font, char, names = z['font'], z['char'], [str(x) for x in z['names']]
d = data(m, 6, '_famb', 300, .5, None, 'oofu')
P, Y, noise, H, held, Q = d['P'], d['Y'], d['noise'], d['H'], d['held'], d['Q']
C = np.load(CL / f'hvP_{m}_{k}.npy').astype('f4')
assert len(C) == len(font), (len(C), len(font))
M = P.shape[1]
kind = np.load(T / 'pool.npz')['kind']
ALL = np.concatenate([P, C])
NP = len(P)
NF = len(names)
print(f'{m}: {len(C)} pictures in {NF} other fonts added to {NP} practice images; share of the new pictures {len(C) / len(ALL):.1%} | {time.time() - t0:.0f}s', flush=True)


def run(name, q, K, truth=None):
    A = np.linalg.inv(H @ H.T + np.diag(noise**2 / K))
    XA = ALL @ A
    h = .5 * (XA * ALL).sum(1)
    best, lead, bc, rank, pk = [], [], [], [], []
    for i in range(0, len(q), 64):
        e = q[i:i + 64] @ XA.T - h
        best.append(e.argmax(1)); lead.append(e[:, NP:].max(1) - e[:, :NP].max(1)); bc.append(e[:, NP:].argmax(1)); pk.append(kind[e[:, :NP].argmax(1)])
        if truth is not None:
            rank.append((e > e[np.arange(len(e)), truth[i:i + 64]][:, None]).sum(1))
    best, lead, bc, pk = np.concatenate(best), np.concatenate(lead), np.concatenate(bc), np.concatenate(pk)
    isn = best >= NP
    fb = font[np.clip(best - NP, 0, None)]
    s = (f'   {name:52s} best image of all in another font: {isn.mean():5.1%} (' + ' '.join(f'{names[i]} {np.mean(isn & (fb == i)):4.1%}' for i in range(NF)) + f') | lead {lead.mean():+6.2f}, above 0 / 3 / 8: {np.mean(lead > 0):.0%} / {np.mean(lead > 3):.0%} / {np.mean(lead > 8):.0%}')
    if truth is not None:
        rank = np.concatenate(rank)
        s += f' | TRUE image first {np.mean(rank == 0):.0%}, in the first 5: {np.mean(rank < 5):.0%}'
    print(s, flush=True)
    return dict(best=best, lead=lead, bc=bc)


f = np.load(T / f'f_{m}_6.npz')
Z = (f['te'].astype('f4').reshape(-1, f['te'].shape[2]) @ d['lin']).reshape(300, 20, -1) + d['off']
sim = lambda idx, K: ALL[idx] + rng.normal(size=(len(idx), M)).astype('f4') @ H.T + rng.normal(size=(len(idx), M)).astype('f4') * noise / K**.5
run('check characters, 5 repeats', Y[held], 5)
run('real shapes, 5 of their repeats', np.stack([Z[i, rng.choice(20, 5, replace=False)].mean(0) for i in range(300)]), 5)
o = run('real shapes, 20 repeats', Q, 20)
for i in range(NF):
    idx = np.flatnonzero(font == i)
    pick = NP + rng.choice(idx, 300, replace=False)
    run(f'simulated from font {names[i]}, 20 repeats', sim(pick, 20), 20, truth=pick)
fo = rng.choice(np.flatnonzero(kind == 1), 300, replace=False)
run('simulated: font characters of the practice set, 20', sim(fo, 20), 20, truth=fo)
# is the best other-font picture of a real shape a training character, a Task 1 character or one of the next 412 of the table?
cb = char[o['bc']]
gray = None
try:
    import json
    gray = np.array(json.load(open('/Volumes/pics/kaggle/SiClink/Untitled/runs/exp227_cleanroom_t1/match.json'))['gray_indices'])
except Exception as e:
    print('   match.json not read:', e)
if gray is not None:
    istr = np.isin(cb, gray)
    print(f'   real shapes, 20 repeats: the best other-font picture shows a training character in {istr.mean():.0%} (share of the pictures {np.isin(char, gray).mean():.0%}); a character beyond the first 3,088 of the table in {np.mean(cb >= 3088):.0%} (share {np.mean(char >= 3088):.0%})')
cs = open('/Volumes/pics/kaggle/SiClink/Untitled/.cache_tmp/bowen_calibrated/characters.txt', encoding='utf8').read().splitlines()[:3500]
order = np.argsort(-o['lead'])[:40]
print('   the 40 largest leads: ' + ' '.join(cs[int(cb[i])] + names[int(font[o["bc"][i]])][0] + f'{o["lead"][i]:+.0f}' for i in order))
np.savez(f'/tmp/siclink262/fonts2_{m}.npz', lead=o['lead'], bc=o['bc'], best=o['best'])
print(f'   {time.time() - t0:.0f}s')
