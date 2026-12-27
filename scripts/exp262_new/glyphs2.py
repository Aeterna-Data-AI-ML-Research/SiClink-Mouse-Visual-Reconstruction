"""EXP262: do the glyphs of the hosts' font without a character code (glyphs.py: regional forms and others) explain the real Task 4 shapes?
Because a regional form is a near copy of the mainland form that the practice set holds, the plain share of best images says little. Reported per group of shapes:
  best image of all is a glyph without a code; lead of the best such glyph over the best practice image; and, where the best practice image is a named font character with regional forms,
  whether one of ITS OWN regional forms beats it and by how much.
Yardsticks at 20 repeats: shapes simulated from regional forms (truth among the new glyphs), from font characters of the practice set (truth is the mainland form), check characters (5 repeats, truth is a training picture).
A DIAGNOSIS on this computer; nothing is fitted to the test recordings.      usage: glyphs2.py mouse cloud_dir file_number"""
import sys
import time
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
t0, m, CL, k = time.time(), sys.argv[1], Path(sys.argv[2]), sys.argv[3]
rng = np.random.default_rng(4)
z = np.load('/tmp/siclink262/glyphs.npz')
tag, base, gimg = z['tag'], z['base'], z['images']
han = ((base >= 0x3400) & (base <= 0x9FFF)) | (base >= 0x20000)
cat = np.where(han & (np.char.find(tag, 'locl') >= 0), 0, np.where(tag == '', 2, 1))        # 0 regional form of a Chinese character, 1 other feature, 2 no feature
CAT = ['regional form of a Chinese character', 'other sign with a feature', 'no feature']
d = data(m, 6, '_famb', 300, .5, None, 'oofu')
P, Y, noise, H, held, Q = d['P'], d['Y'], d['noise'], d['H'], d['held'], d['Q']
C = np.load(CL / f'hvP_{m}_{k}.npy').astype('f4')
assert len(C) == len(tag), (len(C), len(tag))
M = P.shape[1]
pool = np.load(T / 'pool.npz')
kind, pimg = pool['kind'], pool['images']
# the mainland form of each regional glyph, if it is a practice image: found by its picture (the practice set keeps font pictures as drawn)
import glob
code = {}
for f in sorted(glob.glob('/Volumes/pics/kaggle/SiClink/Untitled/runs/exp227_cleanroom_t1/rest*.npz')):
    q = np.load(f)
    for c, im in zip(q['chars'], q['images']):
        code[im.tobytes()] = ord(str(c))
pcp = np.array([code.get(pimg[i].tobytes(), 0) if kind[i] <= 1 else 0 for i in range(len(pimg))])
where = {c: i for i, c in enumerate(pcp) if c}
home = np.array([where.get(int(b), -1) for b in base])                       # practice image of the mainland form, -1 if it is not there (training look-alikes, Task 1 characters)
print(f'{m}: {len(C)} glyphs without a code: ' + ', '.join(f'{CAT[c]} {np.sum(cat == c)}' for c in range(3)) + f' | regional forms whose mainland form is a practice image: {np.sum((cat == 0) & (home >= 0))} | {time.time() - t0:.0f}s', flush=True)
dist = np.array([np.abs(gimg[i].astype('i2') - pimg[home[i]].astype('i2')).mean() if home[i] >= 0 else -1 for i in np.flatnonzero(cat == 0)[::20]])
print(f'   a regional form against its mainland form, mean difference of the pictures: median {np.median(dist[dist >= 0]):.1f} of 255, a tenth below {np.quantile(dist[dist >= 0], .1):.1f}, a tenth above {np.quantile(dist[dist >= 0], .9):.1f}')
ALL = np.concatenate([P, C])
NP = len(P)
byhome = {}
for i in np.flatnonzero((cat == 0) & (home >= 0)):
    byhome.setdefault(int(home[i]), []).append(NP + i)


def run(name, q, K, truth=None):
    A = np.linalg.inv(H @ H.T + np.diag(noise**2 / K))
    XA = ALL @ A
    h = .5 * (XA * ALL).sum(1)
    best, lead, own, bc = [], [], [], []
    rank = []
    for i in range(0, len(q), 64):
        e = q[i:i + 64] @ XA.T - h
        bp = e[:, :NP].argmax(1)
        best.append(e.argmax(1)); lead.append(e[:, NP:].max(1) - e[:, :NP].max(1)); bc.append(e[:, NP:].argmax(1))
        for r, b in enumerate(bp):
            v = byhome.get(int(b))
            own.append(e[r, v].max() - e[r, b] if v else np.nan)
        if truth is not None:
            rank.append((e > e[np.arange(len(e)), truth[i:i + 64]][:, None]).sum(1))
    best, lead, own, bc = np.concatenate(best), np.concatenate(lead), np.array(own), np.concatenate(bc)
    isn = best >= NP
    cb = cat[np.clip(best - NP, 0, None)]
    ok = ~np.isnan(own)
    s = (f'   {name:58s} best image of all without a code: {isn.mean():5.1%} (regional {np.mean(isn & (cb == 0)):5.1%}, other {np.mean(isn & (cb == 1)):4.1%}, no feature {np.mean(isn & (cb == 2)):4.1%}) | lead {lead.mean():+6.2f}, above 0 / 3 / 8: {np.mean(lead > 0):.0%} / {np.mean(lead > 3):.0%} / {np.mean(lead > 8):.0%}'
         f' | best practice image has regional forms: {ok.mean():.0%}; its own form beats it in {np.mean(own[ok] > 0):.0%}, by {np.nanmean(own):+.2f}')
    if truth is not None:
        rank = np.concatenate(rank)
        s += f' | TRUE image first {np.mean(rank == 0):.0%}, in the first 5: {np.mean(rank < 5):.0%}'
    print(s, flush=True)
    return dict(best=best, lead=lead, own=own, bc=bc)


f = np.load(T / f'f_{m}_6.npz')
Z = (f['te'].astype('f4').reshape(-1, f['te'].shape[2]) @ d['lin']).reshape(300, 20, -1) + d['off']
sim = lambda idx, K: ALL[idx] + rng.normal(size=(len(idx), M)).astype('f4') @ H.T + rng.normal(size=(len(idx), M)).astype('f4') * noise / K**.5
run('check characters, 5 repeats', Y[held], 5)
run('real shapes, 5 of their repeats', np.stack([Z[i, rng.choice(20, 5, replace=False)].mean(0) for i in range(300)]), 5)
o = run('real shapes, 20 repeats', Q, 20)
reg = np.flatnonzero((cat == 0) & (home >= 0))
pick = NP + rng.choice(reg, 300, replace=False)
run('simulated: regional forms (truth has no code), 20 repeats', sim(pick, 20), 20, truth=pick)
run('simulated: regional forms, 5 repeats', sim(pick, 5), 5, truth=pick)
fo = rng.choice(np.array(sorted(byhome)), 300, replace=False)
run('simulated: their mainland forms (truth in the set), 20', sim(fo, 20), 20, truth=fo)
nf = np.flatnonzero(cat == 2)
if len(nf) >= 300:
    pk = NP + rng.choice(nf, 300, replace=False)
    run('simulated: glyphs no feature reaches, 20 repeats', sim(pk, 20), 20, truth=pk)
lang = [t for t in ('JAN', 'KOR', 'ZHT', 'ZHH')]
bt = tag[o['bc']]
print('   real shapes, 20 repeats: the best glyph without a code is reached by: ' + ', '.join(f'{l} {np.mean(np.char.find(bt, "locl:" + l) >= 0):.0%}' for l in lang) + f', no feature {np.mean(bt == ""):.0%} | '
      + 'share of these among all such glyphs: ' + ', '.join(f'{l} {np.mean(np.char.find(tag, "locl:" + l) >= 0):.0%}' for l in lang) + f', no feature {np.mean(tag == ""):.0%}')
order = np.argsort(-o['lead'])[:40]
print('   the 40 largest leads: ' + ' '.join((chr(int(base[o["bc"][i]])) if base[o["bc"][i]] else "?") + f'{o["lead"][i]:+.0f}' for i in order))
np.savez(f'/tmp/siclink262/glyphs2_{m}.npz', lead=o['lead'], bc=o['bc'], best=o['best'], own=o['own'])
print(f'   {time.time() - t0:.0f}s')
