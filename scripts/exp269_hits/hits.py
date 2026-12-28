"""EXP269: real Task 4 shapes whose picture is known with high confidence ("exact hits"), as a small set of REAL shapes with an answer.
For every shape: best candidate over the practice set, the structure set, rare Unicode (Plangothic) and, for mouse 1, the font-like joined pairs; lead = its evidence minus the best evidence
of a CLEARLY DIFFERENT picture (ink overlap below .5 with it), 20 repeats. Shapes with a lead of LEAD or more are saved with the best candidate's picture as the answer.
A DIAGNOSIS on this computer (reads the Task 4 test recordings); nothing is fed into a drawing.      usage: hits.py mouse [lead=8] [sheet.png]"""
import sys
import numpy as np
from pathlib import Path
from PIL import Image
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
m = sys.argv[1]; LEAD = float(sys.argv[2]) if len(sys.argv) > 2 else 8.
d = data(m, 6, '_famb', 300, .5, None, 'oofu'); P, noise, H, Q = d['P'], d['noise'], d['H'], d['Q']
lin = np.load(f'/tmp/siclink262/up_bd/lin_{m}.npz'); cx = lambda t: (np.load(T / f'e_{m}_6_{t}.npz')['pred'].astype('f4') @ lin['lin'] + lin['off'])[2748:]
pools = [('practice', P, np.load(T / 'pool.npz')['images']), ('structure', cx('st'), np.load(T / 'poolst.npz')['images'][2748:]),
         ('rare', np.load(R / f'runs/exp262/cloud20/hvP_{m}_0.npy'), np.load(R / 'runs/exp262/cloud20/plango.npz')['images'])]
for t, f in (('rc1', f'poolrc_{m}.npz'), ('rc2', f'poolrc2_{m}.npz')):
    if (T / f).exists(): pools.append(('joined ' + t, cx(t), np.load(T / f)['images'][2748:]))
for n_, p_, i_ in pools: assert len(p_) == len(i_), (n_, len(p_), len(i_))
print(m, 'pools', [(n_, len(p_)) for n_, p_, _ in pools], flush=True)
L = np.linalg.cholesky(np.linalg.inv(H @ H.T + np.diag(noise**2 / 20)).astype('f8')).astype('f4'); ql = Q @ L
E, src, at = [], [], []
for k, (n_, p_, _) in enumerate(pools):
    W = p_.astype('f4') @ L; e = ql @ W.T - .5 * (W**2).sum(1); i = np.argsort(-e, 1)[:, :400]; E.append(np.take_along_axis(e, i, 1)); src.append(np.full(i.shape, k)); at.append(i)
E, src, at = (np.concatenate(x, 1) for x in (E, src, at)); o = np.argsort(-E, 1)[:, :400]; E, src, at = (np.take_along_axis(x, o, 1) for x in (E, src, at))
pic = lambda s, r: pools[src[s, r]][2][at[s, r]] >= 128
lead, truth = np.zeros(300), np.zeros((300, 64, 64), bool)
for s in range(300):
    t = pic(s, 0); truth[s] = t; a = t.sum(); far = None
    for r in range(1, 400):
        c = pic(s, r); x = (t & c).sum()
        if x / (a + c.sum() - x) < .5: far = r; break
    lead[s] = E[s, 0] - E[s, far] if far else 30.
keep = np.flatnonzero(lead >= LEAD); print(f'{m}: lead of the best candidate over the best clearly different picture: above 5: {int((lead > 5).sum())}, above 8: {int((lead > 8).sum())}, above 10: {int((lead > 10).sum())}, above 15: {int((lead > 15).sum())}')
print('   kept', len(keep), 'shapes; source of the answer:', {pools[k][0]: int((src[keep, 0] == k).sum()) for k in range(len(pools))}, '| ink of the answers %.3f' % truth[keep].mean())
np.savez(f'/tmp/siclink262/hits_{m}.npz', shape=keep, truth=truth[keep], lead=lead[keep], src=src[keep, 0], all_lead=lead)
if len(sys.argv) > 3:
    z = np.load(f'/tmp/siclink260/states_r7_{m}.npz') if Path(f'/tmp/siclink260/states_r7_{m}.npz').exists() else np.load(f'/tmp/siclink260/states_r6_{m}.npz')
    bel = lambda s: (lambda b: b / max(b.max(), 1e-6) * 255)((z['images'][z['idx'][s]] >= 128).mean(0)); o = keep[np.argsort(-lead[keep])]; n = len(o)
    S = np.zeros((2 * 66, n * 66), 'u1')
    for a, s in enumerate(o): S[1:65, a * 66 + 1:a * 66 + 65] = bel(s); S[67:131, a * 66 + 1:a * 66 + 65] = truth[s] * 255
    Image.fromarray(S).resize((n * 99, 2 * 99), Image.NEAREST).save(sys.argv[3])
