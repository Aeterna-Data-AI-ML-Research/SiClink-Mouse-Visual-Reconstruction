"""EXP266: for every new shape, the best RARE Unicode character (72,574 of extensions B to J drawn by Plangothic, predictions of the rented run cloud20) against the best picture of the practice and structure sets:
lead, and a sheet of the shapes where the rare character leads most (believed picture / best rare character / best other). Printed too: the code points of the best rare characters (are they neighbours in the
standard, which is ordered by radical?).      A DIAGNOSIS on this computer.      usage: rarehit.py mouse out.png [n=16]"""
import sys
import numpy as np
from pathlib import Path
from PIL import Image
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
m, out = sys.argv[1], sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 16
d = data(m, 6, '_famb', 300, .5, None, 'oofu'); P, noise, H, Q = d['P'], d['noise'], d['H'], d['Q']
lin = np.load(f'/tmp/siclink262/up_e/lin_{m}.npz'); CS = (np.load(T / f'e_{m}_6_st.npz')['pred'].astype('f4') @ lin['lin'] + lin['off'])[2748:]
CR = np.load(R / f'runs/exp262/cloud20/hvP_{m}_0.npy'); zr = np.load(R / 'runs/exp262/cloud20/plango.npz'); print(m, 'rare predictions', CR.shape, '| files of the picture set:', zr.files, {k: zr[k].shape for k in zr.files})
IR, code = zr['images'], zr['code']; IP = np.concatenate([np.load(T / 'pool.npz')['images'], np.load(T / 'poolst.npz')['images'][2748:]]); PO = np.concatenate([P, CS])
L = np.linalg.cholesky(np.linalg.inv(H @ H.T + np.diag(noise**2 / 20)).astype('f8')).astype('f4'); ql = Q @ L
def ev(C):
    W = C @ L; return ql @ W.T - .5 * (W**2).sum(1)
eo, er = ev(PO), ev(CR); lead = er.max(1) - eo.max(1); j = er.argmax(1); o = np.argsort(-lead)[:n]
print(f'   lead of the best rare character over the best other picture: mean {lead.mean():+.1f}, shapes > 0: {int((lead > 0).sum())}, > 5: {int((lead > 5).sum())}, > 10: {int((lead > 10).sum())}, > 20: {int((lead > 20).sum())}')
blk = lambda c: 'A' if c < 0x4E00 else 'URO' if c < 0xA000 else 'B' if c < 0x2A700 else 'C' if c < 0x2B740 else 'D' if c < 0x2B820 else 'E' if c < 0x2CEB0 else 'F' if c < 0x2EBF0 else 'I' if c < 0x2F800 else 'G' if c < 0x31350 else 'H' if c < 0x323B0 else 'J'
bb = [blk(int(c)) for c in code[j]]; print('   block of the best rare character, all shapes:', {k: bb.count(k) for k in sorted(set(bb))}, '| share of the set by block:', {k: round(float(np.mean([blk(int(c)) == k for c in code[::7]])), 3) for k in sorted(set(bb))})
win = lead > 0; bw = [blk(int(c)) for c in code[j[win]]]; print('   the same for shapes where the rare character leads:', {k: bw.count(k) for k in sorted(set(bw))})
print('   top:', ' | '.join(f'{s}: {lead[s]:+.0f} U+{int(code[j[s]]):X} {chr(int(code[j[s]]))}' for s in o))
cw = np.sort(code[j[win]].astype(int)); print('   code points of the leading rare characters, sorted:', ' '.join(f'{c:X}' for c in cw[:120]))
# top 5 rare candidates per shape: do they agree on a neighbourhood of code points?
t5 = np.argsort(-er, 1)[:, :5]; c5 = code[t5].astype(int); spread = np.median(np.abs(c5 - c5[:, :1]), 1); print(f'   median distance in code points between the best rare character and its four runners-up: 10/50/90% of shapes {np.quantile(spread, [.1, .5, .9])} (random pairs of the set: {np.median(np.abs(np.diff(np.random.default_rng(0).permutation(code.astype(int))))):.0f})')
z = np.load(f'/tmp/siclink260/states_r4_{m}.npz'); bel = lambda s: (lambda b: b / max(b.max(), 1e-6) * 255)((z['images'][z['idx'][s]] >= 128).mean(0))
S = np.zeros((3 * 66, n * 66), 'u1')
for a, s in enumerate(o):
    for r, pic in enumerate((bel(s), IR[j[s]], IP[eo[s].argmax()])): S[r * 66 + 1:r * 66 + 65, a * 66 + 1:a * 66 + 65] = pic
Image.fromarray(S).resize((n * 132, 3 * 132), Image.NEAREST).save(out); np.savez(f'/tmp/siclink262/rarelead_{m}.npz', lead=lead, code=code[j])
