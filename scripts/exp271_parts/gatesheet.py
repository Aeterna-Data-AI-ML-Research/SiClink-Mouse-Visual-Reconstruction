"""EXP271: a sheet to look at the gated drawings. Per mouse: the shapes with the loudest gate (best pair picture minus best old candidate, plain fit), then a random draw of the other open ones.
Rows: the drawing in use, the new drawing u (taken where the gate is open), the best pair picture of font-cut halves.      usage: gatesheet.py mouse [n=30]"""
import sys
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw
R = Path(__file__).resolve().parents[2]
m = sys.argv[1]; n = int(dict(a.split('=') for a in sys.argv[2:]).get('n', 30))
old = np.load(R / f'runs/exp260_task4/final_{m}_{"t" if m == "mice1" else "s"}.npz')['images']; new = np.load(R / f'runs/exp260_task4/final_{m}_u.npz')['images']
p = np.load(f'/tmp/siclink262/pairstates_u_{m}.npz'); H = np.load('/tmp/siclink262/up_e/hv_0.npz')['images'][2748:2748 + 9511]
lead = p['lead']; order = np.argsort(-lead); loud = order[:min(n * 2 // 3, int((lead > 5).sum()))]
rest = np.setdiff1d(np.flatnonzero(lead > 0), loud); pick = np.r_[loud, np.random.default_rng(0).permutation(rest)[:n - len(loud)]]
S, pad = 96, 4; W = Image.new('L', (len(pick) * (S + pad) + pad, 3 * (S + pad) + 18), 40); d = ImageDraw.Draw(W)
for j, s in enumerate(pick):
    for r, x in enumerate((old[s], new[s], np.maximum(H[p['top_a'][s]], H[p['top_b'][s]]))):
        W.paste(Image.fromarray(x).resize((S, S), Image.Resampling.NEAREST), (pad + j * (S + pad), pad + r * (S + pad)))
    d.text((pad + j * (S + pad), 3 * (S + pad) + 4), f'{s} {lead[s]:+.0f}', fill=255)
out = Path('/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad/e271') / f'gated_{m}.png'; W.save(out); print(out, len(pick), 'shapes;', len(loud), 'with a lead above 5 nats first')
