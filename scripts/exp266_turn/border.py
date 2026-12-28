"""EXP266, guess sixteen about the new Task 4 shapes: an ordinary simple character with STRAIGHT BORDER LINES added (line below, above, at a side, a box, corner and three-sided frames), since
'simple character over a full line' is the only sort that gave exact hits (structure.py, leads +27 +17 +16 +14 in mouse 1). The character is scaled into what the lines leave free, as in the hits.
X = the 600 characters with the fewest strokes of the hosts' table; 15 sets of sides; gap between character and line .11 or .20 of the square; lines as thick as the font's 一.
No recording is read.      usage: border.py [procs]     -> /tmp/siclink260/poolborder.npz (2,748 training pictures first; code = 100000 * sides + 10000 * gap number + number of the character)"""
import sys, time
import numpy as np
from pathlib import Path
from multiprocessing import get_context
from PIL import Image, ImageFont
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp262_new'))
from fonts import HOST, U
from structure import glyph, fit
E = 1500
SIDES = ['b', 't', 'l', 'r', 'tlbr', 'tl', 'tr', 'bl', 'br', 'tlr', 'lbr', 'tlb', 'trb', 'tb', 'lr']
GAPS = (.11, .20)


def make(job):
    si, cs = job; sides = SIDES[si]; fo = ImageFont.truetype(HOST, 1600); th = glyph(fo, '一').height; out, code = [], []
    for gi, g in enumerate(GAPS):
        m = th / E + g
        box = (m if 'l' in sides else .08 if not ('t' in sides or 'b' in sides) or True else 0, m if 't' in sides else 0, 1 - m if 'r' in sides else .92, 1 - m if 'b' in sides else 1)
        if sides in ('l', 'r', 'lr'): box = (box[0], .04, box[2], .96)
        for i, x in enumerate(cs):
            gx = glyph(fo, x)
            if gx is None: continue
            v = np.zeros((E, E), 'u1'); t, at = fit(gx, box, True); lay = Image.new('L', (E, E)); lay.paste(t, at); v = np.maximum(v, np.asarray(lay))
            if 'b' in sides: v[E - th:, :] = 255
            if 't' in sides: v[:th, :] = 255
            if 'l' in sides: v[:, :th] = 255
            if 'r' in sides: v[:, E - th:] = 255
            v = Image.fromarray(v); v = v.crop(v.getbbox()); q = Image.new('L', (2000, 2000)); q.paste(v, ((2000 - v.width) // 2, (2000 - v.height) // 2))
            out.append(np.asarray(q.resize((500, 500), Image.Resampling.LANCZOS).resize((64, 64), Image.Resampling.LANCZOS))); code.append(100000 * si + 10000 * gi + i)
    return np.stack(out), np.array(code)


if __name__ == '__main__':
    t0 = time.time(); cs = open(U + '.cache_tmp/bowen_calibrated/characters.txt', encoding='utf8').read().splitlines()[:600]
    with get_context('spawn').Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        r = pool.map(make, [(k, cs) for k in range(len(SIDES))], chunksize=1)
    X, code = np.concatenate([a for a, _ in r]), np.concatenate([b for _, b in r])
    tr = np.load('/tmp/siclink262/up_e/train2748.npz'); tr = tr[tr.files[0]]
    np.savez('/tmp/siclink260/poolborder.npz', images=np.concatenate([tr, X]), code=np.r_[np.full(len(tr), -1), code])
    b = X >= 128; print(f'{len(X)} pictures in {time.time() - t0:.0f} s | ink {b.mean():.3f}, height {b.any(2).sum(1).mean():.1f}, width {b.any(1).sum(1).mean():.1f} (training {(tr >= 128).mean():.3f}, {(tr >= 128).any(2).sum(1).mean():.1f}, {(tr >= 128).any(1).sum(1).mean():.1f})')
    from PIL import Image as I
    S = np.zeros((len(SIDES) * 66, 12 * 66), 'u1')
    for a in range(len(SIDES)):
        k = np.flatnonzero(code // 100000 == a)
        for j, t in enumerate(k[[19, 40, 70, 200, 400, 550, 600 + 19, 600 + 40, 600 + 70, 600 + 200, 600 + 400, 600 + 550]]): S[a * 66 + 1:a * 66 + 65, j * 66 + 1:j * 66 + 65] = X[t]
    I.fromarray(S).save(sys.argv[2] if len(sys.argv) > 2 else '/tmp/siclink262/border_examples.png')
