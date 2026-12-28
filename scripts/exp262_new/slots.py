"""EXP262: every single part in every place (slot) on its own, so that the response to a pair can be put together as part A + part B - black picture (checked on real pairs) and ALL pairs can be scored at once (slotdiag.py). No recording is read.
Layouts beside (lr) and above (tb): part A from the outer edge to e, part B from e' to the other edge; frames: the frame alone, and the inner part in five boxes. Drawings: skel (one stroke width), font (hosts' font squeezed), bold.
Parts: the radicals up to 6 strokes and the table's characters up to 5 strokes. usage: slots.py dump.txt [procs]   -> /tmp/siclink260/poolsl.npz: images, meta (drawing, layout, side, edge, part); the last 3000 pictures are random pairs for the check"""
import sys, time
import numpy as np
from multiprocessing import get_context
from PIL import Image, ImageFont
import gwiki, programs2 as p2
from programs2 import HOST, BOLD, U, IN, KX
EA, EB = [.26, .31, .36, .41, .46, .51, .56], [.34, .39, .44, .49, .54, .59, .64]       # end of part A, start of part B
FR = ['囗', '门', '冂', '厂', '广', '尸', '勹', '匚', '凵', '辶', '疒', '几', '戶', '弓']; IB = dict(IN, **{'凵': (.2, 0, .8, .8), '辶': (.36, 0, 1, .78), '疒': (.38, .36, 1, 1), '几': (.28, .2, .7, .8), '戶': (.28, .42, 1, 1), '弓': (.45, 0, 1, 1)})
DR = ['skel', 'font', 'bold']; E = 1420


def canvas(z):
    q = Image.new('L', (2000, 2000)); o = (2000 - E) // 2; q.paste(Image.fromarray(z), (o, o)); return np.asarray(q.resize((500, 500), Image.Resampling.LANCZOS).resize((64, 64), Image.Resampling.LANCZOS))


def raw(draw, ch, bx, sk, fonts, n=None):
    """E x E picture without cutting out the ink"""
    if draw == 'skel':
        s = []
        for c, b in zip(ch, bx):
            q = np.concatenate([x[3] for x in sk[c]]); lo, hi = q.min(0).astype(float), q.max(0).astype(float); B0, B1 = np.array(b[:2]) * 187 + 6.5, np.array(b[2:]) * 187 + 6.5; f = (B1 - B0) / np.maximum(hi - lo, 1)
            thin = np.maximum(hi - lo, 1) < 25; f = np.where(thin, f[::-1].clip(0, 1), f); off = np.where(thin, (B0 + B1) / 2 - (lo + hi) / 2 * f, B0 - lo * f); s += [(t, h, e, x * f + off) for t, h, e, x in sk[c]]
        w = 13.2; im = Image.new('L', (800, 800)); d = p2.ImageDraw.Draw(im)
        for t, h, e, x in s: d.line([tuple(y) for y in gwiki.path(t, h, e, x.astype(float), w) * 4], fill=255, width=int(round(w * 4)), joint='curve')
        return np.asarray(im.resize((E, E), Image.Resampling.LANCZOS))
    z = np.zeros((E, E), 'u1')
    for c, b in zip(ch, bx):
        t = p2.glyph(fonts[draw], c); w, h = max(8, round((b[2] - b[0]) * E)), max(8, round((b[3] - b[1]) * E)); f = min(w / t.width, h / t.height)
        w2, h2 = (max(8, round(t.width * f)), max(8, round(t.height * f))) if max(t.width / t.height, t.height / t.width) > 2.5 else (w, h)
        x0, y0 = round(b[0] * E) + (w - w2) // 2, round(b[1] * E) + (h - h2) // 2; q = np.asarray(t.resize((w2, h2), Image.Resampling.LANCZOS)); z[y0:y0 + h2, x0:x0 + w2] = np.maximum(z[y0:y0 + h2, x0:x0 + w2], q[:E - y0, :E - x0])
    return z


def box(l, side, e): return ((0, 0, e, 1) if side == 0 else (e, 0, 1, 1)) if l == 0 else ((0, 0, 1, e) if side == 0 else (0, e, 1, 1))


def work(a):
    jobs, sk = a; fonts = {'font': ImageFont.truetype(HOST, 1600), 'bold': ImageFont.truetype(BOLD, 1600)}
    return np.stack([canvas(raw(DR[d], ch, bx, sk, fonts)) for d, ch, bx in jobs])


if __name__ == '__main__':
    t0 = time.time(); cs = open(U + '.cache_tmp/bowen_calibrated/characters.txt', encoding='utf8').read().splitlines(); G = gwiki.load(sys.argv[1]); gwiki.G.update(G)
    parts = list(dict.fromkeys(list(''.join(KX[k] for k in range(1, 7))) + cs[:220])); sk = p2.skeletons(G, parts + FR); parts = [c for c in parts if c in sk]; print(len(parts), 'parts', flush=True)
    J, M = [], []
    for d in range(3):
        for l in range(2):
            for s in range(2):
                for ei, e in enumerate((EA, EB)[s]):
                    if d == 2 and ei % 2: continue
                    for p, c in enumerate(parts): J.append((d, [c], [box(l, s, e)])); M.append((d, l, s, ei, p))
        for f, c in enumerate(FR):
            J.append((d, [c], [(0, 0, 1, 1)])); M.append((d, 2, 0, f, -1))
            if d < 2:
                for p, x in enumerate(parts): J.append((d, [x], [IB[c]])); M.append((d, 2, 1, f, p))
    J.append((0, [], [])) if False else None
    r = np.random.default_rng(3); nC = 3000
    for _ in range(nC):
        d, l = int(r.integers(2)), int(r.integers(3)); a, b = int(r.integers(len(parts))), int(r.integers(len(parts)))
        if l < 2: i, j = int(r.integers(7)), int(r.integers(7)); j = max(j, i); J.append((d, [parts[a], parts[b]], [box(l, 0, EA[i]), box(l, 1, EB[j])])); M.append((d, l, i * 10 + j, a, b))
        else: f = int(r.integers(len(FR))); J.append((d, [FR[f], parts[b]], [(0, 0, 1, 1), IB[FR[f]]])); M.append((d, 2, f, -1, b))
    print(len(J), 'pictures to draw', flush=True)
    with get_context('spawn').Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as pool: X = np.concatenate(pool.map(work, [(J[i:i + 150], sk) for i in range(0, len(J), 150)], chunksize=1))
    tr = np.load('/tmp/siclink262/up_e/train2748.npz'); tr = tr[tr.files[0]]
    np.savez('/tmp/siclink260/poolsl.npz', images=np.concatenate([tr, np.zeros((1, 64, 64), 'u1'), X]), meta=np.array(M), parts=np.array(parts), frames=np.array(FR), nC=nC); print(f'{len(X)} pictures | {time.time() - t0:.0f}s')
