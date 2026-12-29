"""EXP271: candidate pictures for FRAME-type shapes (a frame radical such as 广 厂 尸 门 囗 勹 匚 辶 with an inside part), which two straight-cut halves cannot build.
Every font character whose structure in the public CJKVI table starts with an enclosing layout is split WITHOUT hand work: the characters of one family (same layout, same frame) are laid over each other
(shifts up to 3 px); what at least 80% of them share is the frame. Each character is then split by WHOLE STROKES (connected pieces): a piece that lies mostly on the frame belongs to the frame, the rest
is the inside; a character whose inside is fused to the frame is not used as a donor. A candidate = the frame of one family + the inside of a character of ANOTHER family (one donor per inside
part, the same layout preferred), moved up to 8 px to where that frame keeps its insides and off the frame's strokes. Same family would only give back real characters.
Public font pictures and the public structure table only; no recording is read.
usage: frames.py out_name [minfam=6] [sheet.png]   -> /tmp/siclink260/<out_name>.npz (images: 2,748 training pictures first, as every pool; fr: frame family, ins: donor character, per picture)"""
import sys
import time
import numpy as np
from PIL import Image
from scipy import ndimage
t0 = time.time(); name = sys.argv[1]; kw = dict(a.split('=') for a in sys.argv[2:] if '=' in a); MINFAM = int(kw.get('minfam', 6)); sheet = [a for a in sys.argv[2:] if a.endswith('.png')]
z = np.load('/tmp/siclink260/pool.npz'); base = z['images'][z['kind'] <= 1]; code = np.load('/tmp/siclink262/base_codes.npz')['code']; N = 2748
ids = {}
for line in open('/tmp/siclink262/dl_ids/ids.txt', encoding='utf-8'):
    if line.startswith('U+'):
        f = line.rstrip('\n').split('\t'); alt = f[2:]
        g = [a for a in alt if '[' in a and 'G' in a.split('[')[1]] or alt       # the mainland form where the table gives several
        ids[int(f[0][2:], 16)] = g[0].split('[')[0]
ENC, IDC = '⿸⿹⿺⿴⿵⿶⿷', '⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻'
fam = {}
for i, c in enumerate(code):
    s = ids.get(int(c), '')
    if len(s) >= 3 and s[0] in ENC and s[1] not in IDC: fam.setdefault(s[:2], []).append(i)
fam = {k: np.array(v) for k, v in fam.items() if len(v) >= MINFAM}
print(f'{len(fam)} frame families with {MINFAM} or more characters, {sum(map(len, fam.values()))} characters', flush=True)


def shift(x, dy, dx):
    """x [..., 64, 64] moved by (dy, dx), empty where nothing comes from"""
    o = np.zeros_like(x); ys, yd = (slice(0, 64 - dy), slice(dy, 64)) if dy >= 0 else (slice(-dy, 64), slice(0, 64 + dy)); xs, xd = (slice(0, 64 - dx), slice(dx, 64)) if dx >= 0 else (slice(-dx, 64), slice(0, 64 + dx))
    o[..., yd, xd] = x[..., ys, xs]; return o


def dil(m, r=1):
    o = m.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1): o |= shift(m, dy, dx)
    return o


SH, EIGHT = [(dy, dx) for dy in range(-3, 4) for dx in range(-3, 4)], np.ones((3, 3), int)
F = {}
for k, ix in fam.items():
    g = base[ix]; b = g >= 128; mv = np.zeros((len(ix), 2), int)
    for it in range(3):                                                 # lay the family over each other; only what most of them share pulls
        al = np.stack([shift(b[i], *mv[i]) for i in range(len(ix))]); t = al.mean(0); t = np.where(t >= .7, t, 0).astype('f4')
        sc = np.stack([(shift(b, dy, dx) * t).sum((1, 2)) for dy, dx in SH]); mv = np.array(SH)[sc.argmax(0)]
    al = np.stack([shift(b[i], *mv[i]) for i in range(len(ix))]); M = al.mean(0) >= .8
    if M.sum() < 25: continue
    D = dil(M, 1); fr, ins, leak = np.zeros_like(al), np.zeros_like(al), np.zeros(len(ix), int)
    for i in range(len(ix)):                                            # whole strokes: on the frame, or inside
        lab, n = ndimage.label(al[i], structure=EIGHT)
        for c in range(1, n + 1):
            p = lab == c; on = (p & D).sum()
            if on >= .5 * p.sum(): fr[i] |= p; leak[i] += p.sum() - on
            else: ins[i] |= p
    ok = np.flatnonzero((leak <= 10) & (ins.sum((1, 2)) >= 30) & ((fr & M).sum((1, 2)) >= .8 * M.sum()))      # the frame must have come off whole: a character whose inside is fused to it is no donor
    if len(ok) < 3: continue
    med = ok[int(np.argmin((fr[ok] ^ M).sum((1, 2))))]                   # the member whose frame is most typical gives the frame's pixels
    ys = np.array([np.flatnonzero(ins[i].any(1))[[0, -1]] for i in ok]); xs = np.array([np.flatnonzero(ins[i].any(0))[[0, -1]] for i in ok])
    soft = lambda m, i: np.where(dil(m, 1), shift(g[i], *mv[i]), 0).astype('u1') * (~dil(al[i] & ~m, 1) | m)      # the grey edge of a part's own strokes, not of its neighbours
    F[k] = dict(ix=ix, M=fr[med], frame=soft(fr[med], med), ok=ok, cy=np.median(ys.mean(1)), cx=np.median(xs.mean(1)), ins=np.stack([soft(ins[i], i) for i in ok]), icy=ys.mean(1), icx=xs.mean(1),
                what=[ids[int(code[ix[i]])][2:] for i in ok], n=len(ix))
keys = sorted(F); print(f'{len(F)} families kept, {sum(len(v["ok"]) for v in F.values())} characters with a clean inside | {time.time() - t0:.0f}s', flush=True)
I = np.concatenate([F[k]['ins'] for k in keys]); B = I >= 128; nb = B.sum((1, 2)); own = np.concatenate([np.full(len(F[k]['ok']), q) for q, k in enumerate(keys)])
icy, icx = np.concatenate([F[k]['icy'] for k in keys]), np.concatenate([F[k]['icx'] for k in keys]); what = sum((F[k]['what'] for k in keys), []); donor = np.concatenate([code[F[k]['ix'][F[k]['ok']]] for k in keys])
lay = np.array([keys[q][0] for q in own]); parts = sorted(set(what)); wi = np.array([parts.index(w) for w in what])
MV = [(dy, dx) for dy in range(-8, 9) for dx in range(-8, 9)]
pics, pf, pi = [], [], []
for q, k in enumerate(keys):
    f = F[k]; D1, D2 = dil(f['M'], 1), dil(f['M'], 2); best = np.full(len(I), 1e9); pick = np.zeros((len(I), 2), int); has = set(f['what'])
    for dy, dx in MV:                                                   # where this frame keeps its insides, and off its strokes
        s = shift(B, dy, dx); cost = 10. * (s & D2).sum((1, 2)) + 10. * (nb - s.sum((1, 2))) + (icy + dy - f['cy'])**2 + (icx + dx - f['cx'])**2
        u = cost < best; best[u] = cost[u]; pick[u] = (dy, dx)
    best = best + 50. * (lay != k[0]) + 1e9 * (own == q)
    for w in range(len(parts)):
        if parts[w] in has: continue                                    # this frame with this inside is a real character of the font
        c = np.flatnonzero(wi == w); j = c[int(np.argmin(best[c]))]
        if best[j] >= 1e8: continue
        s = shift(I[j], *pick[j]); sb = s >= 128
        if (sb & D1).sum() > 3 or sb.sum() < nb[j]: continue
        x = np.maximum(f['frame'], s); yy, xx = np.flatnonzero((x >= 128).any(1)), np.flatnonzero((x >= 128).any(0))
        if yy[-1] - yy[0] >= 48 or xx[-1] - xx[0] >= 48: continue
        pics.append(shift(x, int(round(31.5 - (yy[0] + yy[-1]) / 2)), int(round(31.5 - (xx[0] + xx[-1]) / 2)))); pf.append(q); pi.append(int(donor[j]))      # centred, as all pictures of the hosts
    print(f'   {k} ({f["n"]} characters): {sum(1 for a in pf if a == q)} candidates | {time.time() - t0:.0f}s', flush=True)
pics = np.stack(pics); pf, pi = np.array(pf), np.array(pi)
_, first = np.unique(pics.reshape(len(pics), -1) >= 128, axis=0, return_index=True); first = np.sort(first); pics, pf, pi = pics[first], pf[first], pi[first]
np.savez(f'/tmp/siclink260/{name}.npz', images=np.concatenate([base[:N], pics]), code=np.arange(N + len(pics)), fr=pf, ins=pi, fams=np.array(keys))
print(f'{name}: {len(pics)} pictures from {len(keys)} frames and {len(parts)} inside parts; ink {np.mean(pics >= 128):.3f}; per layout ' + ', '.join(f'{e} {int(sum(keys[a][0] == e for a in pf))}' for e in ENC))
if sheet:
    rng = np.random.default_rng(0); top = sorted(F, key=lambda k: -F[k]['n'])[:24]
    S = np.full((5 * 66, 24 * 66), 60, 'u1')
    for a, k in enumerate(top):
        S[1:65, a * 66 + 1:a * 66 + 65] = F[k]['frame']
        mine = np.flatnonzero(pf == keys.index(k))
        for r, j in enumerate(rng.choice(mine, min(4, len(mine)), replace=False) if len(mine) else []): S[(r + 1) * 66 + 1:(r + 1) * 66 + 65, a * 66 + 1:a * 66 + 65] = pics[j]
    Image.fromarray(S).save(sheet[0]); print('families on the sheet:', ' '.join(f'{k}({F[k]["n"]})' for k in top))
