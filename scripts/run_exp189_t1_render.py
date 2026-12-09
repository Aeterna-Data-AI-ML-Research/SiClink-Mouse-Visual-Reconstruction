"""EXP189: Task-1 render fidelity audit + deterministic render-variant sweep.

T1 output = font render of the decoded character code. Shipped renderer
(siclink/exp99_t1_cal/audit.hi_res, the exp79 "2,000-pixel canvas" release):
Noto Sans SC Regular at 1600 px, glyph ink bbox centred on a 2000x2000 canvas,
LANCZOS to 64x64, threshold >=128.

All 2748 training glyphs have a recovered unicode code (runs/exp56_render_transfer/
mapping.npz, min similarity 0.965). For each glyph we score the exact PNG-parity OCF
(siclink.metrics.eval_ocf_uint8: pred/255, GT >=128) of render variants vs the
bank image. No neural data, no labels beyond the image itself: font-only.

Variants (one factor at a time around the shipped config):
  thr{96,112,144,160}         binarization threshold after downsampling
  flt{BOX,BICUBIC,HAMMING}    downsample filter
  dil{1,2,3} / ero{1,2,3}     hi-res grey dilation / erosion (Max/MinFilter radius r)
  sc{.97,.98,.99,1.01,1.02,1.03}  glyph scale before pasting
  com                         ink centre of mass (not bbox centre) at canvas centre
  dx+/dx-/dy+/dy-             +-0.5 output px shift (+-16 hi-res px)
Selection: best single variant on a random half (seed 189) of the 2748 glyphs,
then a "combo" of every factor level that beat base on that half; both reported
on the other half with a paired bootstrap. Per-glyph oracle = max over variants.

Usage: python -m scripts.run_exp189_t1_render [--workers 4]
Output: runs/exp189_t1_render/ (REPORT.json, scores.npz, figs/*.png)
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import get_context

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths

OUT = __import__('pathlib').Path(__file__).resolve().parents[1] / 'runs' / 'exp189_t1_render'
MAP = OUT.parent / 'exp56_render_transfer' / 'mapping.npz'
CANVAS, SHIFT = 2000, 16

BASE = dict(thr=128, flt='LANCZOS', morph=0, scale=1.0, center='bbox', dx=0, dy=0)
VARIANTS = {'base': {}}
VARIANTS |= {f'thr{t}': dict(thr=t) for t in (96, 112, 144, 160)}
VARIANTS |= {f'flt{m}': dict(flt=m) for m in ('BOX', 'BICUBIC', 'HAMMING')}
VARIANTS |= {f'dil{r}': dict(morph=r) for r in (1, 2, 3)}
VARIANTS |= {f'ero{r}': dict(morph=-r) for r in (1, 2, 3)}
VARIANTS |= {f'sc{s:g}': dict(scale=s) for s in (.97, .98, .99, 1.01, 1.02, 1.03)}
VARIANTS |= {'com': dict(center='com'), 'dx+': dict(dx=SHIFT), 'dx-': dict(dx=-SHIFT),
             'dy+': dict(dy=SHIFT), 'dy-': dict(dy=-SHIFT)}
FACTOR = {'thr': 'thr', 'flt': 'flt', 'dil': 'morph', 'ero': 'morph', 'sc': 'scale',
          'com': 'center', 'dx': 'dx', 'dy': 'dy'}

_font = None


def font():
    global _font
    if _font is None:
        from siclink.exp99_t1_cal.audit import font as f
        _font = f()
    return _font


def glyph(code):
    ft, ch = font(), chr(int(code))
    x, y, x2, y2 = ft.getbbox(ch)
    im = Image.new('L', (max(1, x2 - x), max(1, y2 - y)))
    ImageDraw.Draw(im).text((-x, -y), ch, fill=255, font=ft)
    return im.crop(im.getbbox())


def render_one(im, cfg):
    c = BASE | cfg
    if c['scale'] != 1.0:
        im = im.resize((max(1, round(im.width * c['scale'])), max(1, round(im.height * c['scale']))),
                       Image.Resampling.LANCZOS)
    if c['morph']:
        r = abs(c['morph'])
        im2 = Image.new('L', (im.width + 2 * r, im.height + 2 * r))
        im2.paste(im, (r, r))
        im = im2.filter((ImageFilter.MaxFilter if c['morph'] > 0 else ImageFilter.MinFilter)(2 * r + 1))
    if c['center'] == 'com':
        a = np.asarray(im, dtype=np.float64)
        ys, xs = np.indices(a.shape)
        cy, cx = (a * ys).sum() / a.sum(), (a * xs).sum() / a.sum()
        px, py = round(CANVAS / 2 - cx), round(CANVAS / 2 - cy)
    else:
        px, py = (CANVAS - im.width) // 2, (CANVAS - im.height) // 2   # bbox centre (pad keeps it)
    pad = Image.new('L', (CANVAS, CANVAS))
    pad.paste(im, (px + c['dx'], py + c['dy']))
    g = np.asarray(pad.resize((64, 64), Image.Resampling[c['flt']]))
    return ((g >= c['thr']) * 255).astype(np.uint8)


def render_variants(args):
    code, cfgs = args
    im = glyph(code)
    return [render_one(im, cfg) for cfg in cfgs]


def _score(args):
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    from siclink.metrics import eval_ocf_uint8
    pred, gt = args
    return eval_ocf_uint8(pred, gt)


def score_pairs(pool, pred, gt):
    if not len(pred):
        return np.zeros(0, np.float32)
    ch = [(pred[i:i + 32], gt[i:i + 32]) for i in range(0, len(pred), 32)]
    return np.concatenate(pool.map(_score, ch)).astype(np.float32)


def score_all(pool, codes, bank, cfgs, names, base_imgs=None, base_scores=None):
    """Return images (V,N,64,64) and scores (V,N). Exact-bank match -> 100; base-equal reuses base."""
    imgs = np.stack(pool.map(render_variants, [(c, cfgs) for c in codes], chunksize=16), 1)
    scores = np.full(imgs.shape[:2], np.nan, np.float32)
    exact = (imgs == bank[None]).all((2, 3))
    scores[exact] = 100.0
    if base_imgs is not None:
        same = (imgs == base_imgs[None]).all((2, 3)) & ~exact
        scores[same] = np.broadcast_to(base_scores[None], scores.shape)[same]
    todo = np.argwhere(np.isnan(scores))
    t0 = time.time()
    s = score_pairs(pool, imgs[todo[:, 0], todo[:, 1]], bank[todo[:, 1]])
    scores[todo[:, 0], todo[:, 1]] = s
    print(f'  scored {len(todo)} new pairs in {time.time() - t0:.0f}s ({names[:3]}...)', flush=True)
    return imgs, scores


def boot(a, b, seed):
    return dict(delta=float(a.mean() - b.mean()), **paired_sample_bootstrap_z(a, b, seed=seed))


def figures(out, bank, base_img, base, ink, codes):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figs = out / 'figs'
    figs.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(base, bins=np.arange(70, 100.5, 1), color='#4a6fa5')
    ax.axvline(base.mean(), color='k', ls='--', lw=1, label=f'mean {base.mean():.2f}')
    ax.set(xlabel='OCF of shipped render vs bank image (correct ID)', ylabel='glyphs',
           title=f'T1 render fidelity, n={len(base)} (exact matches: {(base == 100).sum()})')
    ax.legend()
    fig.tight_layout()
    fig.savefig(figs / 'hist_render_vs_bank.png', dpi=150)
    plt.close(fig)
    worst = np.argsort(base)[:24]
    fig, axes = plt.subplots(6, 12, figsize=(14, 7.6))
    for k, i in enumerate(worst):
        r, c = divmod(k, 4)
        b, p = bank[i] > 0, base_img[i] > 0
        xor = np.zeros((64, 64, 3))
        xor[b & p] = 1
        xor[b & ~p] = (1, .2, .2)       # bank ink we miss: red
        xor[~b & p] = (.2, .6, 1)       # our extra ink: blue
        for j, (im, t) in enumerate([(b, f'bank U+{int(codes[i]):04X}'), (p, f'ours {base[i]:.1f}'),
                                     (xor, 'red miss / blue extra')]):
            ax = axes[r, c * 3 + j]
            ax.imshow(im, cmap='gray' if im.ndim == 2 else None, interpolation='nearest')
            ax.set_title(t, fontsize=6)
            ax.axis('off')
    fig.suptitle('24 worst-rendered glyphs (shipped T1 renderer vs bank)')
    fig.tight_layout()
    fig.savefig(figs / 'worst24_grid.png', dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(ink, base, s=4, alpha=.4)
    ax.set(xlabel='ink fraction of bank glyph', ylabel='render OCF vs bank',
           title=f'Render OCF vs ink (r={np.corrcoef(ink, base)[0, 1]:.2f})')
    fig.tight_layout()
    fig.savefig(figs / 'ocf_vs_ink.png', dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--limit', type=int, default=0, help='smoke: first N glyphs only')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    img = np.load(load_paths().official / 'train/pictures.npz')['images']
    codes = np.load(MAP)['code']
    assert len(codes) == len(img) == 2748
    bank = ((img >= 128) * 255).astype(np.uint8)
    n = args.limit or len(codes)
    codes, bank = codes[:n], bank[:n]
    names = list(VARIANTS)
    with get_context('spawn').Pool(args.workers) as pool:
        base_img = np.stack(pool.map(render_variants, [(c, [{}]) for c in codes], chunksize=16))[:, 0]
        from siclink.exp99_t1_cal.audit import hi_res
        chk = np.random.default_rng(0).choice(n, size=min(64, n), replace=False)
        np.testing.assert_array_equal(base_img[chk], hi_res(codes[chk]))   # base == shipped renderer
        base = np.where((base_img == bank).all((1, 2)), 100.0,
                        score_pairs(pool, base_img, bank)).astype(np.float32)
        print(f'base mean {base.mean():.3f} exact {(base == 100).sum()} ({time.time() - t0:.0f}s)', flush=True)
        imgs, scores = score_all(pool, codes, bank, [VARIANTS[k] for k in names], names, base_img, base)
        np.testing.assert_allclose(scores[0], base)
        rng = np.random.default_rng(189)
        perm = rng.permutation(n)
        A, B = np.sort(perm[:n // 2]), np.sort(perm[n // 2:])
        gainA = {k: float(scores[i, A].mean() - base[A].mean()) for i, k in enumerate(names)}
        best = max(gainA, key=gainA.get)
        # combo: best level per factor among those beating base on half A
        per_factor = {}
        for k, g in gainA.items():
            if k == 'base' or g <= 0:
                continue
            fac = FACTOR[next(p for p in FACTOR if k.startswith(p))]
            if g > per_factor.get(fac, ('', -1))[1]:
                per_factor[fac] = (k, g)
        combo_cfg = {}
        for k, _ in per_factor.values():
            combo_cfg |= VARIANTS[k]
        _, combo = score_all(pool, codes, bank, [combo_cfg], ['combo'], base_img, base)
        combo = combo[0]
    oracle = scores.max(0)
    sets = {}
    try:
        from scripts.exp56_render_transfer import sources
        g4, g5 = sources(img)
        sets = {'cv_f4': g4[g4 < n], 'cv_f5': g5[g5 < n]}
    except Exception as e:     # noqa: BLE001
        print('fold-4/5 sets unavailable:', e)
    pct = lambda x: {p: float(np.percentile(x, p)) for p in (1, 5, 10, 25, 50, 75, 90)}
    best_i = names.index(best)
    rep = dict(
        n=n, base=dict(mean=float(base.mean()), median=float(np.median(base)), pct=pct(base),
                       exact=int((base == 100).sum()),
                       wrong_pixels=int((base_img != bank).sum()),
                       **{k: float(base[v].mean()) for k, v in sets.items()}),
        halfA_gain=gainA, selected_single=best, combo_cfg=combo_cfg, combo_from=per_factor,
        halfB_single=boot(scores[best_i, B], base[B], 189),
        halfB_combo=boot(combo[B], base[B], 190),
        oracle=dict(mean=float(oracle.mean()), gain=float(oracle.mean() - base.mean()),
                    best_variant_counts={k: int(((scores[i] == oracle) & (scores[i] > base)).sum())
                                         for i, k in enumerate(names)}),
        sets={k: dict(base=float(base[v].mean()), single=float(scores[best_i, v].mean()),
                      combo=float(combo[v].mean()), oracle=float(oracle[v].mean())) for k, v in sets.items()},
        wall_min=round((time.time() - t0) / 60, 1))
    rep['gate_+0.3'] = bool(max(rep['halfB_single']['delta'], rep['halfB_combo']['delta']) >= 0.3)
    np.savez_compressed(OUT / 'scores.npz', names=np.array(names), scores=scores, base=base,
                        combo=combo, codes=codes, A=A, B=B)
    (OUT / 'REPORT.json').write_text(json.dumps(rep, indent=2))
    figures(OUT, bank, base_img, base, (bank > 0).mean((1, 2)), codes)
    print(json.dumps({k: rep[k] for k in ('base', 'selected_single', 'halfB_single', 'combo_cfg',
                                          'halfB_combo', 'oracle', 'sets', 'gate_+0.3', 'wall_min')},
                     indent=1), flush=True)


if __name__ == '__main__':
    main()
