"""FAB-03 step 2.1. Permissive out-of-table candidate pool for the 40 unidentified Task 1 glyphs.

Sources: Unicode Unihan `kTotalStrokes` (Unicode-3.0 licence), the MIT Level-1 table and Source
Han Sans SC renders (OFL). No IDS database is read: the two-component structure is found by
matching the rescaled left/right or top/bottom halves of every rendered candidate against
whole renders of the 300 identified unseen glyphs.

    python -B -m fab.fab03_pool
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

import fab.cleanroom  # noqa: F401
from fab import fab03_render as R

OUT = Path("runs/fab03_t1_cleanroom")
UNIHAN = Path(".cache_tmp/Unihan-17.0.0.zip")
MAX_STROKES, M_POOL, SIDE = 13, 1500, 24
CUTS = np.arange(0.30, 0.71, 0.05)


def strokes():
    """Smallest `kTotalStrokes` value of every code point (the field may list zh-Hans and zh-Hant)."""
    out = {}
    with zipfile.ZipFile(UNIHAN) as z:
        for line in z.read("Unihan_IRGSources.txt").decode().splitlines():
            if "\tkTotalStrokes\t" in line:
                code, _, value = line.split("\t")
                out[int(code[2:], 16)] = min(int(v) for v in value.split())
    assert len(out) > 90_000
    return out


def in_font():
    from fontTools.ttLib import TTFont
    return set(TTFont(str(R.FONT), lazy=True).getBestCmap())


def universe():
    """URO code points with at most 13 strokes that the font draws and the Level-1 table lacks."""
    table, count, cmap = set(R.table()), strokes(), in_font()
    assert len(table) == 3500
    chars = [chr(c) for c in range(0x4E00, 0xA000) if c in cmap and count.get(c, 99) <= MAX_STROKES and chr(c) not in table]
    assert not table & set(chars)
    return chars, count


def _unit(tile):
    box = Image.fromarray(tile).getbbox()
    if box is None:
        return np.zeros(SIDE * SIDE, np.float32)
    v = np.asarray(Image.fromarray(tile).crop(box).resize((SIDE, SIDE), Image.Resampling.BILINEAR), np.float32).ravel()
    v -= v.mean()
    return v / max(float(np.linalg.norm(v)), 1e-6)


def halves(gray):
    """(2 layouts, cuts, 2 parts, SIDE*SIDE) unit vectors of the rescaled halves of one glyph."""
    x0, y0, x1, y1 = Image.fromarray(gray).getbbox()
    out = np.empty((2, len(CUTS), 2, SIDE * SIDE), np.float32)
    for k, f in enumerate(CUTS):
        cx, cy = x0 + int(round(f * (x1 - x0))), y0 + int(round(f * (y1 - y0)))
        out[0, k] = _unit(gray[:, :cx]), _unit(gray[:, cx:])           # left | right
        out[1, k] = _unit(gray[:cy]), _unit(gray[cy:])                 # top / bottom
    return out


def match(gray, n_strokes, templates, t_strokes):
    """Best two-component reading of each glyph: both rescaled halves must look like identified
    unseen glyphs whose stroke counts add up to the glyph's own."""
    onehot = np.full((MAX_STROKES + 1, len(templates)), -np.inf, np.float32)
    onehot[t_strokes, np.arange(len(templates))] = 0.0
    score, how = np.full(len(gray), -1.0, np.float32), np.zeros((len(gray), 3), np.int64)
    for i, g in enumerate(gray):
        sim = halves(g) @ templates.T                                   # (2, cuts, 2, 300)
        best = (sim[..., None, :] + onehot).max(-1)                     # (2, cuts, 2, strokes)
        arg = (sim[..., None, :] + onehot).argmax(-1)
        n = int(n_strokes[i])
        for sa in range(1, n):
            both = np.minimum(best[:, :, 0, sa], best[:, :, 1, n - sa])
            layout, cut = np.unravel_index(both.argmax(), both.shape)
            if both[layout, cut] > score[i]:
                score[i] = both[layout, cut]
                how[i] = layout, arg[layout, cut, 0, sa], arg[layout, cut, 1, n - sa]
    return score, how


def main():
    gen = json.loads((OUT / "generator.json").read_text())
    unseen = gen["unseen_chars"]
    table = R.table()
    level1 = np.load(OUT / "level1_gray.npy")
    rank = {c: i for i, c in enumerate(table)}
    chars, count = universe()
    gray = R.many(chars)
    assert gray.shape == (len(chars), 64, 64) and gray.dtype == np.uint8
    u_gray = level1[[rank[c] for c in unseen]]
    templates = np.stack([_unit(g) for g in u_gray])
    u_strokes = np.array([count[ord(c)] for c in unseen])
    assert u_strokes.max() <= MAX_STROKES
    score, how = match(gray, np.array([count[ord(c)] for c in chars]), templates, u_strokes)

    # Sanity on known compounds from the table itself (never part of the pool).
    l1 = [c for c in table if count.get(ord(c), 99) <= MAX_STROKES]
    l1_score, l1_how = match(level1[[rank[c] for c in l1]], np.array([count[ord(c)] for c in l1]), templates, u_strokes)
    known = [("明", "日月"), ("好", "女子"), ("林", "木木"), ("尖", "小大"), ("尘", "小土"), ("男", "田力"), ("岩", "山石"),
             ("吉", "士口"), ("杏", "木口"), ("呆", "口木"), ("早", "日十"), ("古", "十口"), ("叶", "口十"), ("圭", "土土"),
             ("仁", "亻二"), ("吕", "口口"), ("炎", "火火"), ("朋", "月月"), ("昌", "日日"), ("从", "人人"), ("双", "又又"),
             ("志", "士心"), ("旺", "日王"), ("坏", "土不"), ("灶", "火土"), ("杜", "木土"), ("汗", "氵干"), ("社", "礻土")]
    usable = [(c, p) for c, p in known if c in l1 and all(x in unseen for x in p)]
    pct = {c: float((l1_score < l1_score[l1.index(c)]).mean() * 100) for c, _ in usable}
    hit = {c: "".join(unseen[j] for j in l1_how[l1.index(c), 1:]) == p for c, p in usable}

    keep = np.sort(np.argsort(-score, kind="stable")[:M_POOL])
    pool = [chars[i] for i in keep]
    np.savez(OUT / "pool.npz", chars=np.array(pool), code=np.array([ord(c) for c in pool]), gray=gray[keep],
             score=score[keep], layout=how[keep, 0], part_a=how[keep, 1], part_b=how[keep, 2],
             strokes=np.array([count[ord(c)] for c in pool]))
    np.savez(OUT / "universe.npz", chars=np.array(chars), gray=gray, score=score)
    report = dict(universe=len(chars), M=len(pool), score_cut=float(score[keep].min()), score_median_kept=float(np.median(score[keep])),
                  layouts=dict(left_right=int((how[keep, 0] == 0).sum()), top_bottom=int((how[keep, 0] == 1).sum())),
                  sanity_known_compounds=dict(n=len(usable), percentile_among_level1=pct, components_recovered=hit,
                                              median_percentile=float(np.median(list(pct.values()))) if pct else None),
                  sources=dict(strokes="Unicode Unihan 17.0.0 kTotalStrokes (Unicode-3.0)", table="characters.txt (MIT)",
                               font="Source Han Sans SC v2.005 (SIL OFL 1.1)"),
                  examples=[f"{chars[i]}={'⿰⿱'[how[i, 0]]}{unseen[how[i, 1]]}{unseen[how[i, 2]]}:{score[i]:.2f}"
                            for i in np.argsort(-score)[:40]])
    (OUT / "pool.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
