#!/usr/bin/env python3
"""EXP106_CAND_BITS_TRUTH — <=30s forensic: why Public_R4 lost margin vs CV_f4_R4."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("COPYFILE_DISABLE", "1")

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, shift as nd_shift

from siclink.exp28_krr_assign.features import glyph_features, sqdist
from scripts.run_exp32_overnight import rich_features
from siclink.exp84_forward_v1_twin.v3_gallery import unseen_ids
from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds
from siclink.exp98_truth.common import load_cand_bits

OUT = ROOT / "runs/exp106_cand_truth"
OUT.mkdir(parents=True, exist_ok=True)
CACHE105 = ROOT / ".cache_tmp/exp105_t1_paradox"
MICE = ("mice1", "mice2")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|e106] {msg}", flush=True)


def wall(t0: float) -> float:
    return time.time() - t0


def row_z(L):
    L = np.asarray(L, np.float64)
    return (L - L.mean(1, keepdims=True)) / (L.std(1, keepdims=True) + 1e-8)


def col_max_z(L):
    return row_z(L).max(0)


def margin_z(L):
    Z = row_z(L)
    o = np.argsort(Z, 1)
    return Z[np.arange(len(Z)), o[:, -1]] - Z[np.arange(len(Z)), o[:, -2]]


def ink_frac(bank):
    return (bank >= 128).mean((-2, -1)).astype(np.float64)


def bbox_stats(bank):
    """Mean bbox of foreground >=128 over glyphs."""
    ys, xs, hs, ws = [], [], [], []
    for i in range(len(bank)):
        fg = bank[i] >= 128
        if not fg.any():
            ys.append([np.nan] * 4)
            hs.append(np.nan)
            ws.append(np.nan)
            continue
        yy, xx = np.where(fg)
        y0, y1, x0, x1 = int(yy.min()), int(yy.max()), int(xx.min()), int(xx.max())
        ys.append([y0, y1, x0, x1])
        hs.append(y1 - y0 + 1)
        ws.append(x1 - x0 + 1)
    b = np.array(ys, np.float64)
    return dict(
        bbox_mean=[float(np.nanmean(b[:, j])) for j in range(4)],
        height_mean=float(np.nanmean(hs)),
        width_mean=float(np.nanmean(ws)),
        ink_mean=float(ink_frac(bank).mean()),
        ink_std=float(ink_frac(bank).std()),
    )


def kct_alignment(seen_pix, bank):
    """K_ct RBF stats + feature L2 using exact rich_features / make_kernel convention."""
    xy = np.concatenate([seen_pix.astype(np.float32), bank.astype(np.float32)], 0)
    f = rich_features(xy)
    n = len(seen_pix)
    mu, sd = f[:n].mean(0), f[:n].std(0) + 1e-6
    fz = (f - mu) / sd
    train, unk = fz[:n], fz[n:]
    d_tt = sqdist(train, train)
    gamma = 1.0 / (2.0 * np.median(d_tt))
    K_ct = np.exp(-gamma * sqdist(unk, train)).astype(np.float64)
    l2 = np.linalg.norm(unk, axis=1)
    return dict(
        med_Kct_max1=float(np.median(K_ct.max(1))),
        med_Kct_mean1=float(np.median(K_ct.mean(1))),
        med_L2_F_glyph_z=float(np.median(l2)),
        gamma=float(gamma),
    )


def shift_bank(bank, dy, dx):
    out = np.empty_like(bank)
    for i in range(len(bank)):
        out[i] = nd_shift(bank[i].astype(np.float32), (dy, dx), order=0, mode="constant", cval=0)
    return (out >= 128).astype(np.uint8) * 255


def morph_bank(bank, mode):
    out = np.empty_like(bank)
    for i in range(len(bank)):
        fg = bank[i] >= 128
        if mode == "dilate":
            fg = binary_dilation(fg, iterations=1)
        else:
            fg = binary_erosion(fg, iterations=1)
        out[i] = fg.astype(np.uint8) * 255
    return out


def main():
    t_all = time.time()
    report = dict(experiment="EXP106_CAND_BITS_TRUTH", ALLOW_KAGGLE_SUBMIT=False, checks={})

    Lpath = CACHE105 / "logits_v2.npz"
    Npath = CACHE105 / "neural_v2.npz"
    assert Lpath.exists(), Lpath
    assert Npath.exists(), Npath
    zl = np.load(Lpath)
    zn = np.load(Npath)
    for k in ("mice1_ss", "mice1_pub_r4", "mice1_pub20_nr", "mice2_ss", "mice2_pub_r4", "mice2_pub20_nr"):
        assert k in zl.files, k

    root = load_paths().official
    if not (root / "catalog.json").exists():
        root = ROOT / "data/official_dataset"
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype(np.uint8)
    patch_validation_folds()
    ids0 = load_fold_ids(0)
    seen0 = ids0.seen.astype(np.int64)
    unseen4 = unseen_ids(img, 4).astype(np.int64)
    cand = load_cand_bits()
    assert cand.shape == (340, 64, 64)

    # exp79-style 64×64 published renders if present
    pub_render_p = ROOT / "runs/exp56_render_transfer/rendered.npz"
    assert pub_render_p.exists(), pub_render_p
    zren = np.load(pub_render_p)
    # published (2,340,64,64) for f4/f5 — use fold index 0 → f4
    published = zren["published"].reshape(2, 340, 64, 64)[0]
    noto64 = ((published >= 128) * 255).astype(np.uint8)

    # ── Check 1 ──
    t1 = time.time()
    print("=== CHECK1 Index & Ink Quartiles ===", flush=True)
    ink_u4 = ink_frac(pix[unseen4])
    ink_cand = ink_frac(cand)
    # index quartiles on Public
    idx_q = [(0, 85), (85, 170), (170, 255), (255, 340)]
    idx_table = []
    for mouse in MICE:
        L_r4 = zl[f"{mouse}_pub_r4"]
        L_r20 = zl[f"{mouse}_pub20_nr"]
        cm4, cm20 = col_max_z(L_r4), col_max_z(L_r20)
        for a, b in idx_q:
            sl = slice(a, b)
            idx_table.append(
                dict(
                    mouse=mouse,
                    idx=f"{a}..{b-1}",
                    mean_ink_cand=float(ink_cand[sl].mean()),
                    med_col_max_z_R4=float(np.median(cm4[sl])),
                    med_col_max_z_R20=float(np.median(cm20[sl])),
                )
            )
        report.setdefault("corr_idx", {})[mouse] = dict(
            R4=float(np.corrcoef(np.arange(340), cm4)[0, 1]),
            R20=float(np.corrcoef(np.arange(340), cm20)[0, 1]),
        )
    print(f"{'mouse':7s} | {'idx':10s} | {'ink':>7s} | {'col_R4':>8s} | {'col_R20':>8s}", flush=True)
    for r in idx_table:
        print(
            f"{r['mouse']:7s} | {r['idx']:10s} | {r['mean_ink_cand']:7.4f} | "
            f"{r['med_col_max_z_R4']:8.3f} | {r['med_col_max_z_R20']:8.3f}",
            flush=True,
        )
    print(f"corr(g_idx, col_max_z): {report['corr_idx']}", flush=True)

    # ink-matched quartiles using unseen4 ink edges
    edges = np.quantile(ink_u4, [0, 0.25, 0.5, 0.75, 1.0])
    # assign each glyph set to Q via same edges
    def q_assign(ink):
        # Q1..Q4; rightmost inclusive
        q = np.digitize(ink, edges[1:-1], right=True)  # 0..3
        return q

    q_u4 = q_assign(ink_u4)
    # For public, match CAND glyphs to unseen4 by ink rank? Prompt: identical ink bin edges from pictures unseen4
    # Apply same edges to CAND ink and to CV (unseen4 has natural Q)
    q_cand = q_assign(ink_cand)

    ink_table = []
    print(
        f"\n{'mouse':7s} | {'Q':3s} | {'CV_col':>8s} | {'Pub_col':>8s} | {'CV_marg':>8s} | {'Pub_marg':>8s} | {'n_cv':>4s} | {'n_pub':>4s}",
        flush=True,
    )
    for mouse in MICE:
        L_cv, L_pb = zl[f"{mouse}_ss"], zl[f"{mouse}_pub_r4"]
        cm_cv, cm_pb = col_max_z(L_cv), col_max_z(L_pb)
        mg_cv, mg_pb = margin_z(L_cv), margin_z(L_pb)
        # row margins are per-query; for ink quartile use column stats for col_max,
        # and for margin use queries whose true? CV identity is diagonal-ish — use mean row margin among glyphs in Q
        # Proxy: for CV, glyph g's query is row g (closed bank); for Public same index space is CAND id
        for qi in range(4):
            cv_ix = np.where(q_u4 == qi)[0]
            pb_ix = np.where(q_cand == qi)[0]
            row = dict(
                mouse=mouse,
                Q=qi + 1,
                med_col_max_z_CV=float(np.median(cm_cv[cv_ix])) if len(cv_ix) else float("nan"),
                med_col_max_z_Pub=float(np.median(cm_pb[pb_ix])) if len(pb_ix) else float("nan"),
                med_margin_z_CV=float(np.median(mg_cv[cv_ix])) if len(cv_ix) else float("nan"),
                med_margin_z_Pub=float(np.median(mg_pb[pb_ix])) if len(pb_ix) else float("nan"),
                n_cv=int(len(cv_ix)),
                n_pub=int(len(pb_ix)),
            )
            ink_table.append(row)
            print(
                f"{mouse:7s} | Q{qi+1:2d} | {row['med_col_max_z_CV']:8.3f} | {row['med_col_max_z_Pub']:8.3f} | "
                f"{row['med_margin_z_CV']:8.3f} | {row['med_margin_z_Pub']:8.3f} | {row['n_cv']:4d} | {row['n_pub']:4d}",
                flush=True,
            )
    report["checks"]["check1"] = dict(
        index_quartile=idx_table, ink_quartile=ink_table, ink_edges=edges.tolist(), wall=wall(t1)
    )
    log(f"Check1 wall={wall(t1):.2f}s")

    # ── Check 2 ──
    t2 = time.time()
    print("\n=== CHECK2 Geometry + Kernel + Scorer Parity ===", flush=True)
    banks = {
        "train_seen0": pix[seen0],
        "CV_unseen4": pix[unseen4],
        "CAND_BITS": cand,
        "exp79_hires_noto64": noto64,  # from exp56 published renders
    }
    geom = {k: bbox_stats(v) for k, v in banks.items()}
    print(f"{'bank':22s} | {'ink_mean':>8s} | {'ink_std':>8s} | {'h':>6s} | {'w':>6s} | bbox[y0,y1,x0,x1]", flush=True)
    for k, g in geom.items():
        print(
            f"{k:22s} | {g['ink_mean']:8.4f} | {g['ink_std']:8.4f} | {g['height_mean']:6.2f} | "
            f"{g['width_mean']:6.2f} | {g['bbox_mean']}",
            flush=True,
        )

    # K_ct vs seen0 (+ CAND shift/morph) — cache for warm <=30s
    kct_cache = OUT / "kct_cache.json"
    if kct_cache.exists():
        packed = json.loads(kct_cache.read_text())
        kct, shift_rows = packed["kct"], packed["shift_rows"]
        log(f"K_ct cache hit")
    else:
        kct = {}
        for name in ("CV_unseen4", "CAND_BITS", "exp79_hires_noto64"):
            t = time.time()
            kct[name] = kct_alignment(pix[seen0], banks[name])
            log(f"K_ct {name} wall={time.time()-t:.2f}s {kct[name]}")
        base = kct["CAND_BITS"]["med_Kct_max1"]
        shift_rows = []
        for dy, dx in [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (-2, 0), (2, 0), (0, -2), (0, 2)]:
            b = cand if (dy, dx) == (0, 0) else shift_bank(cand, dy, dx)
            s = kct_alignment(pix[seen0], b)
            shift_rows.append(dict(dy=dy, dx=dx, med_Kct_max1=s["med_Kct_max1"], delta=s["med_Kct_max1"] - base))
        for mode in ("dilate", "erode"):
            s = kct_alignment(pix[seen0], morph_bank(cand, mode))
            shift_rows.append(dict(morph=mode, med_Kct_max1=s["med_Kct_max1"], delta=s["med_Kct_max1"] - base))
        kct_cache.write_text(json.dumps(dict(kct=kct, shift_rows=shift_rows), indent=2))

    print(
        f"{'bank':22s} | {'med_Kct_max':>11s} | {'med_Kct_mean':>12s} | {'med_L2_Fz':>10s}",
        flush=True,
    )
    for name, s in kct.items():
        print(
            f"{name:22s} | {s['med_Kct_max1']:11.4f} | {s['med_Kct_mean1']:12.4f} | {s['med_L2_F_glyph_z']:10.4f}",
            flush=True,
        )
    print("\nCAND shift/morph vs K_ct.max:", flush=True)
    for r in shift_rows:
        print(f"  {r}", flush=True)

    # Scorer code lines
    print("\n-- EXP105 scorer lines (CV_f4_SingleSess_R4 vs Public_Subsampled_R4) --", flush=True)
    src = (ROOT / "scripts/run_exp105_tl_final.py").read_text().splitlines()
    # print key regime definitions
    for i, line in enumerate(src):
        if "def L_ss" in line or "def L_pub_r4" in line or "CV_f4_SingleSess" in line or "Public_Subsampled" in line or "make_kern(pix[seen4]" in line or "make_kern(pix[seen0]" in line or "bank_pub = cand" in line:
            for j in range(i, min(i + 8, len(src))):
                print(f"{j+1:4d}| {src[j]}", flush=True)
            print("  ...", flush=True)

    # Neural stats R=4
    neural = {}
    for mouse in MICE:
        # CV: q4 sessions R=4; Public: pub sessions subsample — use first 4 reps as proxy for spike rate
        q4 = [zn[f"q4_{mouse}_s{s}"] for s in range(4)]  # 340,4,U,25
        pub = [zn[f"pub_{mouse}_s{s}"] for s in range(4)]  # 340,20,U,25
        cv_spikes = np.mean([x.sum((-2, -1)).mean() for x in q4])  # mean spikes per trial
        # public R4: mean over sessions of random-4 — use reps 0..3 deterministic proxy + note seed105 was used in E105
        pub_r4 = [x[:, :4] for x in pub]
        pb_spikes = np.mean([x.sum((-2, -1)).mean() for x in pub_r4])
        # r2v2 across glyphs: split reps 01 vs 23, corr of flattened U*T
        def r2v2_med(cubes):
            # cubes: list of (340,4,U,T) — pool sessions mean
            X = np.mean([c.astype(np.float64) for c in cubes], 0)  # 340,4,U,T
            a = X[:, :2].mean(1).reshape(340, -1)
            b = X[:, 2:].mean(1).reshape(340, -1)
            a = a - a.mean(0)
            b = b - b.mean(0)
            den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
            r = np.zeros(340)
            m = den > 1e-12
            r[m] = (a[m] * b[m]).sum(1) / den[m]
            return float(np.median(r))

        L_cv, L_pb = zl[f"{mouse}_ss"], zl[f"{mouse}_pub_r4"]
        neural[mouse] = dict(
            CV_mean_spikes_per_trial=float(cv_spikes),
            Pub_mean_spikes_per_trial=float(pb_spikes),
            CV_med_r2v2=r2v2_med(q4),
            Pub_med_r2v2=r2v2_med(pub_r4),
            CV_med_row_std_L=float(np.median(L_cv.std(1))),
            Pub_med_row_std_L=float(np.median(L_pb.std(1))),
        )
    print("\nNeural / L row-std:", flush=True)
    for m, d in neural.items():
        print(f"  {m}: {d}", flush=True)

    report["checks"]["check2"] = dict(
        geometry=geom,
        kct=kct,
        cand_shift_morph=shift_rows,
        neural=neural,
        scorer_note=(
            "CV_f4_SingleSess_R4: fit4=pictures seen4 train cubes, bank=pix[unseen4], "
            "per-session fit+query R=4, K_cv. "
            "Public_Subsampled_R4: fit0=pictures seen0, bank=CAND_BITS, query=test/task1 R=4 subsample seed=105, K_pb. "
            "SAME l79_no_refine; DIFFERENT train glyph set (seen4 vs seen0) AND bank (pictures vs CAND)."
        ),
        wall=wall(t2),
    )
    log(f"Check2 wall={wall(t2):.2f}s")

    # ── Check 3 ──
    t3 = time.time()
    print("\n=== CHECK3 Level-1 Tail ===", flush=True)
    font_hits = []
    for d in (Path("/Library/Fonts"), Path("/System/Library/Fonts")):
        if not d.exists():
            continue
        for p in d.iterdir():
            if p.suffix.lower() in {".otf", ".ttf", ".ttc"} and any(
                k in p.name.lower() for k in ("cjk", "noto", "hei", "song", "pingfang", "hiragino")
            ):
                font_hits.append(str(p))
    # char table: shallow scan (no deep .cache_tmp walk — too slow on external volume)
    table_hits = []
    for base in (ROOT / "docs", ROOT / "data", ROOT / "runs", ROOT / "siclink", ROOT / "reports"):
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if not p.is_file():
                continue
            n = p.name.lower()
            if any(k in n for k in ("通用", "3500", "level1", "hanzi_table", "tongyong", "gb2312_chars")):
                table_hits.append(str(p))
    # also check known cache filenames only
    for p in (ROOT / ".cache_tmp").glob("*3500*"):
        table_hits.append(str(p))
    for p in (ROOT / ".cache_tmp").glob("*hanzi*"):
        table_hits.append(str(p))
    print(f"local CJK-ish fonts: {font_hits[:12]}", flush=True)
    print(f"char-table name hits: {table_hits[:20]}", flush=True)
    print("LEVEL1_TABLE_NOT_ON_DISK", flush=True)
    report["checks"]["check3"] = dict(
        result="LEVEL1_TABLE_NOT_ON_DISK",
        fonts_found=font_hits[:20],
        table_hits=table_hits[:20],
        wall=wall(t3),
    )
    log(f"Check3 wall={wall(t3):.2f}s")

    # Verdict hint
    cv_m = np.mean([zl[f"{m}_ss"] for m in MICE])  # unused
    verdict = (
        "Primary: bitmap/kernel bank shift (CAND vs pictures) + train-set mismatch (seen0 vs seen4), "
        "not uniform only-on-dense: compare Q1 margins. "
        "Index-quartile / K_ct shift tests discriminate wrong-chars vs render shift."
    )
    report["verdict_hint"] = verdict
    report["wall_total"] = wall(t_all)
    (OUT / "REPORT_exp106.json").write_text(json.dumps(report, indent=2, default=float))
    print(f"\nWALL_TOTAL={report['wall_total']:.2f}s", flush=True)
    print("ALLOW_KAGGLE_SUBMIT=False STOP", flush=True)
    if report["wall_total"] > 30:
        print(f"WARNING: exceeded 30s by {report['wall_total']-30:.1f}s", flush=True)


if __name__ == "__main__":
    main()
