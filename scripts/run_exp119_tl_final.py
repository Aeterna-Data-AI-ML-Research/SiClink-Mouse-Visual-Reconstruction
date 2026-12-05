#!/usr/bin/env python3
"""EXP119_TL_FINAL — ≤60s open-bank forensic: are true T1 glyphs missing from CAND_BITS?"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("COPYFILE_DISABLE", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))

if "torch" in sys.modules:
    raise RuntimeError("torch must not be imported")

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, sobel

from siclink.exp28_krr_assign.baseline import load_block
from siclink.exp28_krr_assign.features import WINDOWS, build_kernels, krr, reliability, sqdist, glyph_features
from siclink.exp95a_core.folds import patch_validation_folds
from siclink.exp98_truth.common import load_cand_bits
from siclink.validation import make_fold_splits

OUT = ROOT / "runs/exp119_t1_openbank"
CACHE = ROOT / ".cache_tmp/exp119_t1_openbank"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)
FONT = ROOT / ".cache_tmp/fonts/NotoSansSC-Regular.otf"
MICE = ("mice1", "mice2")
SIZE, SS, TH = 51.125, 4, 127.5
N_WIN = len(WINDOWS)

assert FONT.exists(), FONT
assert "torch" not in sys.modules


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|e119] {msg}", flush=True)


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items() if k not in ("top30_EXTRA_s1", "EXTRA_col_z_s1")}
    if isinstance(o, (np.floating, float)):
        return float(o)
    if isinstance(o, (np.integer, int)):
        return int(o)
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (list, tuple, set, frozenset)):
        return [clean(x) for x in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    return o


def gain_ll(count, rate, w):
    rate = np.maximum(rate, 0.01)
    weighted = count * w
    return weighted @ np.log(rate).T - weighted.sum(1, keepdims=True) * np.log((rate * w).sum(1))


def score_col_centered(L):
    return L - L.mean(0, keepdims=True)


def gb2312_level1_chars():
    out = []
    for b1 in range(0xB0, 0xD8):
        for b2 in range(0xA1, 0xFF):
            if b1 == 0xD7 and b2 >= 0xFA:
                continue
            try:
                out.append(bytes([b1, b2]).decode("gb2312"))
            except UnicodeDecodeError:
                continue
    assert len(out) == 3755, len(out)
    return out


def render_chars(chars, font_path=FONT):
    ft = ImageFont.truetype(str(font_path), round(SS * SIZE))
    out = np.empty((len(chars), 64, 64), np.uint8)
    for i, ch in enumerate(chars):
        box = ft.getbbox(ch)
        img = Image.new("L", (max(1, box[2] - box[0]), max(1, box[3] - box[1])))
        ImageDraw.Draw(img).text((-box[0], -box[1]), ch, fill=255, font=ft)
        bbox = img.getbbox()
        if bbox:
            img = img.crop(bbox)
        n = 64 * SS
        can = Image.new("L", (n, n))
        can.paste(img, ((n - img.width) // 2, (n - img.height) // 2))
        g = np.asarray(can, np.float32).reshape(64, SS, 64, SS).mean((1, 3))
        out[i] = ((g >= TH) * 255).astype(np.uint8)
    return out


def flat_norm(bank_u8):
    X = (bank_u8 >= 128).astype(np.float32).reshape(len(bank_u8), -1)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    return X


def ink_frac(bank):
    return (bank >= 128).mean((-2, -1)).astype(np.float64)


def contour_energy(bank):
    b = (bank >= 128).astype(np.float64)
    e = np.abs(sobel(b, axis=-1)) + np.abs(sobel(b, axis=-2))
    return e.mean((-2, -1))


def pct(a, ps):
    return {f"p{p}": float(np.percentile(a, p)) for p in ps}


def load_train_cube(root, blocks, mouse):
    """(2748,4,U,6) WINDOWS counts, glyph-ordered."""
    days = []
    U = None
    for s in range(1, 5):
        e = next(x for x in blocks if x["split"] == "train" and x["mouse"] == mouse and x["session"] == f"session{s}")
        U = int(e["n_units"])
        d = load_block(root / e["path"], U, windows=WINDOWS)
        bins = d["X"].reshape(-1, U, N_WIN)
        order = np.lexsort((d["ids"].astype(str), d["y"]))
        assert np.array_equal(d["y"][order], np.repeat(np.arange(2748), 4))
        days.append(bins[order].reshape(2748, 4, U, N_WIN).astype(np.float32))
    return days, U


def load_public_cube(root, blocks, mouse):
    """list of 4 sessions (340,20,U,6)."""
    out = []
    for s in range(1, 5):
        e = next(
            x
            for x in blocks
            if x.get("split") == "test"
            and x.get("task") == "task1"
            and x["mouse"] == mouse
            and x["session"] == f"session{s}"
        )
        U = int(e["n_units"])
        d = load_block(root / e["path"], U, windows=WINDOWS)
        assert np.unique(np.diff(d["gp"])).tolist() == [20]
        out.append(d["X"].reshape(340, 20, U, N_WIN).astype(np.float32))
    return out


def fit_base_krr(days, glyph_ids, kern):
    """Fit rates for bank from train days on glyph_ids. Returns rates_bank, w."""
    # emp mean over sessions×reps for fit glyphs
    stack = np.concatenate([days[s][glyph_ids] for s in range(4)], 1)  # G,16,U,6
    emp = stack.mean(1).reshape(len(glyph_ids), -1)  # G, U*6
    first = np.mean([days[s][glyph_ids][:, 0].reshape(len(glyph_ids), -1) for s in range(4)], 0)
    _, rates_c = krr(emp, kern)
    w = reliability(emp, first, kern, power=0.75)
    return rates_c.astype(np.float64), w.astype(np.float64)


def eval_open_arm(days_or_pub, rates_bank, w, n_target, is_public, R, seed=105):
    """Per-session L_cc metrics. days: list of (G,Rmax,U,6) for query glyphs."""
    n_extra = rates_bank.shape[0] - n_target
    assert n_extra > 0
    fracs, gaps, = [], []
    top30_sets = []
    L_s1 = None
    for si, cube in enumerate(days_or_pub):
        if is_public:
            if R == 4:
                rng = np.random.default_rng(seed + si)
                reps = rng.choice(20, 4, replace=False)
                Q = cube[:, reps].mean(1).reshape(340, -1)
            else:
                Q = cube.mean(1).reshape(340, -1)
        else:
            # CV: cube is (340,4,U,6) already for unseen
            Q = cube.mean(1).reshape(len(cube), -1)
        L = gain_ll(Q.astype(np.float64), rates_bank, w)
        Lc = score_col_centered(L)
        # permutation gate once
        if si == 0:
            perm = np.random.default_rng(119).permutation(len(Lc))
            Lc2 = score_col_centered(gain_ll(Q[perm].astype(np.float64), rates_bank, w))
            assert np.max(np.abs(Lc2 - Lc[perm])) < 1e-4
        pred = Lc.argmax(1)
        frac = float((pred >= n_target).mean())
        row_std = Lc.std(1) + 1e-8
        max_t = Lc[:, :n_target].max(1)
        max_e = Lc[:, n_target:].max(1)
        gap = (max_t - max_e) / row_std
        fracs.append(frac)
        gaps.append(float(np.median(gap)))
        # top-30 EXTRA by column max
        col_max = Lc[:, n_target:].max(0)
        top = np.argpartition(-col_max, 30)[:30]
        top30_sets.append(set(top.tolist()))
        if si == 0:
            L_s1 = Lc
    # cross-mouse needs s1 col z — return s1 EXTRA col_max z for later
    col_z = None
    if L_s1 is not None:
        cm = L_s1[:, n_target:].max(0)
        col_z = (cm - cm.mean()) / (cm.std() + 1e-8)
    return dict(
        frac_top1_in_EXTRA=float(np.mean(fracs)),
        med_gap_target_minus_extra=float(np.mean(gaps)),
        top30_EXTRA_s1=top30_sets[0],
        EXTRA_col_z_s1=col_z,
        frac_per_sess=fracs,
    )


def margin_pack(L):
    Z = (L - L.mean(1, keepdims=True)) / (L.std(1, keepdims=True) + 1e-8)
    o = np.argsort(Z, 1)
    top1 = Z[np.arange(len(Z)), o[:, -1]]
    top2 = Z[np.arange(len(Z)), o[:, -2]]
    return dict(
        med_row_std=float(np.median(L.std(1))),
        med_top1_z=float(np.median(top1)),
        med_margin_z=float(np.median(top1 - top2)),
    )


def main():
    t_all = time.time()
    report = dict(experiment="EXP119_TL_FINAL", ALLOW_KAGGLE_SUBMIT=False)
    assert "torch" not in sys.modules

    root = load_paths().official
    if not (root / "catalog.json").exists():
        root = ROOT / "data/official_dataset"
    blocks = json.loads((root / "catalog.json").read_text())["blocks"]
    pics = np.load(root / "train/pictures.npz")["images"]
    pix = ((pics >= 128) * 255).astype(np.uint8)
    cand = load_cand_bits()
    if cand.max() <= 1.5:
        cand = ((cand > 0.5) * 255).astype(np.uint8)
    else:
        cand = ((cand >= 128) * 255).astype(np.uint8)
    assert cand.shape == (340, 64, 64)

    # ── Check 1: render + coverage ──
    log(f"font={FONT}")
    chars = gb2312_level1_chars()
    cache_gb = CACHE / "gb2312_l1_noto64.npz"
    if cache_gb.exists():
        z = np.load(cache_gb, allow_pickle=True)
        gb = z["imgs"]
        chars_s = list(z["chars"])
        assert chars_s == chars
        log(f"loaded cached GB2312 {gb.shape}")
    else:
        t0 = time.time()
        gb = render_chars(chars)
        assert time.time() - t0 < 6.0, time.time() - t0
        np.savez_compressed(cache_gb, imgs=gb, chars=np.array(chars))
        log(f"rendered GB2312 wall={time.time()-t0:.2f}s")

    Ft, Fg = flat_norm(pix), flat_norm(gb)
    sims_tr = Ft @ Fg.T
    top_tr = sims_tr.argmax(1)
    corr_tr = sims_tr[np.arange(2748), top_tr]
    med_tr = float(np.median(corr_tr))
    assert med_tr >= 0.92, med_tr
    Fc = flat_norm(cand)
    sims_c = Fc @ Fg.T
    top_c = sims_c.argmax(1)
    corr_c = sims_c[np.arange(340), top_c]

    matched_tr = set(int(i) for i in top_tr[corr_tr >= 0.85])
    matched_c = set(int(i) for i in top_c[corr_c >= 0.85])
    n_overlap_gb = len(matched_tr & matched_c)
    sims_ct = Fc @ Ft.T
    n_cand_near_train = int((sims_ct.max(1) >= 0.85).sum())
    # Hard identity disjointness (unicode), not visual NN collisions
    codes2748_pre = np.load(ROOT / "runs/exp56_render_transfer/mapping.npz")["code"].astype(np.int64)
    cand_codes_pre = np.load(ROOT / ".cache_tmp/exp115_t1_truth/cand_codes.npz")["code"].astype(np.int64)
    n_overlap = len(set(codes2748_pre.tolist()) & set(cand_codes_pre.tolist()))
    assert n_overlap == 0, n_overlap

    all_ix = set(range(3755))
    # EXTRA = GB chars not top-1-claimed by any train or CAND glyph
    claimed = set(int(i) for i in top_tr) | set(int(i) for i in top_c)
    extra_ix = sorted(all_ix - claimed)
    EXTRA = gb[extra_ix]
    EXTRA_chars = [chars[i] for i in extra_ix]
    log(f"EXTRA={len(EXTRA)} matched_tr_ge085={len(matched_tr)} matched_c_ge085={len(matched_c)} gb_nn_collision={n_overlap_gb}")

    def ink_contour_stats(bank, name):
        ink = ink_frac(bank)
        ce = contour_energy(bank)
        return dict(
            name=name,
            n=len(bank),
            ink={**pct(ink, (10, 50, 90, 99)), "mean": float(ink.mean())},
            contour={**pct(ce, (50, 90)), "mean": float(ce.mean())},
        )

    check1 = {
        "font": str(FONT),
        "n_train_matched_ge_0.85": int((corr_tr >= 0.85).sum()),
        "median_corr_train": med_tr,
        "p05_corr_train": float(np.percentile(corr_tr, 5)),
        "n_cand_matched_ge_0.85": int((corr_c >= 0.85).sum()),
        "median_corr_cand": float(np.median(corr_c)),
        "p05_corr_cand": float(np.percentile(corr_c, 5)),
        "n_overlap_train_vs_cand": n_overlap,
        "n_overlap_gb_nn_ge_0.85": n_overlap_gb,
        "n_cand_near_train_ge_0.85": n_cand_near_train,
        "len_EXTRA_GB2312": len(EXTRA),
        "ink_tail": [
            ink_contour_stats(pix, "train_2748"),
            ink_contour_stats(cand, "CAND_340"),
            ink_contour_stats(EXTRA, "EXTRA_GB2312"),
        ],
    }
    report["check1"] = check1

    # ── CV_f4 ids + Noto banks ──
    patch_validation_folds()
    folds = make_fold_splits(pics, seed=0)
    pool = np.setdiff1d(np.arange(2748), np.concatenate([s.unseen_targets for s in folds]))
    rand = np.random.default_rng(3205).permutation(pool)
    unseen4 = rand[680:1020].astype(np.int64)
    seen4 = np.setdiff1d(np.arange(2748), unseen4)
    assert len(seen4) == 2408 and len(unseen4) == 340
    assert set(seen4).isdisjoint(set(unseen4))

    codes2748 = codes2748_pre
    cand_codes = cand_codes_pre

    def noto_from_codes(codes):
        return render_chars([chr(int(c)) for c in codes])

    cache_noto = CACHE / "noto_banks.npz"
    if cache_noto.exists():
        zn = np.load(cache_noto)
        noto_unseen4, noto_cand = zn["unseen4"], zn["cand"]
    else:
        noto_unseen4 = noto_from_codes(codes2748[unseen4])
        noto_cand = noto_from_codes(cand_codes)
        np.savez_compressed(cache_noto, unseen4=noto_unseen4, cand=noto_cand)
    assert noto_unseen4.shape == (340, 64, 64) and noto_cand.shape == (340, 64, 64)

    # ── Load neural ──
    log("loading neural cubes")
    neural_cache = CACHE / "neural_cubes.npz"
    train_days = {}
    pub_days = {}
    if neural_cache.exists():
        zn = np.load(neural_cache)
        for m in MICE:
            train_days[m] = [zn[f"{m}_tr_s{s}"] for s in range(4)]
            pub_days[m] = [zn[f"{m}_pub_s{s}"] for s in range(4)]
        log("loaded neural cache")
    else:
        for m in MICE:
            train_days[m], _ = load_train_cube(root, blocks, m)
            pub_days[m] = load_public_cube(root, blocks, m)
        arrs = {}
        for m in MICE:
            for s, d in enumerate(train_days[m]):
                arrs[f"{m}_tr_s{s}"] = d
            for s, d in enumerate(pub_days[m]):
                arrs[f"{m}_pub_s{s}"] = d
        np.savez_compressed(neural_cache, **arrs)
        log("wrote neural cache")

    # ── Check 2 arms ──
    log("Check2 open-bank arms")
    rng = np.random.default_rng(119)
    # EXTRA decoys for 30% missing swap
    decoy_ix = rng.choice(len(EXTRA), 102, replace=False)

    def build_kern(fit_pix, bank_pix):
        return build_kernels((fit_pix >= 128).astype(np.float32), (bank_pix >= 128).astype(np.float32))

    arms_spec = []

    # CTRL 0%
    bank0 = np.concatenate([noto_unseen4, EXTRA], 0)
    # CTRL 30%: move 102 true unseen into EXTRA region conceptually — replace 102 TARGET slots with decoys,
    # and put the 102 true glyphs into EXTRA (append replacing those decoy slots to keep len EXTRA same)
    miss = rng.choice(340, 102, replace=False)
    keep = np.setdiff1d(np.arange(340), miss)
    # TARGET: 238 true + 102 decoys; EXTRA: (EXTRA without decoys used) + 102 true missing
    # Keep len(TARGET)=340, len(EXTRA)=len(EXTRA)
    decoys = EXTRA[decoy_ix]
    target30 = np.concatenate([noto_unseen4[keep], decoys], 0)
    # EXTRA30: remove decoy_ix from EXTRA, add noto_unseen4[miss]
    mask_ex = np.ones(len(EXTRA), dtype=bool)
    mask_ex[decoy_ix] = False
    extra30 = np.concatenate([EXTRA[mask_ex], noto_unseen4[miss]], 0)
    assert len(target30) == 340 and len(extra30) == len(EXTRA)
    bank30 = np.concatenate([target30, extra30], 0)

    bank_pub_cand = np.concatenate([noto_cand, EXTRA], 0)
    # also cand_bits bank variant for check3 only

    results = {}

    def run_arm(name, fit_ids, bank, n_tgt, query_mode):
        """query_mode: cv_unseen | pub_r4 | pub_r20 | pub_r4_fit2748"""
        out = {}
        xm = {}
        for m in MICE:
            days = train_days[m]
            kern = build_kern(pix[fit_ids], bank)
            rates, w = fit_base_krr(days, fit_ids, kern)
            assert rates.shape[0] == len(bank)
            if query_mode == "cv_unseen":
                qcubes = [days[s][unseen4] for s in range(4)]  # (340,4,U,6)
                met = eval_open_arm(qcubes, rates, w, n_tgt, is_public=False, R=4)
            elif query_mode == "pub_r4":
                met = eval_open_arm(pub_days[m], rates, w, n_tgt, is_public=True, R=4, seed=105)
            elif query_mode == "pub_r20":
                met = eval_open_arm(pub_days[m], rates, w, n_tgt, is_public=True, R=20)
            else:
                raise ValueError(query_mode)
            out[m] = met
            xm[m] = met["top30_EXTRA_s1"]
        agree = xm["mice1"] & xm["mice2"]
        # map local EXTRA idx → char
        for m in MICE:
            out[m]["xm_top30_EXTRA_agree_cnt"] = len(agree)
        # store agree chars with col z from public arms
        agree_chars = []
        if out["mice1"]["EXTRA_col_z_s1"] is not None:
            for j in sorted(agree, key=lambda j: -(out["mice1"]["EXTRA_col_z_s1"][j] + out["mice2"]["EXTRA_col_z_s1"][j])):
                agree_chars.append(
                    dict(
                        char=EXTRA_chars[j] if name != "CTRL_30pct_Missing_R4" else "?",
                        idx=int(j),
                        m1_col_z=float(out["mice1"]["EXTRA_col_z_s1"][j]),
                        m2_col_z=float(out["mice2"]["EXTRA_col_z_s1"][j]),
                    )
                )
        # fix chars for CTRL_30 — EXTRA_chars list differs; use '?'
        if name != "CTRL_30pct_Missing_R4":
            for a in agree_chars:
                a["char"] = EXTRA_chars[a["idx"]]
        return dict(mice=out, xm_agree_cnt=len(agree), xm_agree_chars=agree_chars[:10])

    results["CTRL_0pct_Missing_R4"] = run_arm("CTRL_0pct_Missing_R4", seen4, bank0, 340, "cv_unseen")
    results["CTRL_30pct_Missing_R4"] = run_arm("CTRL_30pct_Missing_R4", seen4, bank30, 340, "cv_unseen")
    results["Public_R4_Matched_seen4"] = run_arm("Public_R4_Matched", seen4, bank_pub_cand, 340, "pub_r4")
    results["Public_R4_Matched_train2748"] = run_arm("Public_R4_Matched", np.arange(2748), bank_pub_cand, 340, "pub_r4")
    results["Public_R20_Full"] = run_arm("Public_R20_Full", np.arange(2748), bank_pub_cand, 340, "pub_r20")
    report["check2"] = results
    log("Check2 done")

    # ── Check 3: margin attribution ──
    log("Check3 margin")
    check3 = {}

    def closed_bank_metrics(fit_ids, bank_pix, query_cubes, label):
        """Closed 340-bank gain_ll; return per-mouse margin stats + Kct."""
        kern = build_kern(pix[fit_ids], bank_pix)
        row = {"disjoint_med_Kct_max1": float(np.median(kern["K_ct"].max(1)))}
        for m in MICE:
            rates, w = fit_base_krr(train_days[m], fit_ids, kern)
            Ls = []
            for cube in query_cubes[m]:
                Q = cube.mean(1).reshape(len(cube), -1)
                Ls.append(gain_ll(Q.astype(np.float64), rates, w))
            # average metrics across sessions (not L)
            packs = [margin_pack(L) for L in Ls]
            row[m] = {
                k: float(np.mean([p[k] for p in packs])) for k in ("med_row_std", "med_top1_z", "med_margin_z")
            }
        return row

    # CV queries for unseen4
    cv_q = {m: [train_days[m][s][unseen4] for s in range(4)] for m in MICE}
    # Public R4
    pub_q4 = {}
    for m in MICE:
        cubes = []
        for si, cube in enumerate(pub_days[m]):
            rngs = np.random.default_rng(105 + si)
            reps = rngs.choice(20, 4, replace=False)
            cubes.append(cube[:, reps])
        pub_q4[m] = cubes

    check3["CV_f4_R4 + pictures[unseen4]"] = closed_bank_metrics(seen4, pix[unseen4], cv_q, "pic")
    check3["CV_f4_R4 + Noto[unseen4]"] = closed_bank_metrics(seen4, noto_unseen4, cv_q, "noto_u")
    check3["Public_R4 + CAND_BITS"] = closed_bank_metrics(seen4, cand, pub_q4, "cand")
    check3["Public_R4 + Noto[CAND340]"] = closed_bank_metrics(seen4, noto_cand, pub_q4, "noto_c")
    # assert disjoint train vs bank for picture case
    assert set(seen4.tolist()).isdisjoint(set(unseen4.tolist()))
    report["check3"] = check3

    # ── Verdict ──
    def arm_frac(name):
        r = results[name]["mice"]
        return 0.5 * (r["mice1"]["frac_top1_in_EXTRA"] + r["mice2"]["frac_top1_in_EXTRA"])

    def arm_xm(name):
        return results[name]["xm_agree_cnt"]

    f0, f30 = arm_frac("CTRL_0pct_Missing_R4"), arm_frac("CTRL_30pct_Missing_R4")
    fR4 = arm_frac("Public_R4_Matched_seen4")
    fR20 = arm_frac("Public_R20_Full")
    x0, x30 = arm_xm("CTRL_0pct_Missing_R4"), arm_xm("CTRL_30pct_Missing_R4")
    xR4, xR20 = arm_xm("Public_R4_Matched_seen4"), arm_xm("Public_R20_Full")

    # separate from 0% toward 30% on BOTH frac and xm for BOTH public arms
    def toward_30(fp, xp):
        # clearly separate: closer to 30% than 0%, or exceeds 0% by meaningful margin toward 30%
        if f30 <= f0 + 1e-6:
            return False
        return (fp - f0) >= 0.4 * (f30 - f0) and (xp - x0) >= 0.4 * max(x30 - x0, 1)

    missing = toward_30(fR4, xR4) and toward_30(fR20, xR20)
    verdict = "MISSING_T1_GLYPHS_FOUND" if missing else "CAND_BITS_100PCT_EXACT"

    # Top-10 if Public_R20 beats CTRL_0 by +5pp on frac
    top10 = []
    if (fR20 - f0) * 100 >= 5.0:
        top10 = results["Public_R20_Full"]["xm_agree_chars"]

    wall = time.time() - t_all
    report["verdict"] = verdict
    report["wall"] = wall
    report["summary"] = dict(
        frac_CTRL0=f0, frac_CTRL30=f30, frac_PubR4=fR4, frac_PubR20=fR20,
        xm_CTRL0=x0, xm_CTRL30=x30, xm_PubR4=xR4, xm_PubR20=xR20, top10=top10,
    )
    (OUT / "REPORT_exp119_tl.json").write_text(json.dumps(clean(report), indent=2))

    # ── PRINT ──
    print("\n=== Check 1: GB2312 Level-1 coverage & ink tail ===", flush=True)
    print(f"font: {FONT}", flush=True)
    print(
        f"train: matched_ge0.85={check1['n_train_matched_ge_0.85']}/2748 med={check1['median_corr_train']:.4f} "
        f"p05={check1['p05_corr_train']:.4f}",
        flush=True,
    )
    print(
        f"CAND: matched_ge0.85={check1['n_cand_matched_ge_0.85']}/340 med={check1['median_corr_cand']:.4f} "
        f"p05={check1['p05_corr_cand']:.4f} overlap_GB={check1['n_overlap_train_vs_cand']} "
        f"EXTRA={check1['len_EXTRA_GB2312']}",
        flush=True,
    )
    for st in check1["ink_tail"]:
        ink, ce = st["ink"], st["contour"]
        print(
            f"ink {st['name']}: mean={ink['mean']:.4f} p10/50/90/99="
            f"{ink['p10']:.4f}/{ink['p50']:.4f}/{ink['p90']:.4f}/{ink['p99']:.4f} | "
            f"contour p50/p90={ce['p50']:.4f}/{ce['p90']:.4f}",
            flush=True,
        )

    print("\n=== Check 2: Open-bank CTRL0 / CTRL30 / Public ===", flush=True)
    print("arm | mouse | frac_top1_in_EXTRA | med_gap_t-e | xm_top30_EXTRA_agree_cnt", flush=True)
    for arm in (
        "CTRL_0pct_Missing_R4",
        "CTRL_30pct_Missing_R4",
        "Public_R4_Matched_seen4",
        "Public_R4_Matched_train2748",
        "Public_R20_Full",
    ):
        r = results[arm]
        for m in MICE:
            met = r["mice"][m]
            print(
                f"{arm:28s} | {m} | {met['frac_top1_in_EXTRA']*100:5.1f}% | "
                f"{met['med_gap_target_minus_extra']:+.3f} | {r['xm_agree_cnt']}",
                flush=True,
            )
    if top10:
        print("Top-10 cross-mouse agreed EXTRA (Public_R20):", flush=True)
        for a in top10:
            print(f"  {a['char']} m1_z={a['m1_col_z']:+.3f} m2_z={a['m2_col_z']:+.3f}", flush=True)

    print("\n=== Check 3: EXP105 margin drop attribution ===", flush=True)
    print("condition | med_Kct_max1 | m1 row_std/top1_z/marg_z | m2 row_std/top1_z/marg_z", flush=True)
    for cond, row in check3.items():
        m1, m2 = row["mice1"], row["mice2"]
        print(
            f"{cond:32s} | {row['disjoint_med_Kct_max1']:.4f} | "
            f"{m1['med_row_std']:.2f}/{m1['med_top1_z']:.3f}/{m1['med_margin_z']:.3f} | "
            f"{m2['med_row_std']:.2f}/{m2['med_top1_z']:.3f}/{m2['med_margin_z']:.3f}",
            flush=True,
        )

    print(f"\nwall={wall:.2f}s", flush=True)
    print(f"VERDICT = {verdict}", flush=True)
    print(
        f"  frac CTRL0/30/PubR4/PubR20={f0*100:.1f}/{f30*100:.1f}/{fR4*100:.1f}/{fR20*100:.1f}% | "
        f"xm {x0}/{x30}/{xR4}/{xR20}",
        flush=True,
    )
    print("ALLOW_KAGGLE_SUBMIT=False", flush=True)
    print(f"wrote {OUT/'REPORT_exp119_tl.json'}", flush=True)
    if wall > 60:
        print(f"WARNING wall {wall:.1f}s > 60s", flush=True)


if __name__ == "__main__":
    main()
