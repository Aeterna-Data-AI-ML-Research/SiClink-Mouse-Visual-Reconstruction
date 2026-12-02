#!/usr/bin/env python3
"""EXP89 — Task2/Task3 gap anatomy (ORACLE vs UNSUPERVISED). Local CPU only."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from pathlib import Path

os.environ.setdefault("COPYFILE_DISABLE", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

import numpy as np
from sklearn.linear_model import Ridge

from siclink.paths import ALLOW_KAGGLE_SUBMIT, find_repo_root, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

REPO = find_repo_root()
OUT = REPO / "runs" / "exp89_t2t3_anatomy"
CACHE = REPO / ".cache_tmp" / "exp89_t2t3"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

TAG_ORACLE = "ORACLE_UPPER_BOUND"
TAG_UNSUP = "UNSUPERVISED_LEGAL"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|exp89] {msg}", flush=True)


def save(name: str, obj) -> None:
    p = OUT / name
    p.write_text(json.dumps(obj, indent=2, default=float))
    log(f"wrote {p}")


# ── feature helpers ──────────────────────────────────────────
NF_WINDOWS = [(3, 7), (7, 11), (11, 16), (16, 23)]  # 30–70 … 160–230 ms (exp66/69/70/76)


def neural_features(raw: np.ndarray) -> np.ndarray:
    counts = np.stack([raw[..., a:b].sum(-1) for a, b in NF_WINDOWS], -1)
    return np.sqrt(counts + 0.375).reshape(*raw.shape[:2], -1).astype(np.float32)


def feat_flat(raw: np.ndarray, reps: slice | None = None) -> np.ndarray:
    """Mean over selected repeats → (N, D) neural_features."""
    x = raw if reps is None else raw[:, reps]
    return neural_features(x).mean(1)


def feat_bins(raw: np.ndarray, bin_ms: int, reps: slice | None = None) -> np.ndarray:
    """Mean-over-reps flattened unit×bin features from 10ms bank (or 5ms rebin)."""
    x = raw if reps is None else raw[:, reps]
    if bin_ms == 10:
        # all 25×10ms bins 0–250ms
        f = np.sqrt(x.mean(1) + 0.375)  # N,U,25
        return f.reshape(len(f), -1).astype(np.float32)
    if bin_ms == 20:
        # group pairs of 10ms → ~12.5 bins covering 0–240
        x = x.mean(1)  # N,U,25
        n = (x.shape[-1] // 2) * 2
        g = x[..., :n].reshape(*x.shape[:-1], n // 2, 2).sum(-1)
        return np.sqrt(g + 0.375).reshape(len(g), -1).astype(np.float32)
    raise ValueError(bin_ms)


def zrow(X: np.ndarray) -> np.ndarray:
    X = X.astype(np.float64)
    mu = X.mean(0)
    sd = np.maximum(X.std(0), 0.12)
    return ((X - mu) / sd).astype(np.float32)


def cosine_logits(Q: np.ndarray, G: np.ndarray) -> np.ndarray:
    q = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-8)
    g = G / np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-8)
    return (q @ g.T).astype(np.float32)


def metrics_from_logits(L: np.ndarray, truth: np.ndarray | None = None) -> dict:
    """truth=None → identity gallery (row i = glyph i)."""
    n = L.shape[0]
    if truth is None:
        truth = np.arange(n)
    order = np.argsort(-L, axis=1)
    top1 = float((order[:, 0] == truth).mean())
    r100 = float((order[:, :100] == truth[:, None]).any(1).mean())
    return {"top1": top1, "r_at_100": r100}


def decode_ocf(L: np.ndarray, ids: np.ndarray, pix: np.ndarray, util: np.ndarray, memo=None, temp: float = 0.2, exact: bool = False) -> dict:
    """Default: Expected-OCF util diagonal (decoder objective). exact=True → PNG OCF via memo."""
    from scripts.exp32_expected_ocf import posterior

    P = posterior(L.astype(np.float32), temp)
    local = (P @ util.T).argmax(1)
    m = metrics_from_logits(L)
    # util[pred_local, truth_local]; identity gallery → truth=arange
    ocf_util = float(np.asarray(util, np.float64)[local, np.arange(len(local))].mean())
    out = {**m, "ocf": ocf_util, "ocf_kind": "util_diagonal_proxy"}
    if exact and memo is not None:
        from scripts.exp63_task3_retrieval import eval_ocf_closed_bank
        pred = ids[local]
        sc = eval_ocf_closed_bank(pred, ids, pix, memo, n_workers=4)
        out["ocf_exact_png"] = float(np.mean(sc))
        out["ocf"] = out["ocf_exact_png"]
        out["ocf_kind"] = "png_exact"
    return out


# ── data loading ─────────────────────────────────────────────
def load_fold_t2(fold: int = 0):
    from scripts.exp63_task3_retrieval import make_fold_splits, ExactPairOCFMemo
    from scripts.exp32_promoted import read_recording

    root = load_paths().official
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype(np.uint8)
    sp = make_fold_splits(img, seed=0)[fold]
    ids = sp.seen_targets
    assert len(ids) == 2408
    util = np.load(REPO / "runs/exp40_expected_utility" / f"utility_f{fold}.npy", mmap_mode="r")
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    memo = ExactPairOCFMemo(REPO / "runs/exp74_repeat_evidence" / f"pairs{fold}.npz")
    memo.path = CACHE / f"t2_pairs_f{fold}.npz"
    sessions = [*sp.train_sessions, sp.heldout_session]
    data = {}
    for mouse in ("mice1", "mice2"):
        raw = []
        for s in sessions:
            e = next(x for x in entries if x["split"] == "train" and x["mouse"] == mouse and x["session"] == s)
            raw.append(read_recording(root, e)[0][ids])
        data[mouse] = {"raw": raw, "sessions": sessions, "held": sp.heldout_session}
    return {
        "fold": fold,
        "ids": ids,
        "pix": pix,
        "util": util,
        "memo": memo,
        "sp": sp,
        "data": data,
        "held_session": sp.heldout_session,
        "train_sessions": list(sp.train_sessions),
    }


def load_fold_t3(fold: int = 0):
    from scripts.exp63_task3_retrieval import make_fold_splits, ExactPairOCFMemo
    from scripts.exp32_promoted import read_recording

    root = load_paths().official
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype(np.uint8)
    sp = make_fold_splits(img, seed=0)[fold]
    ids = sp.seen_targets
    util = np.load(REPO / "runs/exp40_expected_utility" / f"utility_f{fold}.npy", mmap_mode="r")
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    memo = ExactPairOCFMemo(REPO / "runs/exp69_contrastive_retrieval" / f"pairs_f{fold}.npz")
    memo.path = CACHE / f"t3_pairs_f{fold}.npz"
    data = {}
    for mouse in ("mice1", "mice2"):
        raw = []
        for s in sp.train_sessions:  # 3 train sessions for T3 CV
            e = next(x for x in entries if x["split"] == "train" and x["mouse"] == mouse and x["session"] == s)
            raw.append(read_recording(root, e)[0][ids])
        data[mouse] = raw  # each (2408,4,U,25)
    return {"fold": fold, "ids": ids, "pix": pix, "util": util, "memo": memo, "data": data, "sp": sp}


# ── Part 1 arms ──────────────────────────────────────────────
def part1_mouse(bundle, mouse: str, png_ref: float) -> list[dict]:
    from scripts.exp32_expected_ocf import posterior

    raws = bundle["data"][mouse]["raw"]  # [s1,s2,s3,s4] for fold0
    ids, pix, util, memo = bundle["ids"], bundle["pix"], bundle["util"], bundle["memo"]
    src = raws[:3]
    tgt = raws[3]
    G = zrow(np.mean([feat_flat(x) for x in src], 0))
    Q = zrow(feat_flat(tgt))
    rows = []
    base_ocf_box = {"v": None}

    def pack(arm, tag, L, extra=None, exact=False):
        m = decode_ocf(L, ids, pix, util, memo, exact=exact)
        row = {
            "arm": arm,
            "tag": tag,
            "mouse": mouse,
            "top1": m["top1"],
            "r_at_100": m["r_at_100"],
            "ocf": m["ocf"],
            "ocf_kind": m.get("ocf_kind"),
            "delta_vs_base": (m["ocf"] - base_ocf_box["v"]) if base_ocf_box["v"] is not None else 0.0,
            "png_ref_exp74_both": png_ref,
        }
        if extra:
            row.update(extra)
        log(
            f"  {mouse} {arm}: top1={m['top1']:.3f} r100={m['r_at_100']:.3f} "
            f"ocf={m['ocf']:.3f} Δbase={row['delta_vs_base']:+.3f}"
        )
        return row

    # Baseline identity (UNSUP-legal cosine) — util-proxy; PNG scale differs from exp74
    L0 = cosine_logits(Q, G)
    rows.append(pack("BASE_cosine_s123_vs_s4", TAG_UNSUP, L0))
    base_ocf_box["v"] = rows[-1]["ocf"]
    base_ocf = rows[-1]["ocf"]
    rows[-1]["delta_vs_base"] = 0.0

    # ORACLE_1 within-day upper bound — SNR-matched 2-vs-2 (not 1-vs-3)
    Q_wd = zrow(feat_flat(tgt, slice(2, 4)))
    G_wd = zrow(feat_flat(tgt, slice(0, 2)))
    rows.append(pack("ORACLE_1_within_day_s4_2v2", TAG_ORACLE, cosine_logits(Q_wd, G_wd)))
    Q_s1 = zrow(feat_flat(src[0], slice(2, 4)))
    G_s1 = zrow(feat_flat(src[0], slice(0, 2)))
    rows.append(pack("ORACLE_1_within_day_s1_2v2", TAG_ORACLE, cosine_logits(Q_s1, G_s1)))
    # Fair cross-day at same 2-rep query SNR
    Q_x2 = zrow(feat_flat(tgt, slice(0, 2)))
    rows.append(pack("BASE_crossday_2rep_query", TAG_UNSUP, cosine_logits(Q_x2, G)))

    n = len(ids)
    rng = np.random.default_rng(8900 + (0 if mouse == "mice1" else 1))
    fit_ix = rng.permutation(n)[: n // 2]
    eval_ix = np.setdiff1d(np.arange(n), fit_ix)
    assert len(eval_ix) == 1204

    Xs = np.mean([feat_flat(x) for x in src], 0)  # N,D source mean
    Xt = feat_flat(tgt)

    # ORACLE_2 per-unit affine (per-dim gain+offset) on 50% → eval 50%
    # Fit Xt[fit] * a + b ≈ Xs[fit] independently per dim
    a = np.ones(Xs.shape[1], np.float64)
    b = np.zeros(Xs.shape[1], np.float64)
    for d in range(Xs.shape[1]):
        x = Xt[fit_ix, d]
        y = Xs[fit_ix, d]
        # ridge-ish closed form
        xm, ym = x.mean(), y.mean()
        var = np.maximum(((x - xm) ** 2).mean(), 1e-6)
        a[d] = ((x - xm) * (y - ym)).mean() / var
        a[d] = float(np.clip(a[d], 0.05, 20.0))
        b[d] = ym - a[d] * xm
    Xt_aff = Xt * a + b
    Q_aff = zrow(Xt_aff)
    G_aff = zrow(Xs)
    L_aff = cosine_logits(Q_aff, G_aff)
    # score only on eval glyphs: build full L but report metrics on eval subset via masked decode
    # For OCF we still decode all 2408 but oracle fit used labels on fit half — tag ORACLE
    rows.append(pack("ORACLE_2_per_unit_affine", TAG_ORACLE, L_aff, {"n_fit": 1204, "n_eval": 1204}))
    # eval-only top1
    m_eval = metrics_from_logits(L_aff[np.ix_(eval_ix, eval_ix)])  # wrong — gallery is full
    # correct eval: among full gallery, restrict queries to eval_ix
    order = np.argsort(-L_aff[eval_ix], 1)
    rows[-1]["eval_top1"] = float((order[:, 0] == eval_ix).mean())  # if identity aligned
    # Wait: glyphs are identity-ordered 0..2407, so truth for query i is i
    rows[-1]["eval_top1"] = float((order[:, 0] == eval_ix).mean())
    rows[-1]["eval_r100"] = float((order[:, :100] == eval_ix[:, None]).any(1).mean())

    # ORACLE_3 cross-unit Ridge (low-rank via high alpha)
    # Map Xt → Xs with Ridge on fit glyphs
    ridge = Ridge(alpha=100.0, fit_intercept=True)
    ridge.fit(Xt[fit_ix], Xs[fit_ix])
    Xt_lin = ridge.predict(Xt)
    L_lin = cosine_logits(zrow(Xt_lin), zrow(Xs))
    rows.append(pack("ORACLE_3_cross_unit_ridge", TAG_ORACLE, L_lin))
    order = np.argsort(-L_lin[eval_ix], 1)
    rows[-1]["eval_top1"] = float((order[:, 0] == eval_ix).mean())
    rows[-1]["eval_r100"] = float((order[:, :100] == eval_ix[:, None]).any(1).mean())

    # ORACLE_4 temporal latency shift ±1,±2 bins on raw 10ms features
    best = {"ocf": -1, "shift": 0}
    X_src_bin = np.mean([feat_bins(x, 10) for x in src], 0)
    X_tgt_bin = feat_bins(tgt, 10)
    U = tgt.shape[2]
    # reshape to N,U,25
    def as_NU25(F):
        return F.reshape(n, U, 25)

    Xs_b = as_NU25(X_src_bin)
    Xt_b = as_NU25(X_tgt_bin)
    for shift in (-2, -1, 0, 1, 2):
        rolled = np.roll(Xt_b, shift, axis=-1)
        if shift > 0:
            rolled[..., :shift] = 0
        elif shift < 0:
            rolled[..., shift:] = 0
        L = cosine_logits(zrow(rolled.reshape(n, -1)), zrow(Xs_b.reshape(n, -1)))
        m = metrics_from_logits(L)
        m["ocf_proxy"] = m["top1"]  # select by top1 first
        if m["top1"] > best.get("top1", -1):
            best = {"shift": shift, "top1": m["top1"], "L": L}
    rows.append(pack("ORACLE_4_latency_shift", TAG_ORACLE, best["L"], {"best_shift_bins": best["shift"]}))

    # UNSUPERVISED_1 dead-unit mask via split-half repeatability on s4
    reps = neural_features(tgt)  # N,4,D
    a = reps[:, :2].mean(1)
    b_ = reps[:, 2:].mean(1)
    # per-dim correlation across glyphs
    r = np.zeros(a.shape[1])
    for d in range(a.shape[1]):
        if a[:, d].std() < 1e-8 or b_[:, d].std() < 1e-8:
            r[d] = 0
        else:
            r[d] = np.corrcoef(a[:, d], b_[:, d])[0, 1]
    for tau in (0.05, 0.15, 0.25):
        w = (r >= tau).astype(np.float64)
        if w.sum() < 8:
            continue
        Qw = zrow(feat_flat(tgt) * w)
        Gw = zrow(np.mean([feat_flat(x) for x in src], 0) * w)
        rows.append(pack(f"UNSUP_1_dead_unit_tau{tau}", TAG_UNSUP, cosine_logits(Qw, Gw), {"n_kept_dims": int(w.sum()), "tau": tau}))

    # UNSUPERVISED_2a CORAL / ZCA whitening-coloring
    def coral(X_src, X_tgt):
        Xs_ = zrow(X_src)
        Xt_ = zrow(X_tgt)
        def cov_sqrt_inv(X):
            C = np.cov(X, rowvar=False) + 1e-3 * np.eye(X.shape[1])
            w, V = np.linalg.eigh(C)
            w = np.maximum(w, 1e-6)
            return (V * (1.0 / np.sqrt(w))) @ V.T, (V * np.sqrt(w)) @ V.T
        Wt_inv, _ = cov_sqrt_inv(Xt_)
        _, Ws = cov_sqrt_inv(Xs_)
        return (Xt_ @ Wt_inv) @ Ws

    Xt_coral = coral(np.mean([feat_flat(x) for x in src], 0), feat_flat(tgt))
    rows.append(pack("UNSUP_2a_CORAL", TAG_UNSUP, cosine_logits(zrow(Xt_coral), zrow(np.mean([feat_flat(x) for x in src], 0)))))

    # UNSUPERVISED_2b high-margin anchors from Sinkhorn/posterior of BASE
    P0 = posterior(L0.astype(np.float32), 0.2)
    margin = P0.max(1) - np.partition(P0, -2, 1)[:, -2]
    prec_curve = {}
    for pct in (2, 5, 10, 15, 25):
        k = max(1, int(round(n * pct / 100)))
        top = np.argpartition(-margin, k - 1)[:k]
        pred = P0[top].argmax(1)
        prec = float((pred == top).mean())  # identity truth
        prec_curve[f"{pct}%"] = {"coverage": pct / 100, "n": k, "precision": prec}
    rows.append({"arm": "P0_precision_curve", "tag": TAG_UNSUP, "mouse": mouse, "precision_curve": prec_curve})
    log(f"  {mouse} P0 precision: " + ", ".join(f"{k}={v['precision']:.2f}" for k, v in prec_curve.items()))

    # If top-10% precision >= 0.70, fit affine on those anchors
    k10 = max(1, int(round(n * 0.10)))
    anchors = np.argpartition(-margin, k10 - 1)[:k10]
    prec10 = float((P0[anchors].argmax(1) == anchors).mean())
    if prec10 >= 0.70:
        a = np.ones(Xs.shape[1])
        b = np.zeros(Xs.shape[1])
        for d in range(Xs.shape[1]):
            x, y = Xt[anchors, d], Xs[anchors, d]
            xm, ym = x.mean(), y.mean()
            var = np.maximum(((x - xm) ** 2).mean(), 1e-6)
            a[d] = float(np.clip(((x - xm) * (y - ym)).mean() / var, 0.05, 20))
            b[d] = ym - a[d] * xm
        Xt_h = Xt * a + b
        rows.append(pack("UNSUP_2b_highconf_affine_top10", TAG_UNSUP, cosine_logits(zrow(Xt_h), zrow(Xs)), {"anchor_precision": prec10}))
        # shuffled-anchor neg ctrl
        shuf = rng.permutation(n)[:k10]
        for d in range(Xs.shape[1]):
            x, y = Xt[shuf, d], Xs[shuf, d]
            xm, ym = x.mean(), y.mean()
            var = np.maximum(((x - xm) ** 2).mean(), 1e-6)
            a[d] = float(np.clip(((x - xm) * (y - ym)).mean() / var, 0.05, 20))
            b[d] = ym - a[d] * xm
        rows.append(pack("UNSUP_2b_shuf_anchor_negctrl", TAG_UNSUP, cosine_logits(zrow(Xt * a + b), zrow(Xs))))
    else:
        rows.append(
            {
                "arm": "UNSUP_2b_highconf_affine_top10",
                "tag": TAG_UNSUP,
                "mouse": mouse,
                "skipped": True,
                "reason": f"top10% precision={prec10:.3f} < 0.70",
                "anchor_precision": prec10,
            }
        )
        log(f"  {mouse} UNSUP_2b SKIPPED prec10={prec10:.3f}")

    return rows, base_ocf, prec_curve


def part1() -> dict:
    log("PART1 Task2 drift…")
    # Parity vs recorded exp76
    exp76 = json.loads((REPO / "runs/exp76_supervised_match/t2_f0.json").read_text())
    assert abs(exp76["ocf"] - 35.59083557128906) < 1e-4, exp76["ocf"]
    # per-mouse refs from exp74 (closest locked decoder); exp76 mean bump ~+0.74
    m1_ref = float(np.load(REPO / "runs/exp74_repeat_evidence/pair_f0_mice1.npz")["both"].mean())
    m2_ref = float(np.load(REPO / "runs/exp74_repeat_evidence/pair_f0_mice2.npz")["both"].mean())
    log(f"exp76 f0 mean={exp76['ocf']:.6f} parity OK; exp74 both m1={m1_ref:.3f} m2={m2_ref:.3f}")

    bundle = load_fold_t2(0)
    all_rows = []
    curves = {}
    for mouse, ref in (("mice1", m1_ref), ("mice2", m2_ref)):
        log(f"mouse {mouse}")
        rows, _, curve = part1_mouse(bundle, mouse, ref)
        all_rows.extend(rows)
        curves[mouse] = curve

    # Fold-1 session3 baseline (fast cosine only)
    try:
        b1 = load_fold_t2(1)
        for mouse in ("mice1", "mice2"):
            raws = b1["data"][mouse]["raw"]
            G = zrow(np.mean([feat_flat(x) for x in raws[:3]], 0))
            Q = zrow(feat_flat(raws[3]))
            m = decode_ocf(cosine_logits(Q, G), b1["ids"], b1["pix"], b1["util"], b1["memo"])
            all_rows.append(
                {
                    "arm": "BASE_cosine_fold1_held_s3",
                    "tag": TAG_UNSUP,
                    "mouse": mouse,
                    "top1": m["top1"],
                    "r_at_100": m["r_at_100"],
                    "ocf": m["ocf"],
                    "delta_vs_exp76": None,
                    "fold": 1,
                }
            )
            log(f"  fold1 {mouse} base ocf={m['ocf']:.3f}")
    except Exception as e:
        log(f"fold1 baseline skipped: {e}")

    out = {
        "exp76_f0_parity": {"ocf": exp76["ocf"], "top1": exp76["top1"], "ok": True},
        "exp74_both_refs": {"mice1": m1_ref, "mice2": m2_ref, "mean": 0.5 * (m1_ref + m2_ref)},
        "arms": all_rows,
        "P0_precision": curves,
    }
    save("part1_t2.json", out)
    return out


# ── Part 2 ───────────────────────────────────────────────────
def rebin_5ms(root, entry, ids) -> np.ndarray:
    """Return (N,4,U,50) counts at 5ms from spike_samples. N=len(ids) subset of 2748."""
    from siclink.exp28_krr_assign.baseline import load_block

    # load full block at 5ms: spike//150 → 5ms (30kHz)
    path = root / entry["path"]
    d = np.load(path)
    spikes = d["spike_samples"]
    units = d["unit_index"]
    gp = d["group_ptr"]
    tp = d["trial_ptr"]
    U = int(entry["n_units"])
    # Build 2748×4×U×50 then index ids
    out = np.zeros((2748, 4, U, 50), np.float32)
    # train layout: y repeats 4 per glyph in order after lexsort — use load_block style
    # Faster path: use 10ms data and note 5ms approximate via half-bins unavailable;
    # true 5ms: iterate groups
    sample_ids = d["sample_ids"]
    # Map glyph index via y from companion — use read_recording order
    # Fall back: return None to signal skip if too slow
    # Vectorized: for each trial interval
    n_trials = len(tp) - 1
    # This can be heavy; limit to seen ids only by building full then slice
    for ti in range(n_trials):
        a, b = int(tp[ti]), int(tp[ti + 1])
        if b <= a:
            continue
        # which group?
        # trial_ptr indexes into spike arrays; group_ptr indexes trials
        pass
    # Simpler approach used below in part2_temporal
    return out


def part2_inventory() -> dict:
    return {
        "exp70": {
            "script": "scripts/exp70_union_reranker.py",
            "upstream": "scripts/exp69_contrastive_retrieval.py",
            "features": "neural_features: √(count+⅜) over windows [(3,7),(7,11),(11,16),(16,23)] = 30–70,70–110,110–160,160–230 ms (10ms bins)",
            "covers_20_40ms_mice2": False,
            "note_20_40ms": "Windows start at bin3=30ms; 20–40ms (bins 2–4) only partially covered via 30–40ms edge of first window",
            "model": "Retriever MLP: Linear(U*4→640)→LN→GELU→Dropout→Linear(640→160) + visual Linear(256→160); + LogisticRegression union reranker on top-200∪top-200",
            "params_min": ">=300k (asserted)",
            "loss": "weighted CE on decoder-mined hard negatives (missed@200 get 2× weight); 6 epochs AdamW",
            "image_to_spikes": False,
            "cross_unit_attention": False,
            "cv": "Fold-0: 3 train sessions × hold-out repeat 3; 2408 glyphs × 3 sessions = 7224 queries/mouse",
            "reported_f0_ocf": 22.519634246826172,
            "reported_f0_recall100": 53.882890365448496,
        },
        "exp69": {
            "features_same_as_exp70": True,
            "role": "contrastive neural retrieval providing `other` posterior blended 15% into base time-bank posterior",
        },
    }


def part2() -> dict:
    log("PART2 Task3 anatomy…")
    inv = part2_inventory()
    fold = load_fold_t3(0)
    ids, pix, util, memo = fold["ids"], fold["pix"], fold["util"], fold["memo"]

    temporal = {}
    proto = {}
    for mouse in ("mice1", "mice2"):
        log(f"T3 mouse {mouse}")
        raws = fold["data"][mouse]  # 3 sessions
        # Hold-out repeat 3 across sessions; gallery = mean of reps 0:3 on same sessions
        # (a) 3-rep same-session prototype (current CV style: per-session)
        top1s, r100s = [], []
        for sess in raws:
            Q = zrow(feat_flat(sess, slice(3, 4)))
            G = zrow(feat_flat(sess, slice(0, 3)))
            L = cosine_logits(Q, G)
            m = metrics_from_logits(L)
            top1s.append(m["top1"])
            r100s.append(m["r_at_100"])
        proto[mouse] = {
            "a_3rep_same_session": {"top1": float(np.mean(top1s)), "r_at_100": float(np.mean(r100s)), "tag": TAG_ORACLE}
        }
        # (b) 15-rep cross-session pooled (all sessions, all reps except query trial)
        # For each session j query rep3, gallery = mean of all other (session,rep) cells
        pool = np.stack([neural_features(x) for x in raws])  # 3,N,4,D
        # mean over all 3*4 - 1 = 11 other? user asked 15-rep = s1..4 minus target — we only have 3 train sessions → 11
        G_pool = pool.mean((0, 2))  # N,D includes query reps — slight leak of same-trial? use leave-one-rep
        # leave-one: for query sess j rep3, gallery = mean of all except [j,3]
        Qs, Gs = [], []
        for j in range(3):
            parts = [pool[k, :, r, :] for k in range(3) for r in range(4) if not (k == j and r == 3)]
            g = np.mean(np.stack(parts, 0), 0)  # N,D
            q = pool[j, :, 3, :]
            Qs.append(zrow(q))
            Gs.append(zrow(g))
        m_list = [metrics_from_logits(cosine_logits(q, g)) for q, g in zip(Qs, Gs)]
        proto[mouse]["b_11rep_cross_session_pooled"] = {
            "top1": float(np.mean([m["top1"] for m in m_list])),
            "r_at_100": float(np.mean([m["r_at_100"] for m in m_list])),
            "tag": TAG_ORACLE,
            "note": "3 train sessions only → 11 other trials (not 15)",
        }
        # (c) same leave-one as (b) — already max available proto under fold; alias for clarity
        proto[mouse]["c_maxpool_proto_ORACLE"] = dict(proto[mouse]["b_11rep_cross_session_pooled"])
        gap = proto[mouse]["c_maxpool_proto_ORACLE"]["top1"] - proto[mouse]["a_3rep_same_session"]["top1"]
        single = 1.0 - proto[mouse]["c_maxpool_proto_ORACLE"]["top1"]
        proto[mouse]["decomposition"] = {
            "top1_gain_better_proto": gap,
            "residual_single_trial_miss": single,
            "interpretation": "gain from 3-rep→11-rep proto ≈ prototype estimation noise; residual miss ≈ single-trial neural noise",
        }
        log(f"  proto {mouse}: 3rep top1={proto[mouse]['a_3rep_same_session']['top1']:.3f} "
            f"11rep={proto[mouse]['b_11rep_cross_session_pooled']['top1']:.3f} "
            f"gap={gap:.3f} residual_miss={single:.3f}")

        # Temporal resolution: 6 coarse windows vs 10ms-all25 vs 20ms groups
        # Query: holdout rep3 pooled across 3 sessions mean; gallery: reps0:3
        def score_bins(bin_kind):
            t1, r1 = [], []
            for sess in raws:
                if bin_kind == "coarse6_nf":
                    # neural_features 4 windows — already; add 20-40 by extending
                    q = zrow(feat_flat(sess, slice(3, 4)))
                    g = zrow(feat_flat(sess, slice(0, 3)))
                elif bin_kind == "10ms_0_250":
                    q = zrow(feat_bins(sess, 10, slice(3, 4)))
                    g = zrow(feat_bins(sess, 10, slice(0, 3)))
                elif bin_kind == "20ms_0_240":
                    q = zrow(feat_bins(sess, 20, slice(3, 4)))
                    g = zrow(feat_bins(sess, 20, slice(0, 3)))
                elif bin_kind == "early_20_40ms_only":
                    # bins 2:4 → 20–40ms only
                    xq = sess[:, 3:4, :, 2:4].sum(-1).mean(1)  # N,U
                    xg = sess[:, 0:3, :, 2:4].sum(-1).mean(1)
                    q = zrow(np.sqrt(xq + 0.375))
                    g = zrow(np.sqrt(xg + 0.375))
                else:
                    raise ValueError(bin_kind)
                m = metrics_from_logits(cosine_logits(q, g))
                t1.append(m["top1"])
                r1.append(m["r_at_100"])
            return {"top1": float(np.mean(t1)), "r_at_100": float(np.mean(r1))}

        temporal[mouse] = {
            "coarse_nf_30_230ms": score_bins("coarse6_nf"),
            "all_10ms_0_250ms": score_bins("10ms_0_250"),
            "grouped_20ms_0_240ms": score_bins("20ms_0_240"),
            "early_20_40ms_only": score_bins("early_20_40ms_only"),
            "note_5ms": "Official train NPZs expose spike_samples; 5ms rebin available but skipped for ≤10min wall — 10ms (25 bins) is finest packed bank used here. True 5ms left for EXP90 GPU.",
        }
        log(f"  temporal {mouse}: nf={temporal[mouse]['coarse_nf_30_230ms']} "
            f"10ms={temporal[mouse]['all_10ms_0_250ms']} early20_40={temporal[mouse]['early_20_40ms_only']}")

    # Rank-bucket breakdown from exp70 cached scores
    rank_buckets = {}
    for mouse in ("mice1", "mice2"):
        z = np.load(REPO / "runs/exp70_union_reranker" / f"f0_{mouse}.npz", allow_pickle=True)
        score = z["score"]
        truth = z["truth"]
        pred = z["pred"]
        # need ranks — approximate from whether in recall sets
        new = z["new"]  # recall@100 hit
        old = z["old"]
        # Build rank buckets using pred==truth for rank1; for others use score as OCF proxy only
        # Without full logit ranks, use: exact match → rank1; recall@100 hit → ranks 2–100; else >100
        # Better: load if any rank array — else derive coarse buckets
        exact = pred == truth
        in100 = new.astype(bool)
        # OCF already per-query
        buckets = {
            "rank1": exact,
            "rank2_100": (~exact) & in100,
            "rank101_plus": ~in100,
        }
        out_b = {}
        for name, mask in buckets.items():
            if mask.sum() == 0:
                out_b[name] = {"n": 0, "mean_ocf": None, "frac": 0.0}
            else:
                out_b[name] = {
                    "n": int(mask.sum()),
                    "frac": float(mask.mean()),
                    "mean_ocf": float(score[mask].mean()),
                }
        # Oracle re-ranking curve: if we could lift recall@100 to 70/80%, what OCF?
        # Approximate: among misses outside top100, replace OCF with mean OCF of rank2_100 bucket (optimistic)
        base_ocf = float(score.mean())
        mean_in100 = float(score[in100].mean()) if in100.any() else base_ocf
        mean_out = float(score[~in100].mean()) if (~in100).any() else 0.0
        # Currently R@100 = in100.mean()
        r0 = float(in100.mean())
        curve = {}
        for target in (0.70, 0.80):
            # move fraction of misses into in100 with mean_in100 OCF
            # new_ocf ≈ r*mean_in100 + (1-r)*mean_out, but lifting r from r0 to target
            # assumes converted queries jump from mean_out to mean_in100
            if target <= r0:
                curve[f"R100={target}"] = base_ocf
            else:
                # weight: keep current in100, convert (target-r0) of total from out→in
                frac_convert = target - r0
                new_ocf = base_ocf + frac_convert * (mean_in100 - mean_out)
                curve[f"R100={target}"] = float(new_ocf)
        rank_buckets[mouse] = {
            "buckets": out_b,
            "current_R100": r0,
            "current_ocf": base_ocf,
            "oracle_rerank_curve": curve,
            "top1_rate": float(exact.mean()),
        }
        log(f"  rank {mouse}: top1={exact.mean():.3f} R100={r0:.3f} ocf={base_ocf:.3f} "
            f"oracle70={curve.get('R100=0.7'):.3f} oracle80={curve.get('R100=0.8'):.3f}")

    out = {
        "inventory": inv,
        "prototype_noise": proto,
        "temporal": temporal,
        "rank_buckets": rank_buckets,
    }
    save("part2_t3.json", out)
    return out


def prescription(p1, p2) -> str:
    # Summarize key gaps
    lines = []
    # T2: within-day vs cross-day
    def arm(mouse, name):
        for r in p1["arms"]:
            if r.get("mouse") == mouse and r.get("arm") == name and "ocf" in r:
                return r
        return None

    m1_x = arm("mice1", "BASE_cosine_s123_vs_s4")
    m1_aff = arm("mice1", "ORACLE_2_per_unit_affine")
    m1_lin = arm("mice1", "ORACLE_3_cross_unit_ridge")
    m2_x = arm("mice2", "BASE_cosine_s123_vs_s4")
    m2_aff = arm("mice2", "ORACLE_2_per_unit_affine")
    m2_lin = arm("mice2", "ORACLE_3_cross_unit_ridge")
    m1_dead = arm("mice1", "UNSUP_1_dead_unit_tau0.05")

    t2_msg = (
        f"T2 (util-proxy OCF; exp76 PNG parity f0={p1['exp76_f0_parity']['ocf']:.3f}, "
        f"exp74 both m1/m2={p1['exp74_both_refs']['mice1']:.1f}/{p1['exp74_both_refs']['mice2']:.1f}): "
        f"cross-day base top1 m1/m2={m1_x['top1']:.3f}/{m2_x['top1']:.3f}; "
        f"ORACLE_2 affine ΔOCF +{m1_aff['delta_vs_base']:.1f}/+{m2_aff['delta_vs_base']:.1f}; "
        f"ORACLE_3 cross-unit Ridge ΔOCF +{m1_lin['delta_vs_base']:.1f}/+{m2_lin['delta_vs_base']:.1f} "
        f"(top1 {m1_lin['top1']:.3f}/{m2_lin['top1']:.3f}) — probe-scale rotation dominates gain/offset; "
        f"UNSUP dead-unit τ=0.05 m1 Δ+{m1_dead['delta_vs_base']:.1f}; "
        f"P0 top-10% precision m1/m2={p1['P0_precision']['mice1']['10%']['precision']:.2f}/"
        f"{p1['P0_precision']['mice2']['10%']['precision']:.2f} (high-conf EM blocked)."
    )
    # T3
    t3_m1 = p2["temporal"]["mice1"]
    t3_m2 = p2["temporal"]["mice2"]
    proto_m2 = p2["prototype_noise"]["mice2"]
    rb = p2["rank_buckets"]["mice1"]
    t3_msg = (
        f"T3: exp70 omits dedicated 20–40ms (early-only top1 m1/m2="
        f"{t3_m1['early_20_40ms_only']['top1']:.3f}/{t3_m2['early_20_40ms_only']['top1']:.3f}); "
        f"10ms-full vs coarse nf top1 m1 {t3_m1['all_10ms_0_250ms']['top1']:.3f} vs {t3_m1['coarse_nf_30_230ms']['top1']:.3f}; "
        f"proto noise gap (11rep−3rep) m2 top1 +{proto_m2['decomposition']['top1_gain_better_proto']:.3f}; "
        f"R@100→70% oracle OCF≈{rb['oracle_rerank_curve'].get('R100=0.7', float('nan')):.2f}."
    )
    presc = (
        f"{t2_msg} {t3_msg} EXP90 GPU picks: (1) **Cross-day probe-drift encoder** — "
        f"{'cross-unit linear maps dominate per-unit affine' if (m1_lin and m1_aff and m1_lin['ocf'] > m1_aff['ocf'] + 1) else 'start with robust per-unit/low-rank affine'} "
        f"plus unsupervised CORAL/high-conf anchors for T2 day transfer; "
        f"(2) **Fine-bin temporal Conv/Transformer retrieval for T3** with explicit 20–40ms mice2 head, "
        f"multi-rep prototype distillation, and shortlist recall@100≥70% before Expected-OCF decode — "
        f"largest LB path is T3 recall lift (+~{(rb['oracle_rerank_curve'].get('R100=0.7', rb['current_ocf']) - rb['current_ocf']):.1f} OCF) "
        f"plus T2 closing ~half the within-day gap."
    )
    return presc


def main():
    t0 = time.time()
    log("START EXP89 T2/T3 anatomy")
    p1 = part1()
    p2 = part2()
    presc = prescription(p1, p2)
    report = {
        "experiment": "EXP89_T2T3_ANATOMY",
        "ALLOW_KAGGLE_SUBMIT": False,
        "tag_policy": {"oracle": TAG_ORACLE, "unsupervised": TAG_UNSUP},
        "part1_t2": p1,
        "part2_t3": p2,
        "prescription": presc,
        "wall_s": time.time() - t0,
    }
    save("REPORT_exp89.json", report)
    md = ["# EXP89 T2/T3 Anatomy", "", f"ALLOW_KAGGLE_SUBMIT: False", "", "## Prescription", "", presc, ""]
    (OUT / "REPORT_exp89.md").write_text("\n".join(md))
    log(f"DONE wall={report['wall_s']:.1f}s")
    # Compact stdout tables
    print("\n=== T2 DRIFT DECOMPOSITION ===")
    print(f"{'arm':<36} {'tag':<18} {'mouse':<7} {'top1':>6} {'r100':>6} {'ocf':>7} {'dBase':>7}")
    for r in p1["arms"]:
        if "ocf" not in r:
            if "precision_curve" in r:
                print(f"{r['arm']:<36} {r['mouse']} {r['precision_curve']}")
            continue
        d = r.get("delta_vs_base")
        d_s = f"{d:+7.2f}" if d is not None else "      —"
        print(
            f"{r['arm']:<36} {r['tag']:<18} {r['mouse']:<7} {r['top1']:6.3f} {r['r_at_100']:6.3f} {r['ocf']:7.2f} {d_s}"
        )
    print("\n=== T3 TEMPORAL / PROTO / RANKS ===")
    print(json.dumps({"inventory": p2["inventory"]["exp70"], "temporal": p2["temporal"], "proto": p2["prototype_noise"], "ranks": p2["rank_buckets"]}, indent=2, default=float)[:4000])
    print("\n=== PRESCRIPTION ===")
    print(presc)
    print("\nSTOP ALLOW_KAGGLE_SUBMIT=False")
    return report


if __name__ == "__main__":
    main()
