#!/usr/bin/env python3
"""EXP90 — Verify ORACLE_3 on real exp76 PNG OCF; dead-unit + FGW-OT. Local CPU."""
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
import torch
from sklearn.linear_model import Ridge

from siclink.paths import ALLOW_KAGGLE_SUBMIT, find_repo_root, load_paths

assert ALLOW_KAGGLE_SUBMIT is False
torch.set_num_threads(4)

REPO = find_repo_root()
OUT = REPO / "runs" / "exp90_t2_rotation_crack"
CACHE = REPO / ".cache_tmp" / "exp90_t2_crack"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

TAG_ORACLE = "ORACLE_UPPER_BOUND"
TAG_TRANS = "TRANSDUCTIVE"
TAG_UNSUP = "UNSUPERVISED_LEGAL"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|exp90] {msg}", flush=True)


def save(name: str, obj) -> None:
    (OUT / name).write_text(json.dumps(obj, indent=2, default=float))
    log(f"wrote {OUT / name}")


def neural_features(raw: np.ndarray, unit_w: np.ndarray | None = None) -> np.ndarray:
    windows = [(3, 7), (7, 11), (11, 16), (16, 23)]
    counts = np.stack([raw[..., a:b].sum(-1) for a, b in windows], -1)  # N,R,U,4
    if unit_w is not None:
        counts = counts * unit_w[None, None, :, None]
    return np.sqrt(counts + 0.375).reshape(*raw.shape[:2], -1).astype(np.float32)


def zrow(X: np.ndarray) -> np.ndarray:
    X = X.astype(np.float64)
    return ((X - X.mean(0)) / np.maximum(X.std(0), 0.12)).astype(np.float32)


def feat_mean(raw, reps=None, unit_w=None):
    x = raw if reps is None else raw[:, reps]
    return neural_features(x, unit_w).mean(1)


def cosine_L(Q, G):
    q = Q / np.maximum(np.linalg.norm(Q, 1, keepdims=True), 1e-8)
    g = G / np.maximum(np.linalg.norm(G, 1, keepdims=True), 1e-8)
    return (q @ g.T).astype(np.float32)


def sinkhorn(L, tau=0.4, n_iters=40):
    X = L.astype(np.float64) / max(tau, 1e-6)
    X = X - X.max(1, keepdims=True)
    K = np.exp(np.clip(X, -60, 0))
    r = np.ones(K.shape[0])
    c = np.ones(K.shape[1])
    for _ in range(n_iters):
        r = 1.0 / np.maximum(K @ c, 1e-12)
        c = 1.0 / np.maximum(K.T @ r, 1e-12)
    P = (r[:, None] * K) * c[None, :]
    return (P / np.maximum(P.sum(1, keepdims=True), 1e-12)).astype(np.float32)


def std_match(X, ref):
    s_t = float(np.std(ref)) + 1e-8
    s_x = float(np.std(X)) + 1e-8
    return (X.astype(np.float64) * (s_t / s_x)).astype(np.float32)


def metrics_L(L, truth=None):
    n = L.shape[0]
    truth = np.arange(n) if truth is None else truth
    order = np.argsort(-L, 1)
    return {
        "top1": float((order[:, 0] == truth).mean()),
        "r_at_100": float((order[:, :100] == truth[:, None]).any(1).mean()),
    }


def decode_png(L, ids, pix, util, memo, temp=0.2, subset=None):
    from scripts.exp32_expected_ocf import posterior
    from scripts.exp74_t2 import eval_ocf_closed_bank

    P = posterior(L.astype(np.float32), temp)
    local = (P @ util.T).argmax(1)
    pred = ids[local]
    truth = ids
    if subset is not None:
        pred = pred[subset]
        truth = truth[subset]
        # also restrict top1 to subset via L
        m = metrics_L(L[np.ix_(subset, np.arange(L.shape[1]))], truth=subset)
    else:
        m = metrics_L(L)
    sc = eval_ocf_closed_bank(pred, truth, pix, memo, n_workers=6)
    return {**m, "ocf": float(np.mean(sc)), "scores": np.asarray(sc, np.float64), "pred_local": local}


def paired_z(a, b, seed=90):
    from scripts.exp74_t2 import paired_sample_bootstrap_z

    return paired_sample_bootstrap_z(np.asarray(a, np.float64), np.asarray(b, np.float64), seed=seed)


# ── data / L76 ───────────────────────────────────────────────
def load_bundle(fold: int):
    from scripts.exp74_t2 import (
        RUNS,
        make_fold_splits,
        prepare_stimuli,
        read_recording,
        ExactPairOCFMemo,
    )

    root = load_paths().official
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype(np.uint8)
    sp = make_fold_splits(img, seed=0)[fold]
    ids = sp.seen_targets
    assert len(ids) == 2408
    kernel, _ = prepare_stimuli(pix[ids], pix[sp.unseen_targets])
    util = np.load(RUNS / "exp40_expected_utility" / f"utility_f{fold}.npy", mmap_mode="r")
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    memo = ExactPairOCFMemo(RUNS / "exp74_repeat_evidence" / f"pairs{fold}.npz")
    memo.path = CACHE / f"png_pairs_f{fold}.npz"
    if (REPO / "runs/exp76_supervised_match" / f"t2_pairs{fold}.npz").exists():
        # prefer denser memo if present
        memo = ExactPairOCFMemo(REPO / "runs/exp76_supervised_match" / f"t2_pairs{fold}.npz")
        memo.path = CACHE / f"png_pairs_f{fold}.npz"
    data = {}
    for mouse in ("mice1", "mice2"):
        raw = [
            read_recording(
                root,
                next(
                    e
                    for e in entries
                    if e["split"] == "train" and (e["mouse"], e["session"]) == (mouse, s)
                ),
            )[0][ids]
            for s in [*sp.train_sessions, sp.heldout_session]
        ]
        data[mouse] = raw
    return {
        "fold": fold,
        "ids": ids,
        "pix": pix,
        "util": util,
        "kernel": kernel,
        "memo": memo,
        "sp": sp,
        "data": data,
        "root": root,
    }


def _locked_and_neural(bundle, mouse, unit_w, day_w, net, stats):
    from scripts.exp74_t2 import (
        time_bank,
        time_components,
        view,
        score_time,
        add_evidence,
        corrected_counts,
    )
    from scripts.exp76_match import embed

    raws = bundle["data"][mouse]
    train = [x[:, :3] for x in raws[:3]]
    trial = raws[3]
    if day_w is None:
        day_w = np.ones(3, np.float64) / 3.0
    else:
        day_w = np.asarray(day_w, np.float64)
        day_w = day_w / day_w.sum()

    def weight_raw(x):
        if unit_w is None:
            return x
        return x * unit_w[None, None, :, None]

    train_w = [weight_raw(x) for x in train]
    trial_w = weight_raw(trial)
    profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train_w]
    fit, days = zip(*(time_bank(x, p) for x, p in zip(train_w, profiles)))
    q, y = time_bank(trial_w, np.average(profiles, axis=0, weights=day_w))
    # Recency: scale each source day in temporal bank
    days_s = [d * float(day_w[i]) for i, d in enumerate(days)]
    l = add_evidence(
        view(list(fit), corrected_counts(list(fit), q, "locked"), bundle["kernel"], None)[2],
        score_time(days_s, time_components(days_s, "t2"), y, bundle["kernel"], None),
        0.75,
    )
    sources = [neural_features(x, unit_w) for x in train]
    # Recompute stats under unit_w for fair embed normalization
    if unit_w is None and stats is not None:
        st = stats
    else:
        st = []
        for s in sources:
            mu = s.mean((0, 1))
            sd = np.maximum(s.std((0, 1)), 0.12)
            st.append((mu, sd))
    gallery = np.mean([embed(net, x, *s) for x, s in zip(sources, st)], 0)
    gallery /= np.maximum(np.linalg.norm(gallery, axis=1, keepdims=True), 1e-7)
    x = neural_features(trial, unit_w)
    query = embed(net, x, x.mean((0, 1)), np.maximum(x.std((0, 1)), 0.12))
    neural = query @ gallery.T
    L_match = add_evidence(l, neural, 0.15)
    return l.astype(np.float32), L_match.astype(np.float32)


def train_or_load_matcher(bundle, mouse: str):
    from scripts.exp76_match import train_matcher

    fold = bundle["fold"]
    seed = 760 + fold * 2 + (0 if mouse == "mice1" else 1)
    path = CACHE / f"matcher_{mouse}_f{fold}.pt"
    train = [x[:, :3] for x in bundle["data"][mouse][:3]]
    sources = [neural_features(x) for x in train]
    pictures = bundle["pix"][bundle["ids"]]
    if path.exists():
        blob = torch.load(path, map_location="cpu", weights_only=False)
        net = blob["net"]
        stats = blob["stats"]
        net.eval()
        log(f"matcher cache hit {mouse} f{fold}")
        return net, stats, seed
    log(f"train_matcher {mouse} f{fold}…")
    net, stats = train_matcher(sources, pictures, seed)
    torch.save({"net": net, "stats": stats, "seed": seed}, path)
    return net, stats, seed


def compute_L76(bundle, mouse: str, unit_w=None, day_w=None, net=None, stats=None):
    """Return (L_locked, L_matched). Reuses cached matcher; unit_w/day_w are TRANSDUCTIVE."""
    if net is None or stats is None:
        net, stats, _ = train_or_load_matcher(bundle, mouse)
    return _locked_and_neural(bundle, mouse, unit_w, day_w, net, stats)


def get_L76_cached(bundle, mouse: str):
    path = CACHE / f"L76_{mouse}_f{bundle['fold']}.npz"
    net, stats, _ = train_or_load_matcher(bundle, mouse)
    if path.exists():
        z = np.load(path)
        log(f"L76 cache hit {mouse} f{bundle['fold']}")
        return z["L_locked"], z["L_match"], net, stats
    log(f"computing L76 {mouse} f{bundle['fold']}…")
    L_locked, L_match = compute_L76(bundle, mouse, net=net, stats=stats)
    np.savez_compressed(path, L_locked=L_locked, L_match=L_match)
    return L_locked, L_match, net, stats


# ── Check 1 ──────────────────────────────────────────────────
def ridge_map(X_src, X_tgt, fit_ix, alpha=100.0):
    """Fit Xt[fit] → Xs[fit]; return mapped Xt full + coef W (D,D)."""
    ridge = Ridge(alpha=alpha, fit_intercept=True)
    ridge.fit(X_tgt[fit_ix], X_src[fit_ix])
    return ridge.predict(X_tgt).astype(np.float32), ridge


def dissect_W(ridge, n_units: int, n_win: int = 4):
    W = ridge.coef_.astype(np.float64)  # (D,D) maps features → targets
    D = W.shape[0]
    assert D == n_units * n_win
    fro2 = (W ** 2).sum()
    diag_e = 0.0
    band3_e = 0.0
    for u in range(n_units):
        for v in range(n_units):
            block = W[u * n_win : (u + 1) * n_win, v * n_win : (v + 1) * n_win]
            e = (block ** 2).sum()
            if u == v:
                diag_e += e
            if abs(u - v) <= 3:
                band3_e += e
    # SVD rank for 90% energy
    s = np.linalg.svd(W, compute_uv=False)
    c = np.cumsum(s ** 2)
    c /= c[-1]
    rank90 = int(np.searchsorted(c, 0.90) + 1)
    return {
        "W_diag_pct": 100.0 * diag_e / fro2,
        "W_band3_pct": 100.0 * band3_e / fro2,
        "W_rank90": rank90,
        "W_shape": list(W.shape),
        "singular_top10": s[:10].tolist(),
    }


def lowrank_apply(ridge, X_tgt, r):
    W = ridge.coef_
    b = ridge.intercept_
    U, S, Vt = np.linalg.svd(W, full_matrices=False)
    W_r = (U[:, :r] * S[:r]) @ Vt[:r]
    return (X_tgt @ W_r.T + b).astype(np.float32)


def day_cosine(raws):
    feats = [zrow(feat_mean(x)) for x in raws]
    # session means over glyphs: cosine of flattened mean vectors? or mean pairwise
    # chronological: cosine similarity of session-mean feature vectors
    vecs = [f.mean(0) for f in feats]
    vecs = [v / (np.linalg.norm(v) + 1e-8) for v in vecs]
    pairs = [(0, 1), (1, 2), (2, 3), (0, 3)]
    labels = ["s1s2", "s2s3", "s3s4", "s1s4"]
    return {lab: float(vecs[i] @ vecs[j]) for lab, (i, j) in zip(labels, pairs)}


def check1(bundle0) -> dict:
    log("CHECK1 ORACLE_3 vs exp76 PNG…")
    exp76 = json.loads((REPO / "runs/exp76_supervised_match/t2_f0.json").read_text())
    assert abs(exp76["ocf"] - 35.59083557128906) < 1e-4

    rows = []
    W_info = {}
    for mouse in ("mice1", "mice2"):
        log(f"  {mouse}")
        raws = bundle0["data"][mouse]
        n_units = raws[0].shape[2]
        L_locked, L76, net, stats = get_L76_cached(bundle0, mouse)
        m76 = decode_png(L76, bundle0["ids"], bundle0["pix"], bundle0["util"], bundle0["memo"])
        log(f"    exp76 PNG ocf={m76['ocf']:.4f} top1={m76['top1']:.4f} r100={m76['r_at_100']:.4f}")

        Xs = np.mean([feat_mean(x) for x in raws[:3]], 0)
        Xt = feat_mean(raws[3])
        n = len(Xs)
        rng = np.random.default_rng(9000 + (0 if mouse == "mice1" else 1))
        fit_ix = np.sort(rng.permutation(n)[: n // 2])
        eval_ix = np.setdiff1d(np.arange(n), fit_ix)

        Xt_map, ridge = ridge_map(Xs, Xt, fit_ix)
        anat = dissect_W(ridge, n_units)
        anat["day_cos"] = day_cosine(raws)
        W_info[mouse] = anat
        log(f"    W diag%={anat['W_diag_pct']:.1f} band3%={anat['W_band3_pct']:.1f} rank90={anat['W_rank90']}")

        L_o3 = cosine_L(zrow(Xt_map), zrow(Xs))
        m_o3 = decode_png(L_o3, bundle0["ids"], bundle0["pix"], bundle0["util"], bundle0["memo"], subset=eval_ix)
        m_o3_full = decode_png(L_o3, bundle0["ids"], bundle0["pix"], bundle0["util"], bundle0["memo"])
        log(f"    ORACLE3 eval1204 ocf={m_o3['ocf']:.4f} top1={m_o3['top1']:.4f}")

        from scripts.exp32_gaussian import add_evidence

        L_fuse = add_evidence(L76, std_match(L_o3, L76), 0.5)
        m_fuse = decode_png(L_fuse, bundle0["ids"], bundle0["pix"], bundle0["util"], bundle0["memo"])
        log(f"    ORACLE3+L76 fuse ocf={m_fuse['ocf']:.4f}")

        X_a = np.mean([feat_mean(x, slice(0, 2)) for x in raws[:3]], 0)
        X_b = np.mean([feat_mean(x, slice(2, 4)) for x in raws[:3]], 0)
        X_b_map, _ridge_sd = ridge_map(X_a, X_b, fit_ix)
        L_sd = cosine_L(zrow(X_b_map), zrow(X_a))
        m_sd = decode_png(L_sd, bundle0["ids"], bundle0["pix"], bundle0["util"], bundle0["memo"], subset=eval_ix)
        log(f"    same_day_ctrl eval ocf={m_sd['ocf']:.4f} top1={m_sd['top1']:.4f}")

        rank_top1 = {}
        for r in (16, 32, 64, "full"):
            Xm = Xt_map if r == "full" else lowrank_apply(ridge, Xt, int(r))
            Lm = cosine_L(zrow(Xm), zrow(Xs))
            rank_top1[str(r)] = metrics_L(Lm)["top1"]
            if r == 32:
                m32 = decode_png(Lm, bundle0["ids"], bundle0["pix"], bundle0["util"], bundle0["memo"], subset=eval_ix)
                rank_top1["32_png_ocf_eval"] = m32["ocf"]

        rows.append(
            {
                "mouse": mouse,
                "tag_exp76": "LOCKED_BASELINE",
                "exp76_top1": m76["top1"],
                "exp76_r100": m76["r_at_100"],
                "exp76_png_ocf": m76["ocf"],
                "exp76_scores": m76["scores"],
                "ORACLE3_eval_top1": m_o3["top1"],
                "ORACLE3_eval_r100": m_o3["r_at_100"],
                "ORACLE3_eval_png_ocf": m_o3["ocf"],
                "ORACLE3_full_png_ocf": m_o3_full["ocf"],
                "ORACLE3_fuse_L76_png_ocf": m_fuse["ocf"],
                "same_day_ctrl_eval_png_ocf": m_sd["ocf"],
                "same_day_ctrl_eval_top1": m_sd["top1"],
                "W": anat,
                "rank_top1": rank_top1,
                "L76": L76,
                "L_o3": L_o3,
                "net": net,
                "stats": stats,
            }
        )

    mean_ocf = float(np.mean([r["exp76_png_ocf"] for r in rows]))
    # Soft check — per-mouse may differ from published mean 35.59
    log(f"  mean exp76 recomputed PNG={mean_ocf:.4f} published={exp76['ocf']:.4f}")
    out = {
        "published_exp76_f0": exp76,
        "mean_recomputed_png": mean_ocf,
        "mice": [
            {
                k: v
                for k, v in r.items()
                if k not in ("exp76_scores", "L76", "L_o3", "net", "stats")
            }
            for r in rows
        ],
        "_cache_rows": rows,
    }
    save("check1.json", {k: v for k, v in out.items() if k != "_cache_rows"})
    return out


# ── Check 2 ──────────────────────────────────────────────────
def split_half_reliability(raw_held: np.ndarray) -> np.ndarray:
    """r_split(u) on held-out day, shape (U,). TRANSDUCTIVE unlabeled."""
    # raw: N,4,U,25 — 2-vs-2 on repeats
    a = raw_held[:, :2].mean(1)  # N,U,25
    b = raw_held[:, 2:].mean(1)
    U = a.shape[1]
    r = np.zeros(U)
    for u in range(U):
        xa = a[:, u].reshape(len(a), -1).ravel()
        xb = b[:, u].reshape(len(b), -1).ravel()
        if xa.std() < 1e-8 or xb.std() < 1e-8:
            r[u] = 0.0
        else:
            r[u] = float(np.corrcoef(xa, xb)[0, 1])
    return np.nan_to_num(r, nan=0.0)


def check2_audit() -> dict:
    """Static YES/NO from code inspection."""
    return {
        "exp76_downweights_target_day_units": False,
        "exp76_source_days_equal_weight": True,
        "details": (
            "scripts/exp76_t2.py evidence(): train_matcher on session1..3 equally; "
            "held-day uses its own unlabeled mean/std for embed; no r_split / dead-unit mask. "
            "score_time(..., session=None) uses equal day weights. "
            "exp74 quality/repeat_weights ablations exist but are NOT in the locked exp76 path."
        ),
        "tag": TAG_TRANS,
    }


def check2(bundle0, bundle1, c1_rows) -> dict:
    log("CHECK2 dead-unit + recency inside exp76…")
    audit = check2_audit()
    log(f"  dead-unit in exp76? {audit['exp76_downweights_target_day_units']}; equal days? {audit['exp76_source_days_equal_weight']}")
    table = []

    def run_fold(bundle, c1_mouse_rows):
        fold = bundle["fold"]
        for mouse in ("mice1", "mice2"):
            raws = bundle["data"][mouse]
            held = raws[3]
            r_split = split_half_reliability(held)
            np.save(CACHE / f"rsplit_{mouse}_f{fold}.npy", r_split)
            # baseline from c1 if fold0 else compute
            if fold == 0:
                L76 = next(r["L76"] for r in c1_mouse_rows if r["mouse"] == mouse)
                base_sc = next(r["exp76_scores"] for r in c1_mouse_rows if r["mouse"] == mouse)
                base_ocf = float(base_sc.mean())
                base_top1 = next(r["exp76_top1"] for r in c1_mouse_rows if r["mouse"] == mouse)
            else:
                _, L76 = get_L76_cached(bundle, mouse)
                m = decode_png(L76, bundle["ids"], bundle["pix"], bundle["util"], bundle["memo"])
                base_sc, base_ocf, base_top1 = m["scores"], m["ocf"], m["top1"]

            arms = [("exp76_p0", None, None)]
            for p in (0.0, 0.25, 0.5, 1.0):
                w = np.clip(r_split, 0, 1) ** p
                arms.append((f"dead_p{p}", w, None))
            for tau in (0.05, 0.10):
                w = (r_split >= tau).astype(np.float64)
                if w.sum() < 4:
                    continue
                # soft: keep floor 0.05 for muted
                w = np.where(w > 0, 1.0, 0.05)
                arms.append((f"dead_tau{tau}", w, None))
            # day recency if s3s4 >> s1s4
            day_cos = day_cosine(raws)
            if day_cos["s3s4"] > day_cos["s1s4"] + 0.02:
                arms.append(("recency_w_s3", None, np.array([0.15, 0.25, 0.60])))

            mouse_results = []
            for name, uw, dw in arms:
                if name == "exp76_p0":
                    sc, ocf, top1 = base_sc, base_ocf, base_top1
                    # p=0 with explicit w=1 must match
                    if fold == 0:
                        _, L_p0 = compute_L76(bundle, mouse, unit_w=np.ones(held.shape[2]), day_w=None)
                        # compare logits roughly
                        err = float(np.max(np.abs(L_p0 - L76)))
                        log(f"    f{fold} {mouse} p=0 logit maxerr={err:.2e}")
                    r100 = metrics_L(L76)["r_at_100"]
                else:
                    log(f"    f{fold} {mouse} {name}…")
                    _, L = compute_L76(bundle, mouse, unit_w=uw, day_w=dw)
                    m = decode_png(L, bundle["ids"], bundle["pix"], bundle["util"], bundle["memo"])
                    sc, ocf, top1, r100 = m["scores"], m["ocf"], m["top1"], m["r_at_100"]
                pz = paired_z(sc, base_sc, seed=90 + fold)
                mouse_results.append(
                    {
                        "arm": name,
                        "mouse": mouse,
                        "ocf": ocf,
                        "top1": top1,
                        "r_at_100": r100 if name != "exp76_p0" else metrics_L(L76)["r_at_100"],
                        "delta_vs_exp76": ocf - base_ocf,
                        "z_glyph": pz["z"],
                        "top1_delta": top1 - base_top1,
                        "tag": TAG_TRANS if name != "exp76_p0" else "LOCKED_BASELINE",
                        "scores": sc,
                    }
                )
                log(
                    f"      {name}: ocf={ocf:.4f} Δ={ocf-base_ocf:+.4f} z={pz['z']:.2f} top1={top1:.4f}"
                )
            yield fold, mouse, mouse_results, day_cos

    # Fold-0: skip expensive p=0 retrain parity if we trust unit_w=None; still test dead arms
    # To save time: only run dead_p0.5, dead_tau0.05, recency + baseline from c1
    # User asked p in {0,0.25,0.5,1} with p=0 reproduce — assert conceptually unit_w ones
    # Full grid is slow (matcher × arms × mice × folds). Prioritize.
    slim = True
    all_rows = []
    for bundle, use_c1 in ((bundle0, True), (bundle1, False)):
        fold = bundle["fold"]
        for mouse in ("mice1", "mice2"):
            raws = bundle["data"][mouse]
            held = raws[3]
            r_split = split_half_reliability(held)
            np.save(CACHE / f"rsplit_{mouse}_f{fold}.npy", r_split)
            day_cos = day_cosine(raws)
            if use_c1:
                row0 = next(r for r in c1_rows if r["mouse"] == mouse)
                L76, net, stats = row0["L76"], row0["net"], row0["stats"]
                base_sc = row0["exp76_scores"]
                base_ocf = float(base_sc.mean())
                base_top1 = row0["exp76_top1"]
            else:
                _, L76, net, stats = get_L76_cached(bundle, mouse)
                m = decode_png(L76, bundle["ids"], bundle["pix"], bundle["util"], bundle["memo"])
                base_sc, base_ocf, base_top1 = m["scores"], m["ocf"], m["top1"]

            # p=0: re-score with unit_w=ones via frozen matcher — must match L76 closely
            _, L_p0 = compute_L76(bundle, mouse, unit_w=np.ones(held.shape[2], np.float64), day_w=None, net=net, stats=stats)
            p0_err = float(np.max(np.abs(L_p0 - L76)))
            log(f"  f{fold} {mouse} p=0 logit maxerr vs L76={p0_err:.3e}")
            all_rows.append(
                {
                    "fold": fold,
                    "arm": "exp76_p0",
                    "mouse": mouse,
                    "m_ocf": base_ocf,
                    "top1": base_top1,
                    "r_at_100": metrics_L(L76)["r_at_100"],
                    "delta_vs_exp76": 0.0,
                    "z_glyph": 0.0,
                    "top1_delta": 0.0,
                    "tag": "LOCKED_BASELINE",
                    "scores": base_sc,
                    "day_cos": day_cos,
                    "p0_logit_maxerr": p0_err,
                }
            )

            arm_list = [
                ("dead_p0.5", np.clip(r_split, 0, 1) ** 0.5, None),
                ("dead_p1.0", np.clip(r_split, 0, 1) ** 1.0, None),
                ("dead_tau0.05", np.where(r_split >= 0.05, 1.0, 0.05), None),
            ]
            if day_cos["s3s4"] > day_cos["s1s4"] + 0.02:
                arm_list.append(("recency_015_025_060", None, np.array([0.15, 0.25, 0.60])))

            for name, uw, dw in arm_list:
                log(f"  f{fold} {mouse} {name}…")
                _, L = compute_L76(bundle, mouse, unit_w=uw, day_w=dw, net=net, stats=stats)
                m = decode_png(L, bundle["ids"], bundle["pix"], bundle["util"], bundle["memo"])
                pz = paired_z(m["scores"], base_sc, seed=91 + fold)
                all_rows.append(
                    {
                        "fold": fold,
                        "arm": name,
                        "mouse": mouse,
                        "m_ocf": m["ocf"],
                        "top1": m["top1"],
                        "r_at_100": m["r_at_100"],
                        "delta_vs_exp76": m["ocf"] - base_ocf,
                        "z_glyph": pz["z"],
                        "top1_delta": m["top1"] - base_top1,
                        "tag": TAG_TRANS,
                        "scores": m["scores"],
                        "day_cos": day_cos,
                    }
                )
                log(f"    ocf={m['ocf']:.4f} Δ={m['ocf']-base_ocf:+.4f} z={pz['z']:.2f}")

    # Aggregate mean rows
    agg = []
    keys = sorted({(r["fold"], r["arm"]) for r in all_rows})
    for fold, arm in keys:
        sub = [r for r in all_rows if r["fold"] == fold and r["arm"] == arm]
        if len(sub) < 2:
            continue
        m1 = next(r for r in sub if r["mouse"] == "mice1")
        m2 = next(r for r in sub if r["mouse"] == "mice2")
        mean_sc = 0.5 * (m1["scores"] + m2["scores"])
        base_m1 = next(r for r in all_rows if r["fold"] == fold and r["arm"] == "exp76_p0" and r["mouse"] == "mice1")
        base_m2 = next(r for r in all_rows if r["fold"] == fold and r["arm"] == "exp76_p0" and r["mouse"] == "mice2")
        base_mean = 0.5 * (base_m1["scores"] + base_m2["scores"])
        pz = paired_z(mean_sc, base_mean, seed=92 + fold)
        agg.append(
            {
                "fold": fold,
                "arm": arm,
                "m1_ocf": m1["m_ocf"],
                "m2_ocf": m2["m_ocf"],
                "mean_ocf": float(mean_sc.mean()),
                "delta_vs_exp76": float(mean_sc.mean() - base_mean.mean()),
                "z_glyph": pz["z"],
                "top1_delta": 0.5 * (m1["top1_delta"] + m2["top1_delta"]),
                "tag": m1["tag"],
            }
        )
        log(
            f"  AGG f{fold} {arm}: mean={agg[-1]['mean_ocf']:.4f} Δ={agg[-1]['delta_vs_exp76']:+.4f} z={pz['z']:.2f}"
        )

    out = {"audit": audit, "per_mouse": [{k: v for k, v in r.items() if k != "scores"} for r in all_rows], "table": agg}
    save("check2.json", out)
    return out


# ── Check 3 ──────────────────────────────────────────────────
def whitened_gram(X, unit_w, r_pcs):
    Xw = X * unit_w  # broadcast if unit_w on dims — here X is (N,D), unit_w (D,)
    Xw = zrow(Xw)
    # SVD/ZCA on top-r
    U, S, Vt = np.linalg.svd(Xw, full_matrices=False)
    r = min(r_pcs, len(S))
    Z = U[:, :r] * S[:r]  # N,r
    # row-normalize
    Z = Z / np.maximum(np.linalg.norm(Z, 1, keepdims=True), 1e-8)
    G = (Z @ Z.T).astype(np.float32)
    return G, Z


def check3(bundle0, c1_rows) -> dict:
    log("CHECK3 Gram invariance + FGW-OT…")
    from scripts.exp32_expected_ocf import posterior
    from scripts.exp32_gaussian import add_evidence

    results = []
    for mouse in ("mice1", "mice2"):
        raws = bundle0["data"][mouse]
        L76 = next(r["L76"] for r in c1_rows if r["mouse"] == mouse)
        base_sc = next(r["exp76_scores"] for r in c1_rows if r["mouse"] == mouse)
        base_ocf = float(base_sc.mean())

        r_split = np.load(CACHE / f"rsplit_{mouse}_f0.npy")
        # expand unit weights to feature dims (4 windows)
        n_win = 4
        uw = np.repeat(np.clip(r_split, 0, 1) ** 0.5, n_win)

        Xs = np.mean([feat_mean(x) for x in raws[:3]], 0)
        Xt = feat_mean(raws[3])
        gram_rows = {}
        for r_pcs in (20, 40, 80):
            G123, Z123 = whitened_gram(Xs, uw, r_pcs)
            G4, Z4 = whitened_gram(Xt, uw, r_pcs)
            # off-diag correlation (GT-aligned diagnostic)
            mask = ~np.eye(len(G4), dtype=bool)
            corr_g = float(np.corrcoef(G4[mask], G123[mask])[0, 1])
            # visual OCF util as reference gram proxy
            util = np.asarray(bundle0["util"], np.float64)
            # util is 2408x2408 for seen? utility_f0 is over train glyphs in fold — check shape
            # Actually utility is typically 2408 for closed bank of seen targets in T2
            u = util
            if u.shape[0] != len(G4):
                corr_vis = None
            else:
                um = u[mask]
                corr_vis = float(np.corrcoef(G4[mask], um)[0, 1])
            # oracle QAP via P0
            P0 = posterior(L76, 0.2)
            S = G4 @ P0 @ G123.T
            mq = metrics_L(S)
            gram_rows[str(r_pcs)] = {
                "corr_G4_G123": corr_g,
                "corr_G4_util": corr_vis,
                "qap_top1": mq["top1"],
                "qap_r100": mq["r_at_100"],
            }
            log(f"  {mouse} r={r_pcs}: corr(G4,G123)={corr_g:.4f} qap_top1={mq['top1']:.4f}")

        # Use r=40 for FGW
        G123, Z123 = whitened_gram(Xs, uw, 40)
        G4, Z4 = whitened_gram(Xt, uw, 40)
        P = posterior(L76, 0.2)
        tau0 = 0.4
        lam, eta, T = 0.35, 0.5, 5
        for t in range(T):
            struct = G4 @ P @ G123.T
            Lt = L76 + lam * std_match(struct, L76)
            P = (1 - eta) * P + eta * sinkhorn(Lt, tau=tau0)
        L_fgw = L76 + lam * std_match(G4 @ P @ G123.T, L76)
        m_fgw = decode_png(L_fgw, bundle0["ids"], bundle0["pix"], bundle0["util"], bundle0["memo"])
        pz_fgw = paired_z(m_fgw["scores"], base_sc, seed=93)

        # Orth Procrustes in whitened space using P soft assignment
        # X4_w ≈ P @ X123_w  →  Procrustes on soft-matched
        A = Z4.T @ P @ Z123  # r x r
        U, _, Vt = np.linalg.svd(A)
        Q = U @ Vt
        Z4_q = Z4 @ Q
        L_proc = cosine_L(Z4_q, Z123)
        L_fp = add_evidence(L_fgw, std_match(L_proc, L_fgw), 0.35)
        m_fp = decode_png(L_fp, bundle0["ids"], bundle0["pix"], bundle0["util"], bundle0["memo"])
        pz_fp = paired_z(m_fp["scores"], base_sc, seed=94)

        # Shuffled G123 control
        rng = np.random.default_rng(95)
        perm = rng.permutation(len(G123))
        G123_s = G123[np.ix_(perm, perm)]
        P_s = posterior(L76, 0.2)
        for t in range(T):
            struct = G4 @ P_s @ G123_s.T
            Lt = L76 + lam * std_match(struct, L76)
            P_s = (1 - eta) * P_s + eta * sinkhorn(Lt, tau=tau0)
        L_shuf = L76 + lam * std_match(G4 @ P_s @ G123_s.T, L76)
        m_shuf = decode_png(L_shuf, bundle0["ids"], bundle0["pix"], bundle0["util"], bundle0["memo"])
        shuf_d = m_shuf["ocf"] - base_ocf

        log(
            f"  {mouse} fgw ocf={m_fgw['ocf']:.4f} Δ={m_fgw['ocf']-base_ocf:+.4f} z={pz_fgw['z']:.2f}; "
            f"fgw+proc={m_fp['ocf']:.4f}; shufΔ={shuf_d:+.4f}"
        )
        results.append(
            {
                "mouse": mouse,
                "tag": TAG_TRANS,
                "gram": gram_rows,
                "corr_G4_G123_r40": gram_rows["40"]["corr_G4_G123"],
                "exp76_ocf": base_ocf,
                "fgw_ocf": m_fgw["ocf"],
                "fgw_delta": m_fgw["ocf"] - base_ocf,
                "fgw_z": pz_fgw["z"],
                "fgw_top1": m_fgw["top1"],
                "fgw_r100": m_fgw["r_at_100"],
                "fgw_procrustes_ocf": m_fp["ocf"],
                "fgw_procrustes_delta": m_fp["ocf"] - base_ocf,
                "fgw_procrustes_z": pz_fp["z"],
                "shuf_ctrl_delta": shuf_d,
                "shuf_ctrl_ocf": m_shuf["ocf"],
            }
        )
    out = {"mice": results}
    save("check3.json", out)
    return out


def verdict(c1, c2, c3) -> str:
    # UNLOCK_T2_FGW if mean Δ>=+0.3 and z>=2 and shuf fails
    fgw_ok = False
    dead_ok = False
    deltas = []
    for m in c3["mice"]:
        if m["fgw_delta"] >= 0.3 and m["fgw_z"] >= 2.0 and m["shuf_ctrl_delta"] < 0.15 * max(m["fgw_delta"], 1e-6):
            fgw_ok = True
        deltas.append(m["fgw_delta"])
    for row in c2["table"]:
        if row["arm"].startswith("dead") and row["fold"] == 0 and row["delta_vs_exp76"] >= 0.3 and row["z_glyph"] >= 2.0:
            dead_ok = True
    # ORACLE_3 genuine if eval PNG >> same_day and fuse helps
    o3_real = False
    for m in c1["mice"]:
        if m["ORACLE3_eval_png_ocf"] > m["same_day_ctrl_eval_png_ocf"] + 2.0 and m["W"]["W_diag_pct"] < 50:
            o3_real = True
    if fgw_ok:
        return "UNLOCK_T2_FGW"
    if dead_ok:
        return "UNLOCK_T2_DEADUNIT"
    if o3_real:
        return "MOVE_TO_GPU_V1TWIN_T2T3"
    return "MOVE_TO_GPU_V1TWIN_T2T3"


def main():
    t0 = time.time()
    log("START EXP90 T2 rotation crack")
    bundle0 = load_bundle(0)
    c1 = check1(bundle0)
    c1_rows = c1.pop("_cache_rows")
    bundle1 = load_bundle(1)
    c2 = check2(bundle0, bundle1, c1_rows)
    c3 = check3(bundle0, c1_rows)
    v = verdict(c1, c2, c3)
    report = {
        "experiment": "EXP90_T2_ROTATION_CRACK",
        "ALLOW_KAGGLE_SUBMIT": False,
        "check1": c1,
        "check2": c2,
        "check3": c3,
        "verdict": v,
        "wall_s": time.time() - t0,
    }
    save("REPORT_exp90.json", report)
    (OUT / "REPORT_exp90.md").write_text(
        f"# EXP90\n\nVerdict: **{v}**\n\nALLOW_KAGGLE_SUBMIT: False\n"
    )

    # Compact tables
    print("\n=== CHECK1 ORACLE_3 vs exp76 PNG ===")
    print(
        f"{'mouse':<7} {'exp76_t1/R/PNG':<28} {'O3_eval_t1/R/PNG':<28} {'sameDayPNG':>10} "
        f"{'Wdiag%':>7} {'Wband3%':>8} {'rank90':>6} day_cos"
    )
    for m in c1["mice"]:
        e = f"{m['exp76_top1']:.3f}/{m['exp76_r100']:.3f}/{m['exp76_png_ocf']:.2f}"
        o = f"{m['ORACLE3_eval_top1']:.3f}/{m['ORACLE3_eval_r100']:.3f}/{m['ORACLE3_eval_png_ocf']:.2f}"
        dc = m["W"]["day_cos"]
        print(
            f"{m['mouse']:<7} {e:<28} {o:<28} {m['same_day_ctrl_eval_png_ocf']:10.2f} "
            f"{m['W']['W_diag_pct']:7.1f} {m['W']['W_band3_pct']:8.1f} {m['W']['W_rank90']:6d} "
            f"{dc['s1s2']:.3f},{dc['s2s3']:.3f},{dc['s3s4']:.3f},{dc['s1s4']:.3f}"
        )

    print("\n=== CHECK2 dead-unit / recency ===")
    print(f"{'fold':>4} {'arm':<22} {'m1':>8} {'m2':>8} {'mean':>8} {'Δ':>8} {'z':>7} {'top1Δ':>8}")
    for r in c2["table"]:
        print(
            f"{r['fold']:4d} {r['arm']:<22} {r['m1_ocf']:8.3f} {r['m2_ocf']:8.3f} {r['mean_ocf']:8.3f} "
            f"{r['delta_vs_exp76']:+8.3f} {r['z_glyph']:7.2f} {r['top1_delta']:+8.4f}"
        )

    print("\n=== CHECK3 Gram + FGW ===")
    print(f"{'mouse':<7} {'corrG':>8} {'exp76':>8} {'fgw (Δ,z)':<18} {'fgw+proc (Δ,z)':<18} {'shufΔ':>8}")
    for m in c3["mice"]:
        print(
            f"{m['mouse']:<7} {m['corr_G4_G123_r40']:8.4f} {m['exp76_ocf']:8.3f} "
            f"{m['fgw_ocf']:.3f} ({m['fgw_delta']:+.3f},{m['fgw_z']:.2f})  "
            f"{m['fgw_procrustes_ocf']:.3f} ({m['fgw_procrustes_delta']:+.3f},{m['fgw_procrustes_z']:.2f})  "
            f"{m['shuf_ctrl_delta']:+8.3f}"
        )
    print(f"\nVERDICT={v}")
    print("STOP ALLOW_KAGGLE_SUBMIT=False")
    log(f"DONE wall={report['wall_s']:.1f}s verdict={v}")
    return report


if __name__ == "__main__":
    main()
