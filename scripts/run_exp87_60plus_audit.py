#!/usr/bin/env python3
"""EXP87_60PLUS_AUDIT — 4-lever headroom diagnostic (TRANSDUCTIVE_AUDIT).

ALLOW_KAGGLE_SUBMIT=False. Local CPU/MPS only. No packaging / no upload.
Artifacts → runs/exp87_60plus_audit/ ; scratch → .cache_tmp/exp87_audit/
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("COPYFILE_DISABLE", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "sources/participant_package_en")]

import multiprocessing as mp

try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge

from siclink.paths import ALLOW_KAGGLE_SUBMIT, find_repo_root, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

REPO = find_repo_root()
OUT = REPO / "runs" / "exp87_60plus_audit"
CACHE = REPO / ".cache_tmp" / "exp87_audit"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

WINDOWS = ((2, 4), (4, 6), (6, 8), (8, 10), (10, 13), (13, 17), (17, 25))
N_W = len(WINDOWS)
TAG = "TRANSDUCTIVE_AUDIT"


def log(msg: str, probe: str = "all") -> None:
    line = f"[{time.strftime('%H:%M:%S')}|{probe}] {msg}"
    print(line, flush=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def save_json(name: str, obj) -> Path:
    p = OUT / name
    p.write_text(json.dumps(obj, indent=2, default=float))
    return p


def paired_z(a: np.ndarray, b: np.ndarray, seed: int = 87, n_boot: int = 800) -> dict:
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    n = len(d)
    for i in range(n_boot):
        boots[i] = d[rng.integers(0, n, n)].mean()
    se = float(boots.std())
    dm = float(d.mean())
    z = dm / max(se, 1e-12)
    return {"delta_mean": dm, "z": z, "se_boot": se, "n": n}


def sinkhorn_from_logits(L: np.ndarray, tau: float, n_iters: int = 50) -> np.ndarray:
    X = L / max(tau, 1e-6)
    X = X - X.max(axis=1, keepdims=True)
    K = np.exp(np.clip(X, -60, 0))
    r = np.ones(K.shape[0], np.float64)
    c = np.ones(K.shape[1], np.float64)
    for _ in range(n_iters):
        r = 1.0 / np.maximum(K @ c, 1e-12)
        c = 1.0 / np.maximum(K.T @ r, 1e-12)
    P = (r[:, None] * K) * c[None, :]
    P = P / np.maximum(P.sum(1, keepdims=True), 1e-12)
    return P.astype(np.float32)


def window_counts(raw: np.ndarray) -> np.ndarray:
    return np.stack([raw[..., a:b].sum(-1) for a, b in WINDOWS], -1).astype(np.float64)


def anscombe(c: np.ndarray) -> np.ndarray:
    return 2.0 * np.sqrt(np.maximum(c, 0.0) + 3.0 / 8.0)


# ─────────────────────────────────────────────────────────────
# Probe 0 / Code audit
# ─────────────────────────────────────────────────────────────
def code_audit() -> dict:
    from scripts.exp32_expected_ocf import posterior as p32
    from scripts.exp70_union_reranker import posterior as p70
    from scripts.exp76_t2 import posterior as p76

    audit = {
        "tag": TAG,
        "exp70_revised0": {
            "uses_sinkhorn_before_util": True,
            "mechanism": (
                "Upstream base/other are scripts.exp32_expected_ocf.posterior "
                "(doubly-stochastic iterative scaling / entropic Sinkhorn). "
                "rescore() LR-blends top-200∪200 only; NO additional Sinkhorn/Hungarian. "
                "Decode = independent argmax(revised @ utility.T) — NOT a hard bijection."
            ),
            "uses_hungarian_hard_bijection": False,
            "posterior_is_exp32": bool(p70 is p32),
        },
        "exp76_L76": {
            "uses_sinkhorn_before_util": True,
            "mechanism": (
                "Decode = argmax(posterior(L76, temperature=0.2) @ util.T). "
                "posterior IS exp32 Sinkhorn balancing. No Hungarian hard permutation."
            ),
            "uses_hungarian_hard_bijection": False,
            "posterior_is_exp32": bool(p76 is p32),
            "default_temperature": 0.2,
        },
        "verdict": (
            "Both pipelines already Sinkhorn-balance logits into a soft doubly-stochastic "
            "posterior, but neither enforces a hard 2408-bijection (Hungarian) on chosen IDs."
        ),
    }
    save_json("probe0_code_audit.json", audit)
    return audit


# ─────────────────────────────────────────────────────────────
# Probe 1 — Sinkhorn / EM
# ─────────────────────────────────────────────────────────────
def _load_fold0_common():
    import torch
    from scripts.exp69_contrastive_retrieval import (
        RUNS,
        make_fold_splits,
        prepare_stimuli,
        corrected_utility,
        ExactPairOCFMemo,
        read_recording,
    )

    root = load_paths().official
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype("B")
    sp = make_fold_splits(img, seed=0)[0]
    ids = sp.seen_targets
    n = len(ids)
    assert n == 2408
    kernel, _ = prepare_stimuli(pix[ids], pix[sp.unseen_targets])
    u = np.load(RUNS / "exp40_expected_utility" / "utility_f0.npy", mmap_mode="r")
    with np.load(RUNS / "exp43_matrix_completion" / "correction_f0.npz") as z:
        utility = corrected_utility(u, dict(z))
    blocks = json.loads((root / "catalog.json").read_text())["blocks"]
    memo70 = ExactPairOCFMemo(RUNS / "exp70_union_reranker" / "pairs_f0.npz")
    memo74 = ExactPairOCFMemo(RUNS / "exp74_repeat_evidence" / "pairs0.npz")
    return {
        "root": root,
        "pix": pix,
        "sp": sp,
        "ids": ids,
        "n": n,
        "kernel": kernel,
        "utility": np.asarray(utility, np.float32),
        "blocks": blocks,
        "memo70": memo70,
        "memo74": memo74,
        "RUNS": RUNS,
        "torch": torch,
    }


def _rebuild_exp70_revised_blocks(ctx, mouse: str) -> list[np.ndarray]:
    """Rebuild exact revised0 blocks (3× 2408×2408) for fold-0 mouse. Cache to disk."""
    cache_p = CACHE / f"exp70_revised0_f0_{mouse}.npz"
    if cache_p.exists():
        z = np.load(cache_p)
        return [z[f"b{i}"] for i in range(3)]

    torch = ctx["torch"]
    from scripts.exp69_contrastive_retrieval import (
        episodes,
        train_model,
        posterior,
    )
    from scripts.exp70_union_reranker import ranker, rescore

    root, ids, sp, blocks = ctx["root"], ctx["ids"], ctx["sp"], ctx["blocks"]
    pix, kernel, n = ctx["pix"], ctx["kernel"], ctx["n"]
    from scripts.exp69_contrastive_retrieval import read_recording

    raw = [
        read_recording(
            root,
            next(e for e in blocks if e["split"] == "train" and (e["mouse"], e["session"]) == (mouse, s)),
        )[0][ids]
        for s in sp.train_sessions
    ]
    train = [x[:, :3] for x in raw]
    ink = pix[ids].reshape(n, 16, 4, 16, 4).mean((2, 4)).reshape(n, -1).astype("f")
    ink -= ink.mean(0)
    ink /= np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8)
    ink = torch.from_numpy(ink * 16)
    seed = 690 + 0 * 2 + int(mouse[-1])
    log(f"train_model {mouse}…", "p1")
    net, _ = train_model(train, kernel, ink, seed)
    log(f"ranker {mouse}…", "p1")
    model = ranker(train, kernel, ink, seed + 1000)
    revised_blocks = []
    for q, g, base in episodes(train, [x[:, 3:4] for x in raw], kernel):
        with torch.no_grad():
            other = posterior(net(q, g, ink).numpy(), 0.36)
        revised, _blend = rescore(model, base, other, q.numpy(), g.numpy())
        revised_blocks.append(np.asarray(revised, np.float32))
    assert len(revised_blocks) == 3
    np.savez_compressed(cache_p, **{f"b{i}": revised_blocks[i] for i in range(3)})
    log(f"cached {cache_p.name}", "p1")
    return revised_blocks


def _ocf_from_post(P: np.ndarray, ids, utility, pix, memo, truth) -> np.ndarray:
    from scripts.exp69_contrastive_retrieval import eval_ocf_closed_bank

    pred = ids[(P @ utility.T).argmax(1)]
    return eval_ocf_closed_bank(pred, truth, pix, memo, n_workers=4)


def probe1() -> dict:
    t0 = time.time()
    audit = code_audit()
    log("code audit done", "p1")
    ctx = _load_fold0_common()
    ids, n, utility, pix = ctx["ids"], ctx["n"], ctx["utility"], ctx["pix"]
    memo70, memo74 = ctx["memo70"], ctx["memo74"]
    truth_tile = np.tile(ids, 3)

    # ── 1A Task3 Sinkhorn on revised0 ──
    report_1a = {"tag": TAG, "task": "task3", "fold": 0}
    stored = {}
    for mouse in ("mice1", "mice2"):
        z = np.load(ctx["RUNS"] / "exp70_union_reranker" / f"f0_{mouse}.npz")
        stored[mouse] = float(z["score"].mean())
    report_1a["stored_exp70_ocf"] = {
        "mice1": stored["mice1"],
        "mice2": stored["mice2"],
        "mean": float(np.mean(list(stored.values()))),
    }

    all_base_scores = []
    all_sk_by_tau: dict[float, list] = {}
    taus = [0.15, 0.30, 0.50, 0.80, 1.20]
    for tau in taus:
        all_sk_by_tau[tau] = []

    mouse_1a = {}
    for mouse in ("mice1", "mice2"):
        log(f"1A rebuild revised0 {mouse}", "p1")
        blocks_p = _rebuild_exp70_revised_blocks(ctx, mouse)
        # τ=none parity
        base_scores = []
        for bi, P in enumerate(blocks_p):
            sc = _ocf_from_post(P, ids, utility, pix, memo70, ids)
            base_scores.append(sc)
        base_cat = np.concatenate(base_scores)
        assert len(base_cat) == 7224
        base_ocf = float(base_cat.mean())
        parity_err = abs(base_ocf - stored[mouse])
        log(f"1A {mouse} τ=none ocf={base_ocf:.6f} stored={stored[mouse]:.6f} err={parity_err:.6g}", "p1")
        all_base_scores.append(base_cat)

        best = {"tau": None, "ocf": -1.0, "scores": None}
        tau_table = {}
        for tau in taus:
            scs = []
            for P in blocks_p:
                L = np.log(np.maximum(P, 1e-12))
                Ps = sinkhorn_from_logits(L, tau=tau, n_iters=50)
                scs.append(_ocf_from_post(Ps, ids, utility, pix, memo70, ids))
            cat = np.concatenate(scs)
            ocf = float(cat.mean())
            tau_table[str(tau)] = ocf
            all_sk_by_tau[tau].append(cat)
            if ocf > best["ocf"]:
                best = {"tau": tau, "ocf": ocf, "scores": cat}
            log(f"1A {mouse} sinkhorn τ={tau} ocf={ocf:.4f}", "p1")

        pz = paired_z(best["scores"].reshape(3, n).mean(0), base_cat.reshape(3, n).mean(0), seed=870 + int(mouse[-1]))
        uniq = int(len(np.unique(ids[(blocks_p[0] @ utility.T).argmax(1)])))  # rough
        # unique under best sinkhorn decode
        preds = []
        for P in blocks_p:
            L = np.log(np.maximum(P, 1e-12))
            Ps = sinkhorn_from_logits(L, tau=best["tau"], n_iters=50)
            preds.append(ids[(Ps @ utility.T).argmax(1)])
        uniq_sk = int(np.mean([len(np.unique(p)) for p in preds]))
        mouse_1a[mouse] = {
            "base_ocf": base_ocf,
            "parity_err_vs_stored": parity_err,
            "parity_ok": parity_err < 1e-4,
            "tau_table": tau_table,
            "best_tau": best["tau"],
            "sinkhorn_ocf": best["ocf"],
            "delta_ocf": best["ocf"] - base_ocf,
            "paired_z_glyph": pz,
            "unique_glyphs_mean": uniq_sk,
        }

    # ── 1B Task2 Sinkhorn + EM on session4 ──
    log("1B Task2 session4…", "p1")
    report_1b = _probe1b_task2(ctx)
    report = {
        "tag": TAG,
        "code_audit": audit,
        "probe1a_task3": {"mice": mouse_1a, "taus": taus},
        "probe1b_task2": report_1b,
        "wall_s": time.time() - t0,
    }
    save_json("probe1.json", report)
    log(f"DONE wall={report['wall_s']:.1f}s", "p1")
    return report


def _probe1b_task2(ctx) -> dict:
    """exp76 L76 on held-out session4 + Sinkhorn + soft-EM drift adaptation."""
    import torch
    from scripts.exp74_t2 import (
        time_bank,
        view,
        time_components,
        score_time,
        add_evidence,
        posterior,
        corrected_counts,
        eval_ocf_closed_bank,
    )
    from scripts.exp76_match import train_matcher, embed, neural_features
    from scripts.exp69_contrastive_retrieval import read_recording

    ids, n, pix = ctx["ids"], ctx["n"], ctx["pix"]
    # exp76 uses utility_f{f} without correction for T2 in exp76_t2 — check
    util = np.load(ctx["RUNS"] / "exp40_expected_utility" / "utility_f0.npy")
    util = np.asarray(util, np.float32)
    kernel = ctx["kernel"]
    root, sp, blocks = ctx["root"], ctx["sp"], ctx["blocks"]
    memo = ctx["memo74"]

    # stored baseline
    stored = json.loads((ctx["RUNS"] / "exp76_supervised_match" / "t2_f0.json").read_text())

    out = {"tag": TAG, "stored_exp76_f0": stored, "mice": {}}
    for mi, mouse in enumerate(("mice1", "mice2")):
        log(f"1B evidence {mouse}", "p1")
        raw = [
            read_recording(
                root,
                next(
                    e
                    for e in blocks
                    if e["split"] == "train" and (e["mouse"], e["session"]) == (mouse, s)
                ),
            )[0][ids]
            for s in [*sp.train_sessions, sp.heldout_session]
        ]
        tr = [x[:, :3] for x in raw[:3]]
        profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in tr]
        fit, days = zip(*(time_bank(x, p) for x, p in zip(tr, profiles)))
        q, y = time_bank(raw[-1], np.mean(profiles, 0))
        # L76 = evidence with matcher (second logit in exp76)
        l_base = add_evidence(
            view(fit, corrected_counts(fit, q, "locked"), kernel, None)[2],
            score_time(days, time_components(days, "t2"), y, kernel, None),
            0.75,
        )
        sources = [neural_features(x) for x in tr]
        net, stats = train_matcher(sources, pix[ids], 760 + 0 * 2 + mi)
        gallery = np.mean([embed(net, x, *s) for x, s in zip(sources, stats)], 0)
        gallery /= np.maximum(np.linalg.norm(gallery, axis=1, keepdims=True), 1e-7)
        x = neural_features(raw[-1])
        query = embed(net, x, x.mean((0, 1)), np.maximum(x.std((0, 1)), 0.12))
        neural = query @ gallery.T
        L76 = add_evidence(l_base, neural, 0.15)

        p0 = posterior(L76, 0.2)
        pred0 = ids[(p0 @ util.T).argmax(1)]
        sc0 = eval_ocf_closed_bank(pred0, ids, pix, memo, n_workers=4)
        base_ocf = float(sc0.mean())
        top1_0 = float((p0.argmax(1) == np.arange(n)).mean())
        r100_0 = float((np.argsort(-p0, 1)[:, :100] == np.arange(n)[:, None]).any(1).mean())
        log(f"1B {mouse} exp76 parity ocf={base_ocf:.4f} top1={top1_0:.4f}", "p1")

        # Arm1 sinkhorn_only on L76 (raw logits before posterior)
        best_sk = {"tau": None, "ocf": -1, "scores": None, "top1": 0, "r100": 0}
        for tau in (0.15, 0.25, 0.40, 0.60):
            P = sinkhorn_from_logits(L76.astype(np.float64), tau=tau, n_iters=50)
            pred = ids[(P @ util.T).argmax(1)]
            sc = eval_ocf_closed_bank(pred, ids, pix, memo, n_workers=4)
            ocf = float(sc.mean())
            if ocf > best_sk["ocf"]:
                best_sk = {
                    "tau": tau,
                    "ocf": ocf,
                    "scores": sc,
                    "top1": float((P.argmax(1) == np.arange(n)).mean()),
                    "r100": float((np.argsort(-P, 1)[:, :100] == np.arange(n)[:, None]).any(1).mean()),
                }

        # Arm2 soft-Sinkhorn EM 3-step on unlabeled session4
        # Features: neural_features flattened; prototypes from 3 source days
        feat_q = neural_features(raw[-1]).astype(np.float64)  # (G,R,U,W?) check shape
        # neural_features returns (G, R, F) or similar — flatten last
        if feat_q.ndim == 4:
            G, R, U, W = feat_q.shape
            Fq = feat_q.reshape(G, R, U * W)
        elif feat_q.ndim == 3:
            G, R, F = feat_q.shape
            Fq = feat_q
        else:
            raise RuntimeError(f"unexpected feat shape {feat_q.shape}")
        # mean over repeats for query block → (G, F); source prototypes (G, F)
        src_feats = [neural_features(x).astype(np.float64) for x in tr]
        proto = np.mean(
            [sf.mean(1).reshape(n, -1) if sf.ndim >= 3 else sf.reshape(n, -1) for sf in src_feats],
            0,
        )
        # unit reliability from session4 unlabeled 2-vs-2 split-half
        q_flat = Fq.mean(1).reshape(n, -1)  # G,F
        # split repeats if R>=2
        if Fq.shape[1] >= 2:
            a = Fq[:, 0].reshape(n, -1)
            b = Fq[:, 1].reshape(n, -1)
            # per-feature repeatability → per-unit if divisible
            Udim = a.shape[1]
            rel_f = np.ones(Udim)
            for j in range(Udim):
                if a[:, j].std() > 1e-8 and b[:, j].std() > 1e-8:
                    rel_f[j] = abs(float(np.corrcoef(a[:, j], b[:, j])[0, 1]))
            rel_f = np.clip(rel_f, 0.05, None) ** 0.5
        else:
            rel_f = np.ones(q_flat.shape[1])

        def em_cycle(P_init, n_steps=3, shuffled=False):
            P = P_init.copy()
            if shuffled:
                rng = np.random.default_rng(87)
                P = P[rng.permutation(n)]
            scores_last = None
            L_cur = L76.astype(np.float64)
            for t in range(n_steps):
                # confidence weights: margin
                part = np.partition(P, -2, axis=1)
                margin = part[:, -1] - part[:, -2]
                thr = np.quantile(margin, 0.5)
                w = np.clip((margin / max(thr, 1e-6)) ** 2, 0.05, 4.0)
                # soft pseudo labels sharpened
                gamma = 2.0
                Psharp = P ** gamma
                Psharp /= Psharp.sum(1, keepdims=True)
                # target embeddings = Psharp @ proto
                Y = Psharp @ proto  # G,F
                X = q_flat * rel_f[None]
                Yw = Y * rel_f[None]
                # Ridge aligner fit on unlabeled block (transductive)
                ridge = Ridge(alpha=10.0, fit_intercept=True)
                # sample weights
                ridge.fit(X, Yw, sample_weight=w)
                X_al = ridge.predict(X)
                # gain-invariant-ish cosine logits
                Xn = X_al / np.maximum(np.linalg.norm(X_al, axis=1, keepdims=True), 1e-8)
                Pn = proto / np.maximum(np.linalg.norm(proto, axis=1, keepdims=True), 1e-8)
                L_em = (Xn @ Pn.T) * 20.0
                L_cur = 0.7 * L76 + 0.3 * L_em
                P = sinkhorn_from_logits(L_cur, tau=0.25, n_iters=50)
            pred = ids[(P @ util.T).argmax(1)]
            sc = eval_ocf_closed_bank(pred, ids, pix, memo, n_workers=4)
            return {
                "ocf": float(sc.mean()),
                "scores": sc,
                "top1": float((P.argmax(1) == np.arange(n)).mean()),
                "r100": float((np.argsort(-P, 1)[:, :100] == np.arange(n)[:, None]).any(1).mean()),
            }

        P_sk0 = sinkhorn_from_logits(L76.astype(np.float64), tau=best_sk["tau"] or 0.25, n_iters=50)
        em = em_cycle(P_sk0, n_steps=3, shuffled=False)
        ctrl = em_cycle(P_sk0, n_steps=3, shuffled=True)
        pz = paired_z(em["scores"], sc0, seed=876 + mi)
        out["mice"][mouse] = {
            "exp76": {"ocf": base_ocf, "top1": top1_0, "r100": r100_0},
            "sinkhorn_only": {
                "tau": best_sk["tau"],
                "ocf": best_sk["ocf"],
                "delta": best_sk["ocf"] - base_ocf,
                "top1": best_sk["top1"],
                "r100": best_sk["r100"],
            },
            "sinkhorn_em_3step": {
                "ocf": em["ocf"],
                "delta": em["ocf"] - base_ocf,
                "top1": em["top1"],
                "r100": em["r100"],
                "paired_z": pz,
            },
            "shuffled_ctrl": {
                "ocf": ctrl["ocf"],
                "delta": ctrl["ocf"] - base_ocf,
                "top1": ctrl["top1"],
                "r100": ctrl["r100"],
            },
        }
        log(
            f"1B {mouse} sk={best_sk['ocf']:.3f} em={em['ocf']:.3f} ctrl={ctrl['ocf']:.3f}",
            "p1",
        )
    return out


# ─────────────────────────────────────────────────────────────
# Probe 2 — T1 cross-session sync
# ─────────────────────────────────────────────────────────────
def probe2() -> dict:
    t0 = time.time()
    from scipy.special import softmax
    from scripts.exp32_promoted import read_recording
    from scripts.exp69_contrastive_retrieval import ExactPairOCFMemo, eval_ocf_closed_bank
    from siclink.validation import make_fold_splits
    from siclink.exp84_forward_v1_twin.loss import gain_invariant_poisson_ll_np

    root = load_paths().official
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype("B")
    entries = json.loads((root / "catalog.json").read_text())["blocks"]

    # T1 uses 4 stratified unseen folds + 2 source-hold folds (exp79 convention)
    from scripts.exp56_render_transfer import sources as t1_sources

    _folds = make_fold_splits(img, seed=0)
    _groups = [s.unseen_targets for s in _folds] + list(t1_sources(img))
    assert len(_groups) >= 6

    class _T1Fold:
        def __init__(self, unseen, template):
            self.unseen_targets = np.asarray(unseen)
            self.seen_targets = np.setdiff1d(np.arange(len(img)), self.unseen_targets)
            self.train_sessions = list(template.train_sessions)
            self.heldout_session = template.heldout_session

    folds_meta = {f: _T1Fold(_groups[f], _folds[f % len(_folds)]) for f in (0, 4, 5)}

    def load_counts(mouse, session, gids):
        e = next(x for x in entries if x["split"] == "train" and x["mouse"] == mouse and x["session"] == session)
        raw = read_recording(root, e)[0][gids]  # G,R,U,25
        return window_counts(raw)  # G,R,U,7

    def gi_affinity(Ca, Cb, rel=None):
        # Ca, Cb: G,R,U,W — use mean over first 4 reps as "observed"
        qa = Ca[:, :4].mean(1)  # G,U,W
        qb = Cb[:, :4].mean(1)
        # reliability from split-half within Ca
        if rel is None:
            a, b = Ca[:, 0], Ca[:, 1]
            U = a.shape[1]
            rel = np.ones(U)
            for u in range(U):
                x = a[:, u].mean(-1)
                y = b[:, u].mean(-1)
                if x.std() > 1e-8 and y.std() > 1e-8:
                    rel[u] = abs(float(np.corrcoef(x, y)[0, 1]))
            rel = np.clip(rel, 0.05, None) ** 0.5
        # Match each row of qa against all rows of qb (permute-aware)
        return gain_invariant_poisson_ll_np(qa, qb, rel)

    def hungarian_top1(W):
        # W[i,j] = score assigning session-a glyph-row i → session-b glyph-row j
        # After random perm π on b: truth is π
        r, c = linear_sum_assignment(-W)
        perm = np.empty(len(r), np.int64)
        perm[r] = c
        return perm

    def top1_of_W(W, truth_perm):
        pred = W.argmax(1)
        return float((pred == truth_perm).mean())

    def cycle3_h(P12, P23, P31):
        ok = sum(1 for i in range(len(P12)) if P31[P23[P12[i]]] == i)
        return 100.0 * ok / len(P12)

    report = {"tag": TAG, "ctrl_same_r4": {}, "qap": {}, "t1_r20": {}}

    for mouse in ("mice1", "mice2"):
        report["ctrl_same_r4"][mouse] = {}
        for f in (0, 4, 5):
            gids = folds_meta[f].unseen_targets
            assert len(gids) == 340
            sessions = folds_meta[f].train_sessions  # 3 sessions; need 4? use train+heldout
            sess = list(folds_meta[f].train_sessions) + [folds_meta[f].heldout_session]
            counts = [load_counts(mouse, s, gids) for s in sess[:4]]
            # random row perm on session b
            rng = np.random.default_rng(8600 + f * 10 + int(mouse[-1]))
            truth = rng.permutation(340)
            Cb = counts[1][truth]  # permuted
            W_bio = gi_affinity(counts[0], Cb)
            # posterior affinity from GI softmax
            Pa = softmax(gi_affinity(counts[0], counts[0]) / 10.0, axis=1)
            Pb = softmax(gi_affinity(Cb, Cb) / 10.0, axis=1)
            W_post = np.log(Pa @ Pb.T + 1e-9)
            W = W_bio + 0.5 * W_post
            # assert permutation: matching should recover truth
            # W[i,j] scores glyph_i in a vs permuted-row j in b; truth_perm[i]=j means a_i ↔ b_row j
            # Actually Cb = counts[1][truth] means Cb[k] = counts[1][truth[k]], so row k of Cb is glyph truth[k].
            # We want assign row i of Ca (glyph gids[i]) to row k of Cb where truth[k]==i, i.e. k = inv[i]
            inv = np.empty(340, np.int64)
            inv[truth] = np.arange(340)
            # Wait: Ca[i]=glyph i, Cb[k]=glyph truth[k]. Match i→k where truth[k]=i ⇒ k=inv[i]
            # top1: argmax_k W[i,k] == inv[i]
            t1 = top1_of_W(W, inv)
            # also hungarian
            ph = hungarian_top1(W)
            t1_h = float((ph == inv).mean())
            # 3-cycle with sessions 0,1,2 (no extra perm — identity should close)
            W01 = gi_affinity(counts[0], counts[1]) + 0.5 * np.log(
                softmax(gi_affinity(counts[0], counts[0]) / 10, 1)
                @ softmax(gi_affinity(counts[1], counts[1]) / 10, 1).T
                + 1e-9
            )
            W12 = gi_affinity(counts[1], counts[2]) + 0.5 * np.log(
                softmax(gi_affinity(counts[1], counts[1]) / 10, 1)
                @ softmax(gi_affinity(counts[2], counts[2]) / 10, 1).T
                + 1e-9
            )
            W20 = gi_affinity(counts[2], counts[0]) + 0.5 * np.log(
                softmax(gi_affinity(counts[2], counts[2]) / 10, 1)
                @ softmax(gi_affinity(counts[0], counts[0]) / 10, 1).T
                + 1e-9
            )
            P01, P12, P20 = map(hungarian_top1, (W01, W12, W20))
            c3 = cycle3_h(P01, P12, P20)
            report["ctrl_same_r4"][mouse][f"f{f}"] = {
                "top1_argmax": t1 * 100,
                "top1_hungarian": t1_h * 100,
                "cycle3_hungarian_pct": c3,
            }
            log(
                f"CTRL {mouse} f{f} top1={t1*100:.1f}% hung={t1_h*100:.1f}% c3={c3:.1f}%",
                "p2",
            )

    # 8-block mean-field QAP on f0 tune → f4/f5 test
    # Build unary L from GI-Poisson vs train prototypes of unseen glyphs
    def block_unary_and_W(f):
        sp = folds_meta[f]
        gids = sp.unseen_targets
        sess = list(sp.train_sessions) + [sp.heldout_session]
        blocks = []  # list of (mouse, si, counts_mean_query, rates_proto, L)
        # For each mouse×session: query = held-out half reps; proto from other sessions' train reps
        data = {}
        for mouse in ("mice1", "mice2"):
            data[mouse] = [load_counts(mouse, s, gids) for s in sess]
        unaries = []  # 8 blocks
        meta = []
        for mi, mouse in enumerate(("mice1", "mice2")):
            for si in range(4):
                C = data[mouse][si]  # 340,R,U,7
                q = C[:, 4:5].mean(1) if C.shape[1] > 4 else C[:, -1]
                # if only 4 reps, use rep 3 as query, 0:3 proto across sessions
                if C.shape[1] >= 4:
                    q = C[:, 3]
                    # proto: mean of other sessions reps 0:3
                    proto_list = []
                    for sj in range(4):
                        if sj == si:
                            continue
                        proto_list.append(data[mouse][sj][:, :3].mean(1))
                    rates = np.mean(proto_list, 0)
                else:
                    q = C[:, -1]
                    rates = C[:, :-1].mean(1)
                U = q.shape[1]
                rel = np.ones(U)
                L = gain_invariant_poisson_ll_np(q, rates, rel)
                unaries.append(L.astype(np.float64))
                meta.append((mouse, si))
        # pairwise W
        Wmat = {}
        for i in range(8):
            for j in range(8):
                if i == j:
                    continue
                mi, si = meta[i]
                mj, sj = meta[j]
                Ci = data[mi][si]
                Cj = data[mj][sj]
                if mi == mj:
                    Wb = gi_affinity(Ci, Cj)
                else:
                    # cross-mouse: project via shared posterior / reduced — use mean-over-units rate correlation weakly
                    # Use posterior-space from unary softmax
                    Pi = softmax(unaries[i] / 10, 1)
                    Pj = softmax(unaries[j] / 10, 1)
                    Wb = np.log(Pi @ Pj.T + 1e-9)
                Wmat[(i, j)] = Wb
        return unaries, Wmat, meta, sp, gids

    def run_qap(unaries, Wmat, meta, tau_w, lam_same, lam_cross, n_iters=6):
        B = len(unaries)
        P = [softmax(L / 0.5, axis=1) for L in unaries]
        for _ in range(n_iters):
            newP = []
            for b in range(B):
                L = unaries[b].copy()
                mb = meta[b][0]
                for a in range(B):
                    if a == b:
                        continue
                    Wa = Wmat[(b, a)]
                    # sinkhorn soften W
                    Ws = sinkhorn_from_logits(Wa, tau=tau_w, n_iters=20)
                    # mutual top-k floor
                    k = 20
                    thr = np.partition(Ws, -k, axis=1)[:, -k]
                    Ws = np.where(Ws >= thr[:, None], Ws, 0)
                    Ws = Ws / np.maximum(Ws.sum(1, keepdims=True), 1e-12)
                    ma = meta[a][0]
                    lam = lam_same if ma == mb else lam_cross
                    L = L + lam * (Ws @ P[a])
                Pb = sinkhorn_from_logits(L, tau=0.4, n_iters=30)
                newP.append(0.5 * P[b] + 0.5 * Pb)
            P = newP
        return P

    # Need utility for 340 unseen + OCF memo — use pair utility from exp40 style on unseen
    # Fast path: Top-1 identity accuracy + approximate OCF via hybrid bank if available
    from scripts.exp52_unseen_time import pair_utility_matrix

    def score_blocks(P_list, gids, pix, memo_path):
        # decode each block independently with identity util on 340
        # Use expected-OCF util among unseen if available
        try:
            util340 = pair_utility_matrix(pix[gids])
        except Exception:
            util340 = np.eye(340, dtype=np.float32) * 100
        preds = []
        truths = []
        for P in P_list:
            pred_idx = (P @ util340.T).argmax(1)
            preds.append(gids[pred_idx])
            truths.append(gids)
        pred = np.concatenate(preds)
        truth = np.concatenate(truths)
        # OCF via memo if exists else skip
        try:
            memo = ExactPairOCFMemo(memo_path)
            sc = eval_ocf_closed_bank(pred, truth, pix, memo, n_workers=4)
            ocf = float(sc.mean())
        except Exception as e:
            sc = None
            ocf = float((pred == truth).mean() * 100)  # fallback identity%
            log(f"OCF fallback identity% due to {e}", "p2")
        top1 = float((pred == truth).mean())
        return {"ocf": ocf, "top1": top1, "n": len(pred)}

    # Tune on f0
    un0, W0, meta0, sp0, g0 = block_unary_and_W(0)
    grid = []
    for tau_w in (0.3, 0.6, 1.0):
        for lam_s in (0.0, 0.5, 1.0):
            for lam_c in (0.0, 0.25, 0.5):
                P = run_qap(un0, W0, meta0, tau_w, lam_s, lam_c)
                # quick metric: mean entropy / agreement with unary argmax
                agree = np.mean([float((P[b].argmax(1) == un0[b].argmax(1)).mean()) for b in range(8)])
                grid.append({"tau_w": tau_w, "lam_same": lam_s, "lam_cross": lam_c, "agree_unary": agree})
    # pick best non-zero that doesn't collapse; prefer λ>0 with high agree
    # Evaluate OCF for λ=0 anchor and best λ
    memo_t1 = REPO / "runs" / "exp76_supervised_match" / "t1_pairs0.npz"
    P_anchor = run_qap(un0, W0, meta0, 0.6, 0.0, 0.0)
    sc_anchor = score_blocks(P_anchor, g0, pix, memo_t1)
    best = None
    for tau_w in (0.3, 0.6):
        for lam_s in (0.5, 1.0):
            for lam_c in (0.0, 0.25):
                P = run_qap(un0, W0, meta0, tau_w, lam_s, lam_c)
                sc = score_blocks(P, g0, pix, memo_t1)
                row = {"tau_w": tau_w, "lam_same": lam_s, "lam_cross": lam_c, **sc}
                if best is None or sc["ocf"] > best["ocf"]:
                    best = row
    log(f"f0 anchor ocf={sc_anchor['ocf']:.3f} best={best}", "p2")

    # Frozen f4/f5
    qap_eval = {"f0_anchor": sc_anchor, "f0_best": best, "f4": {}, "f5": {}, "neg_ctrl": {}}
    for f in (4, 5):
        un, W, meta, sp, g = block_unary_and_W(f)
        P0 = run_qap(un, W, meta, 0.6, 0.0, 0.0)
        sc0 = score_blocks(P0, g, pix, memo_t1)
        Pb = run_qap(un, W, meta, best["tau_w"], best["lam_same"], best["lam_cross"])
        scb = score_blocks(Pb, g, pix, memo_t1)
        # shuffled W control
        Wsh = {k: v[np.random.default_rng(f).permutation(340)] for k, v in W.items()}
        Psh = run_qap(un, Wsh, meta, best["tau_w"], best["lam_same"], best["lam_cross"])
        scsh = score_blocks(Psh, g, pix, memo_t1)
        qap_eval[f"f{f}"] = {
            "anchor_ocf": sc0["ocf"],
            "qap_ocf": scb["ocf"],
            "delta": scb["ocf"] - sc0["ocf"],
            "neg_ctrl_ocf": scsh["ocf"],
            "neg_ctrl_delta": scsh["ocf"] - sc0["ocf"],
            "top1_qap": scb["top1"],
        }
        log(f"f{f} Δ={qap_eval[f'f{f}']['delta']:.3f} ctrlΔ={qap_eval[f'f{f}']['neg_ctrl_delta']:.3f}", "p2")

    # Public T1_R20 3-cycle from cached L79
    L79z = np.load(REPO / ".cache_tmp/exp85_refit2748/public_L79_R20.npz")
    L79 = L79z["logits"]  # 8,340,340
    # mice1 blocks 0..3, mice2 4..7 (check msi)
    msi = L79z["msi"]
    report["t1_r20"]["msi"] = msi.tolist()
    # biological W from public not available easily — use posterior affinity from L79
    Pblk = [softmax(L79[b] / 5.0, axis=1) for b in range(8)]
    def post_W(i, j):
        return np.log(Pblk[i] @ Pblk[j].T + 1e-9)

    # 3-cycle within mice1 and mice2
    def c3_blocks(idxs):
        W01 = post_W(idxs[0], idxs[1])
        W12 = post_W(idxs[1], idxs[2])
        W20 = post_W(idxs[2], idxs[0])
        return cycle3_h(hungarian_top1(W01), hungarian_top1(W12), hungarian_top1(W20))

    m1_idx = [i for i in range(8) if int(msi[i, 0]) == 0 or (msi[i] == 0).any()]
    # msi shape (8,2) — inspect
    # fallback: first 4 = mice1
    m1_idx = list(range(4))
    m2_idx = list(range(4, 8))
    c3_m1 = c3_blocks(m1_idx[:3])
    c3_m2 = c3_blocks(m2_idx[:3])
    c3_xm = cycle3_h(
        hungarian_top1(post_W(0, 4)),
        hungarian_top1(post_W(4, 1)),
        hungarian_top1(post_W(1, 0)),
    )
    # 10-vs-10 from R10a/R10b if present
    sh = {}
    p10a = REPO / ".cache_tmp/exp85_refit2748/public_L79_R10a.npy"
    p10b = REPO / ".cache_tmp/exp85_refit2748/public_L79_R10b.npy"
    if p10a.exists() and p10b.exists():
        La, Lb = np.load(p10a), np.load(p10b)
        # choices
        util = L79z["util"]
        ca = (La @ util.T).argmax(-1) if La.ndim == 3 else None
        # La might be (8,340,340)
        if La.ndim == 3:
            ca = np.array([(softmax(La[b] / 5, 1) @ util.T).argmax(1) for b in range(8)])
            cb = np.array([(softmax(Lb[b] / 5, 1) @ util.T).argmax(1) for b in range(8)])
            sh = {
                "mice1": float((ca[:4] == cb[:4]).mean()) * 100,
                "mice2": float((ca[4:] == cb[4:]).mean()) * 100,
            }
    report["t1_r20"].update(
        {
            "cycle3_mice1_pct": c3_m1,
            "cycle3_mice2_pct": c3_m2,
            "cycle3_cross_pct": c3_xm,
            "split_half_10v10": sh,
        }
    )
    report["qap"] = qap_eval
    report["wall_s"] = time.time() - t0
    save_json("probe2.json", report)
    log(f"DONE wall={report['wall_s']:.1f}s", "p2")
    return report


# ─────────────────────────────────────────────────────────────
# Probe 3 — correlated noise
# ─────────────────────────────────────────────────────────────
def probe3() -> dict:
    t0 = time.time()
    from scripts.exp69_contrastive_retrieval import (
        make_fold_splits,
        read_recording,
        ExactPairOCFMemo,
        eval_ocf_closed_bank,
        corrected_utility,
    )
    from scripts.exp32_expected_ocf import posterior, decode

    root = load_paths().official
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype("B")
    sp = make_fold_splits(img, seed=0)[0]
    ids = sp.seen_targets
    n = 2408
    blocks = json.loads((root / "catalog.json").read_text())["blocks"]
    RUNS = REPO / "runs"
    u = np.load(RUNS / "exp40_expected_utility" / "utility_f0.npy", mmap_mode="r")
    with np.load(RUNS / "exp43_matrix_completion" / "correction_f0.npz") as z:
        utility = corrected_utility(u, dict(z))
    memo = ExactPairOCFMemo(RUNS / "exp70_union_reranker" / "pairs_f0.npz")

    report = {"tag": TAG, "mice": {}}
    for mouse in ("mice1", "mice2"):
        log(f"noise spectrum {mouse}", "p3")
        raws = []
        for s in sp.train_sessions:
            e = next(x for x in blocks if x["split"] == "train" and x["mouse"] == mouse and x["session"] == s)
            raws.append(read_recording(root, e)[0][ids])  # G,4,U,25
        # stack sessions: use all 3 sessions × 4 reps; train r=0,1,2 hold r=3 per session → 7224
        Z = np.stack([window_counts(r) for r in raws], 0)  # S=3,G,R=4,U,W
        S, G, R, U, W = Z.shape
        assert (G, R) == (2408, 4)
        # Anscombe
        A = anscombe(Z)
        # within-glyph residuals on train reps 0..2
        mu = A[:, :, :3].mean(2)  # S,G,U,W
        E = A[:, :, :3] - mu[:, :, None]  # S,G,3,U,W
        Eflat = E.reshape(-1, U * W)  # S*G*3, F
        # center
        Eflat = Eflat - Eflat.mean(0)
        # PCA via SVD (top 40)
        # subsample for speed
        rng = np.random.default_rng(87)
        idx = rng.choice(len(Eflat), size=min(8000, len(Eflat)), replace=False)
        U_, S_, Vt = np.linalg.svd(Eflat[idx], full_matrices=False)
        eig = (S_ ** 2) / max(len(idx) - 1, 1)
        eig = eig / eig.sum()
        top20 = eig[:20].tolist()
        var_k = {str(k): float(eig[:k].sum()) * 100 for k in (1, 5, 10, 20, 40) if k <= len(eig)}

        # Fit noise cov on train: diagonal + low-rank
        F = U * W
        # Ledoit-Wolf on subsample
        lw = LedoitWolf().fit(Eflat[idx])
        Sigma_lw = lw.covariance_

        # Practical scoring: whitened cosine / Mahalanobis to prototypes
        # Prototypes from train reps 0..2 mean across sessions
        proto = A[:, :, :3].mean(2).mean(0)  # G,U,W  (mean over sessions)
        proto_f = proto.reshape(G, F)
        # Queries: holdout rep 3 each session
        q = A[:, :, 3].reshape(S * G, F)  # 7224,F
        truth = np.tile(np.arange(G), S)

        def scores_for(K, use_lw=False):
            if use_lw:
                # whiten with LW
                # eigendecompose Sigma_lw
                ew, Ev = np.linalg.eigh(Sigma_lw)
                ew = np.maximum(ew, 1e-4)
                Wht = Ev * (1.0 / np.sqrt(ew)) @ Ev.T
                qp = (q - q.mean(0)) @ Wht.T
                pp = (proto_f - proto_f.mean(0)) @ Wht.T
            elif K == 0:
                d = np.std(Eflat[idx], axis=0) + 1e-3
                qp = (q - q.mean(0)) / d
                pp = (proto_f - proto_f.mean(0)) / d
            else:
                d = np.var(Eflat[idx], axis=0) + 1e-3
                Vk = Vt[:K].T  # F,K
                # project out top-K noise subspace then diagonal-whiten residual
                q0 = q - q.mean(0)
                p0 = proto_f - proto_f.mean(0)
                q0 = q0 - (q0 @ Vk) @ Vk.T
                p0 = p0 - (p0 @ Vk) @ Vk.T
                qp = q0 / np.sqrt(d)
                pp = p0 / np.sqrt(d)
            # cosine / neg mahalanobis ≈ whitened cosine
            qp = qp / np.maximum(np.linalg.norm(qp, axis=1, keepdims=True), 1e-8)
            pp = pp / np.maximum(np.linalg.norm(pp, axis=1, keepdims=True), 1e-8)
            return qp @ pp.T  # 7224, 2408

        standalone = {}
        for key, Kw, lw in [
            ("K0", 0, False),
            ("K1", 1, False),
            ("K5", 5, False),
            ("K10", 10, False),
            ("K20", 20, False),
            ("LW", 0, True),
        ]:
            Smat = scores_for(Kw, use_lw=lw)
            top1 = float((Smat.argmax(1) == truth).mean())
            r100 = float((np.argsort(-Smat, 1)[:, :100] == truth[:, None]).any(1).mean())
            standalone[key] = {"top1": top1 * 100, "r100": r100 * 100}
            log(f"{mouse} {key} top1={top1*100:.2f} r100={r100*100:.2f}", "p3")

        # Fuse with exp70 logits: load stored pred scores — use Smat as extra evidence
        # Reconstruct a simple baseline LL from K0 and fuse w with exp70 revised via cached blocks
        cache_p = CACHE / f"exp70_revised0_f0_{mouse}.npz"
        if cache_p.exists():
            z = np.load(cache_p)
            # 3 blocks × 2408 — align with S*G ordering (session-major)
            P70 = np.concatenate([z[f"b{i}"] for i in range(3)], 0)  # 7224,2408
        else:
            # fallback: per-block Sinkhorn posterior of K0 scores
            S0 = scores_for(0)
            P70 = np.concatenate([posterior(S0[i * G : (i + 1) * G], 0.5) for i in range(S)], 0)

        # stored OCF
        z70 = np.load(RUNS / "exp70_union_reranker" / f"f0_{mouse}.npz")
        base_ocf = float(z70["score"].mean())

        fuse_table = {}
        best_fuse = {"w": 0, "ocf": base_ocf, "name": "w0"}
        candidates = [("K10", scores_for(10, False)), ("LW", scores_for(0, True)), ("K1", scores_for(1, False))]
        for name, Smat in candidates:
            Pn = np.concatenate(
                [posterior(Smat[i * G : (i + 1) * G].astype(np.float64), 0.5) for i in range(S)], 0
            )
            for w in (0.0, 0.15, 0.30, 0.50):
                Pf = (1 - w) * P70 + w * Pn
                Pf = Pf / Pf.sum(1, keepdims=True)
                pred = ids[(Pf @ utility.T).argmax(1)]
                sc = eval_ocf_closed_bank(pred, np.tile(ids, 3), pix, memo, n_workers=4)
                ocf = float(sc.mean())
                fuse_table[f"{name}_w{w}"] = ocf
                if ocf > best_fuse["ocf"]:
                    best_fuse = {"w": w, "ocf": ocf, "name": name}
            log(f"{mouse} fuse {name} best so far {best_fuse}", "p3")

        report["mice"][mouse] = {
            "top20_eig_ratio": top20,
            "var_pct_by_K": var_k,
            "standalone": standalone,
            "exp70_base_ocf": base_ocf,
            "fuse_table": fuse_table,
            "best_fuse": best_fuse,
        }
    report["wall_s"] = time.time() - t0
    save_json("probe3.json", report)
    log(f"DONE wall={report['wall_s']:.1f}s", "p3")
    return report


# ─────────────────────────────────────────────────────────────
# Probe 4 — chronology + 30kHz
# ─────────────────────────────────────────────────────────────
def probe4() -> dict:
    t0 = time.time()
    from scripts.exp69_contrastive_retrieval import (
        make_fold_splits,
        read_recording,
        ExactPairOCFMemo,
        eval_ocf_closed_bank,
        corrected_utility,
    )
    from scripts.exp32_expected_ocf import posterior

    root = load_paths().official
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype("B")
    sp = make_fold_splits(img, seed=0)[0]
    ids = sp.seen_targets
    n = 2408
    blocks = json.loads((root / "catalog.json").read_text())["blocks"]
    RUNS = REPO / "runs"
    u = np.load(RUNS / "exp40_expected_utility" / "utility_f0.npy", mmap_mode="r")
    with np.load(RUNS / "exp43_matrix_completion" / "correction_f0.npz") as z:
        utility = corrected_utility(u, dict(z))
    memo = ExactPairOCFMemo(RUNS / "exp70_union_reranker" / "pairs_f0.npz")

    def trial_rate_series(npz_path, n_units):
        z = np.load(npz_path)
        sample_ids = z["sample_ids"]
        group_ptr = z["group_ptr"]
        trial_ptr = z["trial_ptr"]
        spike_samples = z["spike_samples"]
        unit_index = z["unit_index"]
        n_trials = len(sample_ids)
        rates = np.zeros(n_trials, np.float64)
        # total spikes per trial via trial_ptr
        # trial_ptr length n_trials+1? check
        if len(trial_ptr) == n_trials + 1:
            for t in range(n_trials):
                a, b = int(trial_ptr[t]), int(trial_ptr[t + 1])
                rates[t] = b - a
        else:
            # group_ptr based
            for t in range(n_trials):
                a, b = int(group_ptr[t]), int(group_ptr[t + 1])
                rates[t] = b - a
        # PC1 of unit rates — subsample
        # parse sample_id integers
        def sid_int(s):
            s = str(s)
            digits = "".join(ch for ch in s if ch.isdigit())
            return int(digits) if digits else 0

        sid_num = np.array([sid_int(s) for s in sample_ids])
        return rates, sid_num, sample_ids, spike_samples, unit_index, trial_ptr, group_ptr, n_trials

    def acf(x, lags):
        x = x - x.mean()
        denom = np.dot(x, x) + 1e-12
        return {int(l): float(np.dot(x[:-l], x[l:]) / denom) if l < len(x) else 0.0 for l in lags}

    files = [
        ("train_m1_s1", root / "train/mice1/session1.npz", 134),
        ("train_m2_s1", root / "train/mice2/session1.npz", 78),
        ("test_t2_m1_s5", root / "test/task2/mice1/session5.npz", 134),
        ("test_t2_m2_s5", root / "test/task2/mice2/session5.npz", 78),
        ("test_t3_m1_s1", root / "test/task3/mice1/session1.npz", 134),
        ("test_t3_m2_s1", root / "test/task3/mice2/session1.npz", 78),
    ]
    lags = [1, 2, 5, 20]
    chrono = {}
    for name, path, nu in files:
        if not path.exists():
            chrono[name] = {"missing": True}
            continue
        rates, sid_num, *_rest = trial_rate_series(path, nu)
        nN = len(rates)
        null = 2 / np.sqrt(nN)
        row_acf = acf(rates, lags)
        order = np.argsort(sid_num)
        sid_acf = acf(rates[order], lags)
        # shuffle null
        rng = np.random.default_rng(abs(hash(name)) % (2**31))
        sh = rates.copy()
        rng.shuffle(sh)
        sh_acf = acf(sh, lags)
        chrono[name] = {
            "N": nN,
            "null_2_over_sqrtN": null,
            "row_order_acf": row_acf,
            "sample_id_sorted_acf": sid_acf,
            "shuffle_acf": sh_acf,
            "row_lag1_gt_0.05": row_acf[1] > 0.05,
            "sid_lag1_gt_0.05": sid_acf[1] > 0.05,
        }
        log(f"{name} row_lag1={row_acf[1]:.4f} sid_lag1={sid_acf[1]:.4f} null±{null:.4f}", "p4")

    # 4B 30kHz features on T3 fold-0
    def extract_fine(mouse):
        e = next(
            x
            for x in blocks
            if x["split"] == "train" and x["mouse"] == mouse and x["session"] == sp.train_sessions[0]
        )
        # Load all 3 train sessions raw spikes for fold glyphs — heavy; use binned raw from read_recording + spike path
        # Faster: use 1ms-binned raw already in read_recording (25 bins × 10ms = 250ms) approximation for latency
        # True spike_samples path:
        feats = []
        labels_rep = []
        for s in sp.train_sessions:
            path = root / "train" / mouse / f"{s}.npz"
            z = np.load(path)
            sample_ids = z["sample_ids"]
            target = z["target"]
            trial_ptr = z["trial_ptr"]
            spike_samples = z["spike_samples"]
            unit_index = z["unit_index"]
            U = 134 if mouse == "mice1" else 78
            # map target→rows for ids; each glyph has 4 reps
            # Build index of trials whose target in ids
            id_set = set(map(int, ids))
            # group trials by target
            from collections import defaultdict

            by_t = defaultdict(list)
            for ti, tgt in enumerate(target):
                if int(tgt) in id_set:
                    by_t[int(tgt)].append(ti)
            # features per (glyph, rep)
            # precompute trial spike lists
            G = len(ids)
            # latency, com, burst, early 5ms bins
            lat = np.full((G, 4, U), np.nan, np.float64)
            com = np.full((G, 4, U), np.nan, np.float64)
            burst = np.zeros((G, 4, U), np.float64)
            early = np.zeros((G, 4, U, 16), np.float64)
            for gi, gid in enumerate(ids):
                trials = by_t.get(int(gid), [])[:4]
                for ri, ti in enumerate(trials):
                    a, b = int(trial_ptr[ti]), int(trial_ptr[ti + 1])
                    ss = spike_samples[a:b]
                    uu = unit_index[a:b]
                    # ms = sample/30
                    for u in range(U):
                        m = uu == u
                        if not np.any(m):
                            continue
                        sm = ss[m].astype(np.float64) / 30.0  # ms
                        # first spike in [15,180]
                        in_win = sm[(sm >= 15) & (sm <= 180)]
                        if len(in_win):
                            lat[gi, ri, u] = in_win[0]
                        in_com = sm[(sm >= 15) & (sm <= 250)]
                        if len(in_com):
                            com[gi, ri, u] = in_com.mean()
                        # bursts ISI<4
                        if len(sm) >= 2:
                            isi = np.diff(np.sort(sm))
                            burst[gi, ri, u] = np.sum(isi < 4.0)
                        # early 20-100ms in 5ms bins
                        for bi in range(16):
                            lo = 20 + bi * 5
                            hi = lo + 5
                            early[gi, ri, u, bi] = np.sum((sm >= lo) & (sm < hi))
            # impute latency/com with unit median
            for arr in (lat, com):
                for u in range(U):
                    med = np.nanmedian(arr[:, :, u])
                    if not np.isfinite(med):
                        med = 50.0
                    nan = ~np.isfinite(arr[:, :, u])
                    arr[:, :, u][nan] = med
            feat = np.concatenate(
                [
                    lat.reshape(G, 4, -1),
                    com.reshape(G, 4, -1),
                    burst.reshape(G, 4, -1),
                    early.reshape(G, 4, -1),
                ],
                -1,
            )
            feats.append(feat)
            log(f"fine {mouse} {s} done shape={feat.shape}", "p4")
        return np.stack(feats, 0)  # S,G,4,F

    fine_report = {}
    for mouse in ("mice1", "mice2"):
        log(f"30kHz extract {mouse} (may take ~1-2min)…", "p4")
        try:
            feat = extract_fine(mouse)  # S,G,4,F
        except Exception as e:
            fine_report[mouse] = {"error": str(e)}
            log(f"fine fail {mouse}: {e}", "p4")
            continue
        S, G, R, F = feat.shape
        # train reps 0..2 → proto; hold 3
        proto = feat[:, :, :3].mean(2).mean(0)  # G,F
        q = feat[:, :, 3].reshape(S * G, F)
        truth = np.tile(np.arange(G), S)
        # shrinkage-LDA-ish: center, diag-whiten, cosine
        q0 = q - q.mean(0)
        p0 = proto - proto.mean(0)
        d = np.std(np.concatenate([feat[:, :, :3].reshape(-1, F)], 0), 0) + 1e-3
        qw = q0 / d
        pw = p0 / d
        qw = qw / np.maximum(np.linalg.norm(qw, 1, keepdims=True), 1e-8)
        pw = pw / np.maximum(np.linalg.norm(pw, 1, keepdims=True), 1e-8)
        Smat = qw @ pw.T
        top1 = float((Smat.argmax(1) == truth).mean()) * 100
        r100 = float((np.argsort(-Smat, 1)[:, :100] == truth[:, None]).any(1).mean()) * 100
        # fuse with exp70
        z70 = np.load(RUNS / "exp70_union_reranker" / f"f0_{mouse}.npz")
        base_ocf = float(z70["score"].mean())
        cache_p = CACHE / f"exp70_revised0_f0_{mouse}.npz"
        if cache_p.exists():
            zz = np.load(cache_p)
            P70 = np.concatenate([zz[f"b{i}"] for i in range(3)], 0)
        else:
            P70 = None
        fuse = {"w0": base_ocf}
        if P70 is not None:
            Pn = posterior(Smat.astype(np.float64), 0.5)
            for w in (0.1, 0.2, 0.3):
                Pf = (1 - w) * P70 + w * Pn
                Pf /= Pf.sum(1, keepdims=True)
                pred = ids[(Pf @ utility.T).argmax(1)]
                sc = eval_ocf_closed_bank(pred, np.tile(ids, 3), pix, memo, n_workers=4)
                fuse[f"w{w}"] = float(sc.mean())
        fine_report[mouse] = {
            "standalone_top1": top1,
            "standalone_r100": r100,
            "exp70_base_ocf": base_ocf,
            "fuse_ocf": fuse,
            "best_delta": max(fuse.values()) - base_ocf,
        }
        log(f"{mouse} fine top1={top1:.2f} r100={r100:.2f} Δ={fine_report[mouse]['best_delta']:.3f}", "p4")

    # Optional rolling detrend if lag1>0.05 on train
    detrend = {}
    if chrono.get("train_m1_s1", {}).get("row_lag1_gt_0.05"):
        detrend["note"] = "lag1>0.05 detected — rolling detrend skipped in fast audit (flag for follow-up)"
    report = {"tag": TAG, "chronology": chrono, "fine_30khz": fine_report, "detrend": detrend, "wall_s": time.time() - t0}
    save_json("probe4.json", report)
    log(f"DONE wall={report['wall_s']:.1f}s", "p4")
    return report


# ─────────────────────────────────────────────────────────────
# Aggregate
# ─────────────────────────────────────────────────────────────
def implied_lb(delta_task_ocf: float) -> float:
    """Equal-mean final: one task Δ contributes Δ/3 to LB."""
    return delta_task_ocf / 3.0


def verdict(delta, z, neg_ctrl_delta, breakthrough=1.5, promising=0.4) -> str:
    if neg_ctrl_delta is not None and neg_ctrl_delta > 0.5 * max(delta, 0):
        return "DEAD"
    if delta >= breakthrough and (z is None or z >= 2.5):
        return "BREAKTHROUGH"
    if delta >= promising and (z is None or z >= 1.5):
        return "PROMISING"
    if delta > 0.15 and (z is None or z >= 1.0):
        return "PROMISING"
    return "DEAD"


def aggregate() -> dict:
    p1 = json.loads((OUT / "probe1.json").read_text()) if (OUT / "probe1.json").exists() else {}
    p2 = json.loads((OUT / "probe2.json").read_text()) if (OUT / "probe2.json").exists() else {}
    p3 = json.loads((OUT / "probe3.json").read_text()) if (OUT / "probe3.json").exists() else {}
    p4 = json.loads((OUT / "probe4.json").read_text()) if (OUT / "probe4.json").exists() else {}

    rows = []
    # Probe 1A
    if p1:
        mice = p1.get("probe1a_task3", {}).get("mice", {})
        if mice:
            d = np.mean([mice[m]["delta_ocf"] for m in mice])
            z = np.mean([mice[m]["paired_z_glyph"]["z"] for m in mice])
            base = np.mean([mice[m]["base_ocf"] for m in mice])
            best = np.mean([mice[m]["sinkhorn_ocf"] for m in mice])
            rows.append(
                {
                    "probe": "1A_sinkhorn_T3",
                    "target_task": "task3",
                    "baseline_ocf": base,
                    "best_cand_ocf": best,
                    "delta_ocf": d,
                    "paired_z": z,
                    "neg_ctrl_delta": None,
                    "top1_or_r100_delta": None,
                    "implied_LB_delta": implied_lb(d),
                    "verdict": verdict(d, z, None),
                }
            )
        b = p1.get("probe1b_task2", {}).get("mice", {})
        if b:
            d = np.mean([b[m]["sinkhorn_em_3step"]["delta"] for m in b])
            z = np.mean([b[m]["sinkhorn_em_3step"]["paired_z"]["z"] for m in b])
            neg = np.mean([b[m]["shuffled_ctrl"]["delta"] for m in b])
            base = np.mean([b[m]["exp76"]["ocf"] for m in b])
            best = np.mean([b[m]["sinkhorn_em_3step"]["ocf"] for m in b])
            t1d = np.mean([b[m]["sinkhorn_em_3step"]["top1"] - b[m]["exp76"]["top1"] for m in b])
            rows.append(
                {
                    "probe": "1B_sinkhorn_em_T2",
                    "target_task": "task2",
                    "baseline_ocf": base,
                    "best_cand_ocf": best,
                    "delta_ocf": d,
                    "paired_z": z,
                    "neg_ctrl_delta": neg,
                    "top1_or_r100_delta": t1d,
                    "implied_LB_delta": implied_lb(d),
                    "verdict": verdict(d, z, neg),
                }
            )

    if p2:
        q = p2.get("qap", {})
        deltas = [q.get("f4", {}).get("delta"), q.get("f5", {}).get("delta")]
        deltas = [d for d in deltas if d is not None]
        negd = [q.get("f4", {}).get("neg_ctrl_delta"), q.get("f5", {}).get("neg_ctrl_delta")]
        negd = [d for d in negd if d is not None]
        if deltas:
            d = float(np.mean(deltas))
            base = float(np.mean([q.get("f4", {}).get("anchor_ocf", 0), q.get("f5", {}).get("anchor_ocf", 0)]))
            best = base + d
            neg = float(np.mean(negd)) if negd else None
            rows.append(
                {
                    "probe": "2_T1_8block_QAP",
                    "target_task": "task1",
                    "baseline_ocf": base,
                    "best_cand_ocf": best,
                    "delta_ocf": d,
                    "paired_z": None,
                    "neg_ctrl_delta": neg,
                    "top1_or_r100_delta": None,
                    "implied_LB_delta": implied_lb(d),
                    "verdict": verdict(d, None, neg),
                }
            )

    if p3:
        mice = p3.get("mice", {})
        if mice:
            d = np.mean([mice[m]["best_fuse"]["ocf"] - mice[m]["exp70_base_ocf"] for m in mice])
            base = np.mean([mice[m]["exp70_base_ocf"] for m in mice])
            best = base + d
            r100d = np.mean(
                [
                    mice[m]["standalone"].get("K10", {}).get("r100", 0)
                    - mice[m]["standalone"].get("K0", {}).get("r100", 0)
                    for m in mice
                ]
            )
            rows.append(
                {
                    "probe": "3_corr_noise_T3",
                    "target_task": "task3",
                    "baseline_ocf": base,
                    "best_cand_ocf": best,
                    "delta_ocf": d,
                    "paired_z": None,
                    "neg_ctrl_delta": None,
                    "top1_or_r100_delta": r100d,
                    "implied_LB_delta": implied_lb(d),
                    "verdict": verdict(d, None, None),
                }
            )

    if p4:
        fine = p4.get("fine_30khz", {})
        if fine and all("best_delta" in fine[m] for m in fine if "error" not in fine[m]):
            ms = [m for m in fine if "best_delta" in fine[m]]
            d = float(np.mean([fine[m]["best_delta"] for m in ms]))
            base = float(np.mean([fine[m]["exp70_base_ocf"] for m in ms]))
            r100d = float(np.mean([fine[m]["standalone_r100"] for m in ms]))
            rows.append(
                {
                    "probe": "4_30kHz_timing_T3",
                    "target_task": "task3",
                    "baseline_ocf": base,
                    "best_cand_ocf": base + d,
                    "delta_ocf": d,
                    "paired_z": None,
                    "neg_ctrl_delta": None,
                    "top1_or_r100_delta": r100d,
                    "implied_LB_delta": implied_lb(d),
                    "verdict": verdict(d, None, None, promising=0.3),
                }
            )

    # diagnostics blurb
    diag = {}
    if p1:
        ca = p1.get("code_audit", {})
        diag["probe1"] = {
            "already_sinkhorn": True,
            "detail": ca.get("verdict"),
            "1a": p1.get("probe1a_task3", {}).get("mice"),
            "1b_em": {m: p1.get("probe1b_task2", {}).get("mice", {}).get(m) for m in ("mice1", "mice2")},
        }
    if p2:
        diag["probe2"] = {
            "ctrl_same_r4": p2.get("ctrl_same_r4"),
            "qap": p2.get("qap"),
            "t1_r20": p2.get("t1_r20"),
        }
    if p3:
        diag["probe3"] = {
            m: {
                "var_pct_by_K": p3["mice"][m]["var_pct_by_K"],
                "standalone": p3["mice"][m]["standalone"],
                "best_fuse": p3["mice"][m]["best_fuse"],
            }
            for m in p3.get("mice", {})
        }
    if p4:
        diag["probe4"] = {
            "chronology_lag1": {
                k: {
                    "row": v.get("row_order_acf", {}).get(1),
                    "sid": v.get("sample_id_sorted_acf", {}).get(1),
                }
                for k, v in p4.get("chronology", {}).items()
                if isinstance(v, dict) and "row_order_acf" in v
            },
            "fine": p4.get("fine_30khz"),
        }

    final = {
        "experiment": "EXP87_60PLUS_AUDIT",
        "ALLOW_KAGGLE_SUBMIT": False,
        "tag": TAG,
        "headroom_table": rows,
        "diagnostics": diag,
        "probe_walls": {
            "p1": p1.get("wall_s"),
            "p2": p2.get("wall_s"),
            "p3": p3.get("wall_s"),
            "p4": p4.get("wall_s"),
        },
    }
    save_json("AUDIT_REPORT.json", final)
    return final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", default="all", choices=["0", "1", "2", "3", "4", "all", "agg"])
    args = ap.parse_args()
    torch = None
    if args.probe in ("1", "all"):
        import torch as _torch

        _torch.set_num_threads(4)

    if args.probe == "0":
        code_audit()
    elif args.probe == "1":
        probe1()
    elif args.probe == "2":
        probe2()
    elif args.probe == "3":
        probe3()
    elif args.probe == "4":
        probe4()
    elif args.probe == "agg":
        aggregate()
    else:
        # isolated checkpoints: run sequentially but each saves independently
        code_audit()
        try:
            probe1()
        except Exception as e:
            log(f"PROBE1 FAIL: {e}", "p1")
            save_json("probe1_error.json", {"error": str(e)})
        try:
            probe2()
        except Exception as e:
            log(f"PROBE2 FAIL: {e}", "p2")
            save_json("probe2_error.json", {"error": str(e)})
        try:
            probe3()
        except Exception as e:
            log(f"PROBE3 FAIL: {e}", "p3")
            save_json("probe3_error.json", {"error": str(e)})
        try:
            probe4()
        except Exception as e:
            log(f"PROBE4 FAIL: {e}", "p4")
            save_json("probe4_error.json", {"error": str(e)})
        aggregate()


if __name__ == "__main__":
    main()
