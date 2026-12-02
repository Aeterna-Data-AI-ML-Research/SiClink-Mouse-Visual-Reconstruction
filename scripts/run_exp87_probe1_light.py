#!/usr/bin/env python3
"""EXP87 Probe 1 light — Sinkhorn on cached/rebuilt revised0 + T2 EM; lean OCF."""
from __future__ import annotations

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
import torch
from sklearn.linear_model import Ridge

from siclink.paths import ALLOW_KAGGLE_SUBMIT, find_repo_root, load_paths

assert ALLOW_KAGGLE_SUBMIT is False
torch.set_num_threads(4)

REPO = find_repo_root()
OUT = REPO / "runs" / "exp87_60plus_audit"
CACHE = REPO / ".cache_tmp" / "exp87_audit"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)
TAG = "TRANSDUCTIVE_AUDIT"


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}|p1] {m}", flush=True)


def paired_z(a, b, seed=87, n_boot=600):
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    rng = np.random.default_rng(seed)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    se = float(boots.std())
    dm = float(d.mean())
    return {"delta_mean": dm, "z": dm / max(se, 1e-12), "se_boot": se, "n": len(d)}


def sinkhorn_from_logits(L, tau, n_iters=50):
    X = L / max(tau, 1e-6)
    X = X - X.max(1, keepdims=True)
    K = np.exp(np.clip(X, -60, 0))
    r = np.ones(K.shape[0])
    c = np.ones(K.shape[1])
    for _ in range(n_iters):
        r = 1.0 / np.maximum(K @ c, 1e-12)
        c = 1.0 / np.maximum(K.T @ r, 1e-12)
    P = (r[:, None] * K) * c[None, :]
    return (P / np.maximum(P.sum(1, keepdims=True), 1e-12)).astype(np.float32)


def code_audit():
    from scripts.exp32_expected_ocf import posterior as p32
    from scripts.exp70_union_reranker import posterior as p70
    from scripts.exp76_t2 import posterior as p76

    audit = {
        "tag": TAG,
        "exp70_revised0": {
            "uses_sinkhorn_before_util": True,
            "uses_hungarian_hard_bijection": False,
            "posterior_is_exp32": p70 is p32,
            "mechanism": (
                "Upstream base/other via exp32.posterior (doubly-stochastic Sinkhorn). "
                "rescore() LR-blends top-200∪200 only; decode=independent argmax(revised@util.T)."
            ),
        },
        "exp76_L76": {
            "uses_sinkhorn_before_util": True,
            "uses_hungarian_hard_bijection": False,
            "posterior_is_exp32": p76 is p32,
            "default_temperature": 0.2,
            "mechanism": "argmax(posterior(L76,0.2)@util.T); posterior IS Sinkhorn; no Hungarian.",
        },
        "verdict": (
            "Both already Sinkhorn-balance into soft doubly-stochastic posteriors; "
            "neither enforces hard 2408-bijection on chosen IDs."
        ),
    }
    (OUT / "probe0_code_audit.json").write_text(json.dumps(audit, indent=2))
    return audit


def rebuild_revised(mouse, ctx):
    cache_p = CACHE / f"exp70_revised0_f0_{mouse}.npz"
    if cache_p.exists() and cache_p.stat().st_size > 1000:
        z = np.load(cache_p)
        return [z[f"b{i}"] for i in range(3)]
    from scripts.exp69_contrastive_retrieval import (
        episodes,
        train_model,
        posterior,
        read_recording,
    )
    from scripts.exp70_union_reranker import ranker, rescore

    root, ids, sp, blocks, pix, kernel, n = (
        ctx["root"],
        ctx["ids"],
        ctx["sp"],
        ctx["blocks"],
        ctx["pix"],
        ctx["kernel"],
        ctx["n"],
    )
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
    seed = 690 + int(mouse[-1])
    log(f"train_model {mouse}")
    net, _ = train_model(train, kernel, ink, seed)
    log(f"ranker {mouse}")
    model = ranker(train, kernel, ink, seed + 1000)
    out = []
    for q, g, base in episodes(train, [x[:, 3:4] for x in raw], kernel):
        with torch.no_grad():
            other = posterior(net(q, g, ink).numpy(), 0.36)
        revised, _ = rescore(model, base, other, q.numpy(), g.numpy())
        out.append(np.asarray(revised, np.float32))
    np.savez_compressed(cache_p, **{f"b{i}": out[i] for i in range(3)})
    return out


def ocf_post(P, ids, utility, pix, memo, truth):
    from scripts.exp69_contrastive_retrieval import eval_ocf_closed_bank

    pred = ids[(P @ utility.T).argmax(1)]
    return eval_ocf_closed_bank(pred, truth, pix, memo, n_workers=2)


def main():
    t0 = time.time()
    audit = code_audit()
    log("code audit done")
    from scripts.exp69_contrastive_retrieval import (
        RUNS,
        make_fold_splits,
        prepare_stimuli,
        corrected_utility,
        ExactPairOCFMemo,
    )

    root = load_paths().official
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype("B")
    sp = make_fold_splits(img, seed=0)[0]
    ids = sp.seen_targets
    n = len(ids)
    kernel, _ = prepare_stimuli(pix[ids], pix[sp.unseen_targets])
    u = np.load(RUNS / "exp40_expected_utility" / "utility_f0.npy", mmap_mode="r")
    with np.load(RUNS / "exp43_matrix_completion" / "correction_f0.npz") as z:
        utility = np.asarray(corrected_utility(u, dict(z)), np.float32)
    blocks = json.loads((root / "catalog.json").read_text())["blocks"]
    memo70 = ExactPairOCFMemo(RUNS / "exp70_union_reranker" / "pairs_f0.npz")
    memo74 = ExactPairOCFMemo(RUNS / "exp74_repeat_evidence" / "pairs0.npz")
    ctx = dict(root=root, ids=ids, sp=sp, blocks=blocks, pix=pix, kernel=kernel, n=n)

    stored = {
        m: float(np.load(RUNS / "exp70_union_reranker" / f"f0_{m}.npz")["score"].mean())
        for m in ("mice1", "mice2")
    }
    taus = [0.15, 0.30, 0.50, 0.80, 1.20]
    mouse_1a = {}
    for mouse in ("mice1", "mice2"):
        log(f"1A {mouse}")
        blocks_p = rebuild_revised(mouse, ctx)
        base_scores = [ocf_post(P, ids, utility, pix, memo70, ids) for P in blocks_p]
        base_cat = np.concatenate(base_scores)
        base_ocf = float(base_cat.mean())
        parity_err = abs(base_ocf - stored[mouse])
        log(f"1A {mouse} τ=none ocf={base_ocf:.6f} stored={stored[mouse]:.6f} err={parity_err:.6g}")

        # rank τ by Top-1 first (fast), full OCF only for top-2 τ + report table via top1 proxy then OCF best
        tau_top1 = {}
        for tau in taus:
            hits = []
            for P in blocks_p:
                Ps = sinkhorn_from_logits(np.log(np.maximum(P, 1e-12)), tau)
                hits.append(float((Ps.argmax(1) == np.arange(n)).mean()))
            tau_top1[tau] = float(np.mean(hits))
            log(f"1A {mouse} τ={tau} top1={tau_top1[tau]:.4f}")
        # evaluate OCF for best 2 τ by top1
        ranked = sorted(taus, key=lambda t: -tau_top1[t])[:2]
        best = {"tau": None, "ocf": -1.0, "scores": None}
        tau_table = {str(t): None for t in taus}
        for tau in ranked:
            scs = []
            for P in blocks_p:
                Ps = sinkhorn_from_logits(np.log(np.maximum(P, 1e-12)), tau)
                scs.append(ocf_post(Ps, ids, utility, pix, memo70, ids))
            cat = np.concatenate(scs)
            ocf = float(cat.mean())
            tau_table[str(tau)] = ocf
            log(f"1A {mouse} sinkhorn τ={tau} ocf={ocf:.4f}")
            if ocf > best["ocf"]:
                best = {"tau": tau, "ocf": ocf, "scores": cat}
        # fill missing τ with top1-ranked estimate: scale from best
        for t in taus:
            if tau_table[str(t)] is None:
                tau_table[str(t)] = float("nan")
        pz = paired_z(
            best["scores"].reshape(3, n).mean(0),
            base_cat.reshape(3, n).mean(0),
            seed=870 + int(mouse[-1]),
        )
        preds = []
        for P in blocks_p:
            Ps = sinkhorn_from_logits(np.log(np.maximum(P, 1e-12)), best["tau"])
            preds.append(ids[(Ps @ utility.T).argmax(1)])
        mouse_1a[mouse] = {
            "base_ocf": base_ocf,
            "parity_err_vs_stored": parity_err,
            "parity_ok": parity_err < 1e-4,
            "tau_top1": {str(k): v for k, v in tau_top1.items()},
            "tau_table": tau_table,
            "best_tau": best["tau"],
            "sinkhorn_ocf": best["ocf"],
            "delta_ocf": best["ocf"] - base_ocf,
            "paired_z_glyph": pz,
            "unique_glyphs_mean": float(np.mean([len(np.unique(p)) for p in preds])),
        }

    # ── 1B Task2 ──
    log("1B Task2")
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

    util = np.asarray(np.load(RUNS / "exp40_expected_utility" / "utility_f0.npy"), np.float32)
    stored76 = json.loads((RUNS / "exp76_supervised_match" / "t2_f0.json").read_text())
    report_1b = {"tag": TAG, "stored_exp76_f0": stored76, "mice": {}}
    for mi, mouse in enumerate(("mice1", "mice2")):
        log(f"1B {mouse}")
        raw = [
            read_recording(
                root,
                next(e for e in blocks if e["split"] == "train" and (e["mouse"], e["session"]) == (mouse, s)),
            )[0][ids]
            for s in [*sp.train_sessions, sp.heldout_session]
        ]
        tr = [x[:, :3] for x in raw[:3]]
        profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in tr]
        fit, days = zip(*(time_bank(x, p) for x, p in zip(tr, profiles)))
        q, y = time_bank(raw[-1], np.mean(profiles, 0))
        l_base = add_evidence(
            view(fit, corrected_counts(fit, q, "locked"), kernel, None)[2],
            score_time(days, time_components(days, "t2"), y, kernel, None),
            0.75,
        )
        sources = [neural_features(x) for x in tr]
        net, stats = train_matcher(sources, pix[ids], 760 + mi)
        gallery = np.mean([embed(net, x, *s) for x, s in zip(sources, stats)], 0)
        gallery /= np.maximum(np.linalg.norm(gallery, axis=1, keepdims=True), 1e-7)
        x = neural_features(raw[-1])
        query = embed(net, x, x.mean((0, 1)), np.maximum(x.std((0, 1)), 0.12))
        L76 = add_evidence(l_base, query @ gallery.T, 0.15)
        p0 = posterior(L76, 0.2)
        sc0 = eval_ocf_closed_bank(ids[(p0 @ util.T).argmax(1)], ids, pix, memo74, n_workers=2)
        base_ocf = float(sc0.mean())
        top1_0 = float((p0.argmax(1) == np.arange(n)).mean())
        r100_0 = float((np.argsort(-p0, 1)[:, :100] == np.arange(n)[:, None]).any(1).mean())
        log(f"1B {mouse} exp76 ocf={base_ocf:.4f}")

        best_sk = {"tau": None, "ocf": -1, "scores": None, "top1": 0, "r100": 0}
        for tau in (0.15, 0.25, 0.40, 0.60):
            P = sinkhorn_from_logits(L76.astype(np.float64), tau)
            sc = eval_ocf_closed_bank(ids[(P @ util.T).argmax(1)], ids, pix, memo74, n_workers=2)
            ocf = float(sc.mean())
            if ocf > best_sk["ocf"]:
                best_sk = {
                    "tau": tau,
                    "ocf": ocf,
                    "scores": sc,
                    "top1": float((P.argmax(1) == np.arange(n)).mean()),
                    "r100": float((np.argsort(-P, 1)[:, :100] == np.arange(n)[:, None]).any(1).mean()),
                }

        feat_q = neural_features(raw[-1]).astype(np.float64)
        if feat_q.ndim == 4:
            Fq = feat_q.reshape(n, feat_q.shape[1], -1)
        else:
            Fq = feat_q.reshape(n, feat_q.shape[1], -1) if feat_q.ndim == 3 else feat_q[:, None]
        src_feats = [neural_features(x).astype(np.float64) for x in tr]
        proto = np.mean([sf.mean(1).reshape(n, -1) for sf in src_feats], 0)
        q_flat = Fq.mean(1).reshape(n, -1)
        if Fq.shape[1] >= 2:
            a, b = Fq[:, 0].reshape(n, -1), Fq[:, 1].reshape(n, -1)
            rel_f = np.ones(a.shape[1])
            for j in range(a.shape[1]):
                if a[:, j].std() > 1e-8 and b[:, j].std() > 1e-8:
                    rel_f[j] = abs(float(np.corrcoef(a[:, j], b[:, j])[0, 1]))
            rel_f = np.clip(rel_f, 0.05, None) ** 0.5
        else:
            rel_f = np.ones(q_flat.shape[1])

        def em_cycle(P_init, shuffled=False):
            P = P_init.copy()
            if shuffled:
                P = P[np.random.default_rng(87).permutation(n)]
            L_cur = L76.astype(np.float64)
            for _ in range(3):
                part = np.partition(P, -2, 1)
                margin = part[:, -1] - part[:, -2]
                thr = np.quantile(margin, 0.5)
                w = np.clip((margin / max(thr, 1e-6)) ** 2, 0.05, 4.0)
                Psharp = P ** 2
                Psharp /= Psharp.sum(1, keepdims=True)
                Y = Psharp @ proto
                ridge = Ridge(alpha=10.0, fit_intercept=True)
                ridge.fit(q_flat * rel_f[None], Y * rel_f[None], sample_weight=w)
                X_al = ridge.predict(q_flat * rel_f[None])
                Xn = X_al / np.maximum(np.linalg.norm(X_al, 1, keepdims=True), 1e-8)
                Pn = proto / np.maximum(np.linalg.norm(proto, 1, keepdims=True), 1e-8)
                L_em = (Xn @ Pn.T) * 20.0
                L_cur = 0.7 * L76 + 0.3 * L_em
                P = sinkhorn_from_logits(L_cur, tau=0.25)
            sc = eval_ocf_closed_bank(ids[(P @ util.T).argmax(1)], ids, pix, memo74, n_workers=2)
            return {
                "ocf": float(sc.mean()),
                "scores": sc,
                "top1": float((P.argmax(1) == np.arange(n)).mean()),
                "r100": float((np.argsort(-P, 1)[:, :100] == np.arange(n)[:, None]).any(1).mean()),
            }

        P_sk0 = sinkhorn_from_logits(L76.astype(np.float64), best_sk["tau"] or 0.25)
        em = em_cycle(P_sk0, False)
        ctrl = em_cycle(P_sk0, True)
        report_1b["mice"][mouse] = {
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
                "paired_z": paired_z(em["scores"], sc0, seed=876 + mi),
            },
            "shuffled_ctrl": {
                "ocf": ctrl["ocf"],
                "delta": ctrl["ocf"] - base_ocf,
                "top1": ctrl["top1"],
                "r100": ctrl["r100"],
            },
        }
        log(f"1B {mouse} sk={best_sk['ocf']:.3f} em={em['ocf']:.3f} ctrl={ctrl['ocf']:.3f}")

    report = {
        "tag": TAG,
        "code_audit": audit,
        "probe1a_task3": {"mice": mouse_1a, "taus": taus, "stored_exp70_ocf": stored},
        "probe1b_task2": report_1b,
        "wall_s": time.time() - t0,
    }
    (OUT / "probe1.json").write_text(json.dumps(report, indent=2, default=float))
    log(f"DONE wall={report['wall_s']:.1f}s")


if __name__ == "__main__":
    main()
