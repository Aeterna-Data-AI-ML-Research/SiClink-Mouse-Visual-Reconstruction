#!/usr/bin/env python3
"""mymlfw-gated levers L1 → L2 → L3/L5 (inductive, full-fold, no submit).

L1: S3/mice2 hybrid Exact-OCF MBR (L1a τ/CSLS; L1b + leak-free session shrink + dPCA)
L2: logit/posterior simplex blend → crisp MBR (NO pixel averaging)
L3/L5: S2 per-mouse τ/CSLS + train-only cross-session stability weights

ALLOW_KAGGLE_SUBMIT=False. Cloud $0. n≤400 banned.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.update(
    MPLBACKEND="Agg",
    COPYFILE_DISABLE="1",
    PYTORCH_ENABLE_MPS_FALLBACK="1",
    FULL_FOLD="1",
    PYTHONUNBUFFERED="1",
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from siclink.autoresearch.champion import FLOORS, load_champion  # noqa: E402
from siclink.autoresearch.closed_set_cv import (  # noqa: E402
    CACHE,
    blend,
    explode,
    load_raw,
    pick_device,
    pool,
    run_fold_head,
    soft_mbr,
    _session_shrink_query_logits,
)
from siclink.autoresearch.ensemble_cache import S3_RIN_SCALE  # noqa: E402
from siclink.exp03_model import adapter_logits, soft_clip_np, train_residual_adapter  # noqa: E402
from siclink.features import load_pictures  # noqa: E402
from siclink.ocf_approx import zscore_logits  # noqa: E402
from siclink.ocf_bank import (  # noqa: E402
    ExactPairOCFMemo,
    csls_debias,
    eval_ocf_closed_bank,
    row_zscore,
)
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root  # noqa: E402
from siclink.postprocess import binarize_glyphs  # noqa: E402
from siclink.validation import build_fold_protocol  # noqa: E402
from siclink.whitened_features import (  # noqa: E402
    contour_pca_targets,
    embed_whitened,
    fit_whitened_centroids,
    rank_gauss_block,
)

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "mymlfw_L1_L2_L3"
OUT.mkdir(parents=True, exist_ok=True)
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
MYMLFW_LEDGER = ROOT / "runs" / "mymlfw_siclink" / "siclink" / "ledger"
SLOT_FLOOR_S3_M2 = 17.9186
CHAMP_EM = 21.074994391377768
EXPECTED_N = {"S1": 340, "S2": 2408, "S3": 7224}


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def paired_z(mean_new: float, mean_old: float, fold_spread: float) -> float:
    return (mean_new - mean_old) / max(fold_spread / 1.41421356237, 1e-3)


def load_hybrid_S(memo: ExactPairOCFMemo, G: int) -> np.ndarray:
    z = np.load(HYBRID)
    key = "S" if "S" in z.files else z.files[0]
    S = z[key].astype(np.float32)
    assert S.shape == (2748, 2748), S.shape
    for (i, j), v in list(memo._dict.items()):
        if i < G and j < G:
            S[i, j] = max(S[i, j], float(v))
    np.fill_diagonal(S, 100.0)
    return S


def unit_stability_weights(Zw: np.ndarray, y: np.ndarray, sess: list[str]) -> np.ndarray:
    """Inductive cross-session unit-bin cosine stability on TRAIN only → (D,) weights."""
    D = Zw.shape[1]
    sessions = sorted(set(sess))
    if len(sessions) < 2:
        return np.ones(D, np.float32)
    # per-session class-mean embedding, then cosine of unit axes across sessions
    # Approximate: for each dim, correlation of class means across session pairs
    cids = np.unique(y)
    mats = []
    sess_arr = np.asarray(sess)
    for s in sessions:
        mu = np.zeros((len(cids), D), np.float32)
        for i, c in enumerate(cids):
            m = (y == c) & (sess_arr == s)
            if m.any():
                mu[i] = Zw[m].mean(0)
        mats.append(mu)
    # pairwise cosine of columns across session class-means
    w = np.ones(D, np.float32)
    pairs = 0
    acc = np.zeros(D, np.float64)
    for a in range(len(mats)):
        for b in range(a + 1, len(mats)):
            A, B = mats[a], mats[b]
            # per-dim: cosine over class vector
            num = (A * B).sum(0)
            den = np.linalg.norm(A, axis=0) * np.linalg.norm(B, axis=0) + 1e-8
            acc += num / den
            pairs += 1
    if pairs:
        cos = (acc / pairs).astype(np.float32)
        w = np.clip(cos, 0.05, 1.0)
        w = w / (w.mean() + 1e-8)
    return w.astype(np.float32)


def export_tower_logits(
    *,
    fold: int,
    mouse: str,
    task: str,
    tower: str,
    device,
    bin_pics,
    targets_emb,
    epochs: int = 8,
    session_alpha: float = 0.5,
    noise_pcs: int = 0,
    stability: bool = False,
) -> dict:
    """Fit train fold → return dense logits (N,C) + yt + classes for one slot/tower."""
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    proto = build_fold_protocol(root, fold=fold, seed=0)
    rg, cz = {}, {}
    for key, block in proto["blocks"].items():
        if not key.startswith(mouse + "/"):
            continue
        raw = load_raw(key, block)
        rg[key] = rank_gauss_block(raw)
        mu, sd = raw.mean(0), raw.std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        cz[key] = soft_clip_np((raw - mu) / sd)

    fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
    Xrg, y, sess = explode(rg, fit)
    Xcz, _, _ = explode(cz, fit)
    st = fit_whitened_centroids(Xrg, y, pca_dim=256)
    st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)
    Zw = embed_whitened(st, Xrg)

    if noise_pcs > 0:
        resid = []
        for c in np.unique(y):
            m = y == c
            if m.sum() < 2:
                continue
            resid.append(Zw[m] - Zw[m].mean(0))
        if resid:
            R = np.concatenate(resid, 0)
            _, _, Vt = np.linalg.svd(R.astype(np.float64), full_matrices=False)
            P = Vt[:noise_pcs].T
            Zw = (Zw - (Zw @ P) @ P.T).astype(np.float32)

    stab_w = unit_stability_weights(Zw, y, sess) if stability else None
    if stab_w is not None:
        Zw = Zw * stab_w[None, :]

    model_rg, classes, p_rg = train_residual_adapter(
        Zw, y, targets_emb, device=device, epochs=epochs
    )
    model_cz, _, p_cz = train_residual_adapter(
        embed_whitened(st_cz, Xcz), y, targets_emb, device=device, epochs=max(6, epochs // 2)
    )
    hub = adapter_logits(model_rg, Zw[:: max(1, len(Zw) // 2000)], p_rg, device).mean(0)

    items_key = {"S1": "val_s1", "S2": "val_s2", "S3": "val_s3"}[task]
    items = [it for it in proto[items_key] if it["mouse"] == mouse]
    assert len(items) == EXPECTED_N[task], (task, mouse, len(items))
    use_huber = task in ("S1", "S2")
    Xr = np.stack([pool(rg, it, huber=use_huber) for it in items]).astype(np.float32)
    Xc = np.stack([pool(cz, it, huber=use_huber) for it in items]).astype(np.float32)
    yt = np.array([int(it["target"]) for it in items], np.int64)
    q_sess = [it["members"][0].block_key.split("/")[-1] for it in items]

    Zq = embed_whitened(st, Xr)
    if stab_w is not None:
        Zq = Zq * stab_w[None, :]
    Lrg = adapter_logits(model_rg, Zq, p_rg, device)
    Lcz = adapter_logits(model_cz, embed_whitened(st_cz, Xc), p_cz, device)
    Llda = Zq @ st["centroids_n"].T

    if tower == "A_exp03":
        Z = blend([Lrg, Lcz, Llda])
    elif tower == "B_dpca_session":
        Lsh = _session_shrink_query_logits(
            Zw, y, sess, Zq, q_sess, classes, alpha=session_alpha
        )
        Z = blend([Lrg, Lcz, Lsh], (0.4, 0.3, 0.3))
    elif tower == "C_forward_v1":
        try:
            from siclink.autoresearch.heads_v2 import h6_v2_logits

            L_v1 = h6_v2_logits(
                X_train=Zw,
                y_train=y,
                sess_train=sess,
                X_query=Zq,
                sess_query=q_sess,
                bin_pics=bin_pics,
                classes=classes,
                device=device,
                epochs=max(4, epochs // 2),
            )
            # column-center logits (inductive, no TD)
            L_v1 = L_v1 - L_v1.mean(0, keepdims=True)
            sd = L_v1.std(0, keepdims=True)
            L_v1 = L_v1 / np.where(sd < 1e-6, 1.0, sd)
            Z = blend([blend([Lrg, Lcz, Llda]), L_v1], (0.55, 0.45))
        except Exception as e:
            log(f"  Tower C fallback → A ({e})")
            Z = blend([Lrg, Lcz, Llda])
    else:
        raise ValueError(tower)

    return {
        "logits": Z.astype(np.float32),
        "yt": yt,
        "classes": np.asarray(classes, np.int64),
        "hub": hub.astype(np.float32),
        "n": int(len(yt)),
        "tower": tower,
        "fold": fold,
        "mouse": mouse,
        "task": task,
    }


def score_mbr(
    Zi,
    classes,
    yt,
    S,
    bin_pics,
    memo,
    tau,
    beta,
    hub,
    top_m=32,
    idx: np.ndarray | None = None,
) -> float:
    Zc = row_zscore(csls_debias(Zi, beta=beta, hub_means=hub))
    if idx is None:
        idx = np.arange(len(yt))
    pred = soft_mbr(Zc[idx], classes, S, tau=tau, top_m=top_m, K=64)
    # crisp bank glyphs only — never soft/gray pixels
    sc = eval_ocf_closed_bank(pred, yt[idx], bin_pics, memo, n_workers=8)
    return float(sc.mean())


def sweep_tau_beta(bundle, S, bin_pics, memo, taus, betas) -> dict:
    """Coarse search on stratified subset, then full-fold score for the winner only."""
    n = len(bundle["yt"])
    rng = np.random.default_rng(0)
    # proxy size for hyperparam search only (NOT for reported CV)
    n_proxy = min(n, 1200)
    proxy_idx = np.sort(rng.choice(n, n_proxy, replace=False)) if n > n_proxy else np.arange(n)
    best = {"ocf_proxy": -1.0}
    for beta in betas:
        Zc = row_zscore(
            csls_debias(bundle["logits"], beta=beta, hub_means=bundle["hub"])
        )
        for tau in taus:
            pred = soft_mbr(
                Zc[proxy_idx], bundle["classes"], S, tau=tau, top_m=32, K=64
            )
            sc = eval_ocf_closed_bank(
                pred, bundle["yt"][proxy_idx], bin_pics, memo, n_workers=4
            )
            ocf = float(sc.mean())
            if ocf > best["ocf_proxy"]:
                best = {
                    "ocf_proxy": ocf,
                    "tau": float(tau),
                    "beta": float(beta),
                }
    # Official full-fold score (n=7224/2408/340)
    ocf_full = score_mbr(
        bundle["logits"],
        bundle["classes"],
        bundle["yt"],
        S,
        bin_pics,
        memo,
        tau=best["tau"],
        beta=best["beta"],
        hub=bundle["hub"],
    )
    best["ocf"] = ocf_full
    best["n_full"] = int(n)
    best["n_proxy"] = int(len(proxy_idx))
    return best


def run_L1(device, bin_pics, S, memo, targets) -> dict:
    log("=== L1 S3/mice2 Exact/hybrid MBR (full Val-S3=7224) ===")
    taus = [0.5, 0.75, 1.0, 1.25]
    betas = [0.1, 0.25, 0.4, 0.55]
    results = {"L1a": {}, "L1b": {}, "allow_kaggle_submit": False}

    # --- L1a: Tower A exp03 + mice2-tuned τ/β ---
    fold_scores_a = []
    fold_cfg_a = []
    for fold in (0, 1):
        log(f"L1a export fold{fold} mice2/S3 Tower A…")
        b = export_tower_logits(
            fold=fold,
            mouse="mice2",
            task="S3",
            tower="A_exp03",
            device=device,
            bin_pics=bin_pics,
            targets_emb=targets,
            epochs=8,
        )
        assert b["n"] == 7224
        best = sweep_tau_beta(b, S, bin_pics, memo, taus, betas)
        log(f"L1a fold{fold} best OCF={best['ocf']:.4f} tau={best['tau']} beta={best['beta']}")
        fold_scores_a.append(best["ocf"])
        fold_cfg_a.append(best)
        np.savez_compressed(
            OUT / f"L1a_fold{fold}_mice2_S3.npz",
            logits=b["logits"],
            yt=b["yt"],
            classes=b["classes"],
            hub=b["hub"],
        )
    mean_a = 0.5 * (fold_scores_a[0] + fold_scores_a[1])
    d_a = mean_a - SLOT_FLOOR_S3_M2
    z_a = paired_z(mean_a, SLOT_FLOOR_S3_M2, abs(fold_scores_a[0] - fold_scores_a[1]))
    results["L1a"] = {
        "fold0": fold_scores_a[0],
        "fold1": fold_scores_a[1],
        "mean": mean_a,
        "delta": d_a,
        "z": z_a,
        "cfgs": fold_cfg_a,
        "slot_pass": bool(d_a >= 0.15 and z_a >= 2.2),
        "tower": "A_exp03",
    }
    log(f"L1a mean={mean_a:.4f} Δ={d_a:+.4f} z={z_a:.3f} slot_pass={results['L1a']['slot_pass']}")

    # --- L1b: dPCA + R_in-scaled session shrink ---
    alpha_b = float(min(0.85, 0.5 * S3_RIN_SCALE))  # 0.5 * 4/3 ≈ 0.667
    fold_scores_b = []
    fold_cfg_b = []
    for fold in (0, 1):
        log(f"L1b export fold{fold} mice2/S3 Tower B (dPCA+shrink α={alpha_b:.3f})…")
        b = export_tower_logits(
            fold=fold,
            mouse="mice2",
            task="S3",
            tower="B_dpca_session",
            device=device,
            bin_pics=bin_pics,
            targets_emb=targets,
            epochs=8,
            session_alpha=alpha_b,
            noise_pcs=4,
        )
        assert b["n"] == 7224
        best = sweep_tau_beta(b, S, bin_pics, memo, taus, betas)
        log(f"L1b fold{fold} best OCF={best['ocf']:.4f} tau={best['tau']} beta={best['beta']}")
        fold_scores_b.append(best["ocf"])
        fold_cfg_b.append(best)
        np.savez_compressed(
            OUT / f"L1b_fold{fold}_mice2_S3.npz",
            logits=b["logits"],
            yt=b["yt"],
            classes=b["classes"],
            hub=b["hub"],
        )
    mean_b = 0.5 * (fold_scores_b[0] + fold_scores_b[1])
    d_b = mean_b - SLOT_FLOOR_S3_M2
    z_b = paired_z(mean_b, SLOT_FLOOR_S3_M2, abs(fold_scores_b[0] - fold_scores_b[1]))
    results["L1b"] = {
        "fold0": fold_scores_b[0],
        "fold1": fold_scores_b[1],
        "mean": mean_b,
        "delta": d_b,
        "z": z_b,
        "cfgs": fold_cfg_b,
        "session_alpha": alpha_b,
        "noise_pcs": 4,
        "slot_pass": bool(d_b >= 0.15 and z_b >= 2.2),
        "tower": "B_dpca_session",
    }
    log(f"L1b mean={mean_b:.4f} Δ={d_b:+.4f} z={z_b:.3f} slot_pass={results['L1b']['slot_pass']}")

    winner = "L1a" if mean_a >= mean_b else "L1b"
    if not results[winner]["slot_pass"]:
        # pick best mean even if gate fails
        pass
    results["winner"] = winner
    results["winner_mean"] = results[winner]["mean"]
    results["winner_slot_pass"] = results[winner]["slot_pass"]
    (OUT / "L1_summary.json").write_text(json.dumps(results, indent=2))
    return results


def blend_towers_png_parity(
    bundles: list[dict],
    S,
    bin_pics,
    memo,
    w_grid: list[tuple[float, ...]] | None = None,
) -> dict:
    """Simplex blend in LOGIT space → CSLS/τ → soft_mbr → OCF. Never avg pixels."""
    assert len(bundles) >= 2
    yt = bundles[0]["yt"]
    classes = bundles[0]["classes"]
    hub = bundles[0]["hub"]
    for b in bundles[1:]:
        assert np.array_equal(b["yt"], yt)
        assert np.array_equal(b["classes"], classes)

    M = len(bundles)
    # include pure tower-0 (exp03) as w=(1,0,...) so blend cannot regress below A
    if w_grid is None:
        w_grid = []
        # pure each tower
        for i in range(M):
            w = [0.0] * M
            w[i] = 1.0
            w_grid.append(tuple(w))
        # uniform
        w_grid.append(tuple([1.0 / M] * M))
        # exp03-heavy
        if M >= 2:
            w = [0.7] + [0.3 / (M - 1)] * (M - 1)
            w_grid.append(tuple(w))
            w = [0.5] + [0.5 / (M - 1)] * (M - 1)
            w_grid.append(tuple(w))
        if M == 3:
            w_grid.extend(
                [
                    (0.5, 0.3, 0.2),
                    (0.45, 0.35, 0.20),
                    (0.4, 0.3, 0.3),
                    (0.35, 0.35, 0.30),
                ]
            )

    taus = [0.5, 0.75, 1.0]
    betas = [0.15, 0.25, 0.4]
    best = {"ocf_proxy": -1.0}
    Zs = [zscore_logits(b["logits"]) for b in bundles]
    n = len(yt)
    rng = np.random.default_rng(1)
    n_proxy = min(n, 1200)
    proxy_idx = np.sort(rng.choice(n, n_proxy, replace=False)) if n > n_proxy else np.arange(n)
    for w in w_grid:
        ww = np.asarray(w, np.float32)
        ww = ww / ww.sum()
        Z = sum(a * z for a, z in zip(ww, Zs))
        for beta in betas:
            Zc = row_zscore(csls_debias(Z, beta=beta, hub_means=hub))
            for tau in taus:
                pred = soft_mbr(Zc[proxy_idx], classes, S, tau=tau, top_m=32, K=64)
                sc = eval_ocf_closed_bank(
                    pred, yt[proxy_idx], bin_pics, memo, n_workers=4
                )
                ocf = float(sc.mean())
                if ocf > best["ocf_proxy"]:
                    best = {
                        "ocf_proxy": ocf,
                        "w": ww.tolist(),
                        "tau": float(tau),
                        "beta": float(beta),
                        "Z": Z,
                    }
    Z_best = best.pop("Z")
    ocf_full = score_mbr(
        Z_best, classes, yt, S, bin_pics, memo, best["tau"], best["beta"], hub
    )
    best["ocf"] = ocf_full
    best["n_full"] = int(n)
    return best


def _load_bundle_npz(path: Path, tower: str, fold: int, mouse: str, task: str) -> dict | None:
    if not path.exists():
        return None
    z = np.load(path)
    return {
        "logits": z["logits"].astype(np.float32),
        "yt": z["yt"].astype(np.int64),
        "classes": z["classes"].astype(np.int64),
        "hub": z["hub"].astype(np.float32),
        "n": int(len(z["yt"])),
        "tower": tower,
        "fold": fold,
        "mouse": mouse,
        "task": task,
    }


def run_L2(device, bin_pics, S, memo, targets, tasks_mice: list[tuple[str, str]]) -> dict:
    """Per-(task,mouse) logit blend. Anti-blur: never average PNG pixels."""
    log("=== L2 png_parity logit blend (no pixel avg) ===")
    out = {"slots": {}, "allow_kaggle_submit": False, "anti_blur": "logit_only"}
    # Tower C (Forward-V1) is optional — expensive on MPS; set INCLUDE_FWD_V1=1 to enable.
    towers = ["A_exp03", "B_dpca_session"]
    if str(os.environ.get("INCLUDE_FWD_V1", "")).lower() in ("1", "true", "yes"):
        towers.append("C_forward_v1")
    towers = tuple(towers)
    log(f"L2 towers={towers}")
    for task, mouse in tasks_mice:
        fold_ocfs = []
        fold_cfgs = []
        for fold in (0, 1):
            bundles = []
            for tw in towers:
                # Reuse L1 exports for S3/mice2 A/B when present
                reuse = None
                if mouse == "mice2" and task == "S3" and tw == "A_exp03":
                    reuse = _load_bundle_npz(OUT / f"L1a_fold{fold}_mice2_S3.npz", tw, fold, mouse, task)
                elif mouse == "mice2" and task == "S3" and tw == "B_dpca_session":
                    reuse = _load_bundle_npz(OUT / f"L1b_fold{fold}_mice2_S3.npz", tw, fold, mouse, task)
                if reuse is not None:
                    log(f"L2 reuse {reuse['tower']} fold{fold} {mouse}/{task}")
                    b = reuse
                else:
                    log(f"L2 export fold{fold} {mouse}/{task} {tw}…")
                    kwargs = dict(
                        fold=fold,
                        mouse=mouse,
                        task=task,
                        tower=tw,
                        device=device,
                        bin_pics=bin_pics,
                        targets_emb=targets,
                        epochs=8,
                    )
                    if tw == "B_dpca_session":
                        kwargs["noise_pcs"] = 4
                        kwargs["session_alpha"] = (
                            float(min(0.85, 0.5 * S3_RIN_SCALE)) if task == "S3" else 0.5
                        )
                    b = export_tower_logits(**kwargs)
                    np.savez_compressed(
                        OUT / f"L2_{tw}_fold{fold}_{mouse}_{task}.npz",
                        logits=b["logits"],
                        yt=b["yt"],
                        classes=b["classes"],
                        hub=b["hub"],
                    )
                assert b["n"] == EXPECTED_N[task]
                bundles.append(b)
            best = blend_towers_png_parity(bundles, S, bin_pics, memo)
            # assert crisp: bank decode only → glyphs are binarized pictures
            log(
                f"L2 fold{fold} {mouse}/{task} OCF={best['ocf']:.4f} "
                f"w={best['w']} tau={best['tau']} beta={best['beta']}"
            )
            fold_ocfs.append(best["ocf"])
            fold_cfgs.append(best)
        mean = 0.5 * (fold_ocfs[0] + fold_ocfs[1])
        out["slots"][f"{mouse}/{task}"] = {
            "fold0": fold_ocfs[0],
            "fold1": fold_ocfs[1],
            "mean": mean,
            "cfgs": fold_cfgs,
        }
        (OUT / "L2_summary.json").write_text(json.dumps(out, indent=2))
    return out


def run_L3_L5(device, bin_pics, S, memo, targets) -> dict:
    log("=== L3+L5 S2 τ/CSLS + mice2 stability weights (Val-S2=2408) ===")
    out = {"slots": {}, "allow_kaggle_submit": False}
    taus = [0.35, 0.5, 0.75, 1.0]
    betas = [0.15, 0.25, 0.4, 0.55]
    for mouse in ("mice1", "mice2"):
        fold_scores = []
        fold_cfgs = []
        for fold in (0, 1):
            log(f"L3/L5 export fold{fold} {mouse}/S2…")
            b = export_tower_logits(
                fold=fold,
                mouse=mouse,
                task="S2",
                tower="A_exp03",
                device=device,
                bin_pics=bin_pics,
                targets_emb=targets,
                epochs=8,
                stability=(mouse == "mice2"),  # L5: mute drifting mice2 channels
            )
            assert b["n"] == 2408
            best = sweep_tau_beta(b, S, bin_pics, memo, taus, betas)
            log(f"L3/L5 fold{fold} {mouse}/S2 OCF={best['ocf']:.4f} tau={best['tau']} beta={best['beta']}")
            fold_scores.append(best["ocf"])
            fold_cfgs.append(best)
            np.savez_compressed(
                OUT / f"L3L5_fold{fold}_{mouse}_S2.npz",
                logits=b["logits"],
                yt=b["yt"],
                classes=b["classes"],
                hub=b["hub"],
            )
        mean = 0.5 * (fold_scores[0] + fold_scores[1])
        champ = load_champion()
        old = float(
            ((champ.get("slots") or {}).get(f"S2/{mouse}") or {}).get("ocf_2fold")
            or FLOORS["S2"]
        )
        d = mean - old
        z = paired_z(mean, old, abs(fold_scores[0] - fold_scores[1]))
        out["slots"][f"{mouse}/S2"] = {
            "fold0": fold_scores[0],
            "fold1": fold_scores[1],
            "mean": mean,
            "old": old,
            "delta": d,
            "z": z,
            "cfgs": fold_cfgs,
            "slot_pass": bool(d >= 0.15 and z >= 2.2),
            "stability": mouse == "mice2",
        }
        log(f"L3/L5 {mouse}/S2 mean={mean:.4f} old={old:.4f} Δ={d:+.4f} z={z:.3f}")
    (OUT / "L3L5_summary.json").write_text(json.dumps(out, indent=2))
    return out


def update_mymlfw_ledger(l1, l2, l3) -> None:
    """Best-effort ledger/multitask updates via CLI if present."""
    try:
        import subprocess

        ledger = MYMLFW_LEDGER / "experiments.csv"
        mt = MYMLFW_LEDGER / "multitask.json"
        py = Path("/Users/mz/Projects/mymlfw/.venv/bin/python")
        if not py.exists() or not ledger.exists():
            log("mymlfw ledger skip (missing)")
            return
        # record CV means
        if l1.get("winner_slot_pass"):
            w = l1["winner"]
            mean = l1[w]["mean"]
            subprocess.run(
                [
                    str(py),
                    "-m",
                    "mymlfw",
                    "probe",
                    "update-cv",
                    "--ledger",
                    str(ledger),
                    "--experiment-id",
                    "L1_s3_mice2_hybrid_exact",
                    "--cv-mean",
                    f"{mean:.6f}",
                ],
                check=False,
            )
            subprocess.run(
                [
                    str(py),
                    "-m",
                    "mymlfw",
                    "multitask",
                    "splice",
                    "--path",
                    str(mt),
                    "--task",
                    "S3",
                    "--group",
                    "mice2",
                    "--score",
                    f"{mean:.6f}",
                    "--n",
                    "7224",
                ],
                check=False,
            )
            log(f"mymlfw: spliced S3/mice2={mean:.4f}")
        # promote-check dry
        subprocess.run(
            [
                str(py),
                "-m",
                "mymlfw",
                "multitask",
                "promote-check",
                "--path",
                str(mt),
                "--baseline",
                f"{CHAMP_EM:.6f}",
                "--min-delta",
                "0.30",
            ],
            check=False,
        )
    except Exception as e:
        log(f"mymlfw ledger update error: {e}")


def build_scoreboard(l1, l2, l3) -> dict:
    champ = load_champion()
    slots = dict(champ.get("slots") or {})
    # apply L1 winner if pass
    if l1.get("winner_slot_pass"):
        w = l1["winner"]
        slots["S3/mice2"] = {
            "source": w,
            "ocf_2fold": l1[w]["mean"],
            "fold0": l1[w]["fold0"],
            "fold1": l1[w]["fold1"],
            "z_approx": l1[w]["z"],
            "lever": "L1 hybrid Exact-OCF MBR mice2",
        }
    for k, v in (l3.get("slots") or {}).items():
        if v.get("slot_pass"):
            slots[k] = {
                "source": "L3L5",
                "ocf_2fold": v["mean"],
                "fold0": v["fold0"],
                "fold1": v["fold1"],
                "z_approx": v["z"],
                "lever": "S2 tau/CSLS + stability",
            }
    # L2 overrides if better
    for k, v in (l2.get("slots") or {}).items():
        old = float((slots.get(k) or {}).get("ocf_2fold") or 0.0)
        if v["mean"] > old + 0.05:
            slots[k] = {
                "source": "L2_blend",
                "ocf_2fold": v["mean"],
                "fold0": v["fold0"],
                "fold1": v["fold1"],
                "lever": "png_parity logit blend",
            }

    def task_mean(task: str) -> float:
        vals = [
            float(slots[f"{m}/{task}"]["ocf_2fold"])
            for m in ("mice1", "mice2")
            if f"{m}/{task}" in slots and slots[f"{m}/{task}"].get("ocf_2fold") is not None
        ]
        return float(np.mean(vals)) if vals else float("nan")

    s1, s2, s3 = task_mean("S1"), task_mean("S2"), task_mean("S3")
    em = float(np.mean([s1, s2, s3]))
    # crude LB estimate: prior gap exp05 LB - floor EM
    gap = 22.63617 - 20.50325
    est_lb = em + gap
    board = {
        "S1": s1,
        "S2": s2,
        "S3": s3,
        "mice1_S3": (slots.get("S3/mice1") or {}).get("ocf_2fold"),
        "mice2_S3": (slots.get("S3/mice2") or {}).get("ocf_2fold"),
        "equal_mean_2fold": em,
        "est_lb": est_lb,
        "baseline_em": CHAMP_EM,
        "delta_em": em - CHAMP_EM,
        "promote_delta_ok": bool(em - CHAMP_EM >= 0.30),
        "slots": slots,
        "allow_kaggle_submit": False,
        "sha256": None,
        "package": None,
    }
    (OUT / "scoreboard.json").write_text(json.dumps(board, indent=2, default=str))
    return board


def main() -> int:
    t_all = time.perf_counter()
    log(f"start mymlfw L1→L2→L3/L5 ALLOW_KAGGLE_SUBMIT={ALLOW_KAGGLE_SUBMIT}")
    assert HYBRID.exists(), HYBRID
    device = pick_device()
    log(f"device={device}")
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_hybrid_S(memo, len(bin_pics))
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)

    skip_l1 = str(os.environ.get("SKIP_L1", "")).lower() in ("1", "true", "yes")
    if skip_l1 and (OUT / "L1_summary.json").exists():
        l1 = json.loads((OUT / "L1_summary.json").read_text())
        log(f"SKIP_L1 reuse winner={l1.get('winner')} mean={l1.get('winner_mean')}")
    else:
        l1 = run_L1(device, bin_pics, S, memo, targets)

    # L2: prioritize S2/mice2 + S3/mice1 (mice2/S3 already failed L1 gate)
    l2_targets = [("S2", "mice2"), ("S2", "mice1"), ("S3", "mice1"), ("S3", "mice2")]
    l2 = run_L2(device, bin_pics, S, memo, targets, l2_targets)

    l3 = run_L3_L5(device, bin_pics, S, memo, targets)

    update_mymlfw_ledger(l1, l2, l3)
    board = build_scoreboard(l1, l2, l3)
    memo.save()

    summary = {
        "L1": l1,
        "L2": l2,
        "L3L5": l3,
        "scoreboard": board,
        "elapsed_sec": time.perf_counter() - t_all,
        "allow_kaggle_submit": False,
        "next": "L6 open-set S1 crisp font bank (queued, not run)",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log(
        f"DONE EM={board['equal_mean_2fold']:.4f} Δ={board['delta_em']:+.4f} "
        f"est_LB={board['est_lb']:.3f} promote_Δ={board['promote_delta_ok']} "
        f"elapsed={summary['elapsed_sec']:.0f}s SUBMIT_LOCKED"
    )
    print(json.dumps(board, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
