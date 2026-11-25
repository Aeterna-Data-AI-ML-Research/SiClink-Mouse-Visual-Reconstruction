"""Shared 2-fold closed-set CV engine for autoresearch hypotheses (CPU OCF serial after MPS)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from siclink.exp03_model import adapter_logits, soft_clip_np, train_residual_adapter
from siclink.ocf_approx import mbr_select, softmax_np, zscore_logits
from siclink.ocf_bank import ExactPairOCFMemo, csls_debias, huber_pool_trials, row_zscore
from siclink.paths import ALLOW_KAGGLE_SUBMIT, find_repo_root, resolve_official_root
from siclink.postprocess import binarize_glyphs
from siclink.validation import build_fold_protocol
from siclink.whitened_features import (
    contour_pca_targets,
    embed_whitened,
    fit_whitened_centroids,
    multiscale_v2_features,
    rank_gauss_block,
)

assert ALLOW_KAGGLE_SUBMIT is False

ROOT = find_repo_root()
FEAT = ROOT / ".cache_tmp" / "exp06_raw_feats"
CACHE = ROOT / ".cache_tmp" / "exp06_overnight"
AR = ROOT / "runs" / "autoresearch"


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_raw(key, block):
    FEAT.mkdir(parents=True, exist_ok=True)
    p = FEAT / f"{key.replace('/', '__')}.npz"
    if p.exists():
        return np.load(p)["X"].astype(np.float32)
    X = multiscale_v2_features(block)
    np.savez_compressed(p, X=X)
    return X.astype(np.float32)


def blend(Ls, w=(0.45, 0.35, 0.20)):
    zs = [zscore_logits(L) for L in Ls]
    ww = np.asarray(w, np.float32)
    ww = ww / ww.sum()
    out = np.zeros_like(zs[0])
    for a, z in zip(ww, zs):
        out += a * z
    return out


def soft_mbr(Zi, classes, S, tau, top_m=32, K=64):
    """Fast expected soft-IoU MBR (matrix S only — no ExactPair memo loop)."""
    classes = np.asarray(classes, np.int64)
    N = len(Zi)
    p = softmax_np(Zi, tau=tau)
    top = np.argpartition(-Zi, min(top_m, Zi.shape[1] - 1), axis=1)[:, :top_m]
    mask = np.zeros_like(p)
    rows = np.arange(N)[:, None]
    mask[rows, top] = p[rows, top]
    mask /= mask.sum(1, keepdims=True).clip(1e-8)
    cand = np.argpartition(-Zi, min(K, Zi.shape[1] - 1), axis=1)[:, :K]
    pred = np.empty(N, np.int64)
    for i in range(N):
        t_idx, c_idx = top[i], cand[i]
        post = mask[i, t_idx]
        t_ids, c_ids = classes[t_idx], classes[c_idx]
        exp_s = S[np.ix_(c_ids, t_ids)] @ post
        pred[i] = int(c_ids[int(np.argmax(exp_s))])
    return pred


def exact_mbr(Zi, classes, S, memo, tau, top_m=32, K=64):
    classes = np.asarray(classes, np.int64)
    N = len(Zi)
    p = softmax_np(Zi, tau=tau)
    top = np.argpartition(-Zi, min(top_m, Zi.shape[1] - 1), axis=1)[:, :top_m]
    mask = np.zeros_like(p)
    rows = np.arange(N)[:, None]
    mask[rows, top] = p[rows, top]
    mask /= mask.sum(1, keepdims=True).clip(1e-8)
    cand = np.argpartition(-Zi, min(K, Zi.shape[1] - 1), axis=1)[:, :K]
    pred = np.empty(N, np.int64)
    for i in range(N):
        t_idx, c_idx = top[i], cand[i]
        post = mask[i, t_idx]
        t_ids, c_ids = classes[t_idx], classes[c_idx]
        exp_s = S[np.ix_(c_ids, t_ids)] @ post
        k8 = np.argpartition(-exp_s, min(7, len(exp_s) - 1))[:8]
        best_sc, best = -1.0, int(c_ids[int(np.argmax(exp_s))])
        for kk in k8:
            cid = int(c_ids[kk])
            sc = 0.0
            for pj, tid in zip(post.tolist(), t_ids.tolist()):
                if pj < 1e-8:
                    continue
                hit = memo.get(cid, int(tid))
                sc += pj * float(hit if hit is not None else S[cid, int(tid)])
            if sc > best_sc:
                best_sc, best = sc, cid
        pred[i] = best
    return pred


def pool(cache, item, huber=False):
    xs = [cache[m.block_key][m.sample_index] for m in item["members"]]
    if huber and len(xs) > 1:
        return huber_pool_trials(xs)
    return np.mean(np.stack(xs, 0), 0).astype(np.float32)


def explode(cache, items):
    Xs, ys, sess = [], [], []
    for it in items:
        for m in it["members"]:
            Xs.append(cache[m.block_key][m.sample_index])
            ys.append(int(it["target"]))
            sess.append(m.block_key.split("/")[-1] if "/" in m.block_key else "session1")
    return np.stack(Xs).astype(np.float32), np.asarray(ys, np.int64), sess


def session_shrink_logits(Zw, y, sessions, classes, st, alpha: float):
    """Blend same-session vs all-session prototype cosine logits. alpha=weight on all-session."""
    # prototypes
    c2i = {int(c): i for i, c in enumerate(classes)}
    D = Zw.shape[1]
    all_mu = np.zeros((len(classes), D), np.float32)
    for c in classes:
        mask = y == int(c)
        if mask.any():
            all_mu[c2i[int(c)]] = Zw[mask].mean(0)
    # session prototypes
    sess_mu = {}
    for s in sorted(set(sessions)):
        mu = np.zeros((len(classes), D), np.float32)
        for c in classes:
            mask = (y == int(c)) & (np.array(sessions) == s)
            if mask.any():
                mu[c2i[int(c)]] = Zw[mask].mean(0)
            else:
                mu[c2i[int(c)]] = all_mu[c2i[int(c)]]
        sess_mu[s] = mu
    # logits for each row
    Zn = Zw / (np.linalg.norm(Zw, axis=1, keepdims=True) + 1e-8)
    L = np.zeros((len(Zw), len(classes)), np.float32)
    for i, s in enumerate(sessions):
        mu = (1.0 - alpha) * sess_mu[s] + alpha * all_mu
        mun = mu / (np.linalg.norm(mu, axis=1, keepdims=True) + 1e-8)
        L[i] = Zn[i] @ mun.T
    return L


def _session_shrink_query_logits(Zw, y, sess_train, Zq, q_sess, classes, alpha: float):
    """Inductive session-shrink: prototypes from TRAIN only; score query rows.

    Prior bug concatenated query labels ``yt`` into prototype fit → OCF 55–78 leak.
    """
    c2i = {int(c): i for i, c in enumerate(classes)}
    D = Zw.shape[1]
    all_mu = np.zeros((len(classes), D), np.float32)
    for c in classes:
        mask = y == int(c)
        if mask.any():
            all_mu[c2i[int(c)]] = Zw[mask].mean(0)
    sess_mu = {}
    sess_arr = np.asarray(sess_train)
    for s in sorted(set(sess_train)):
        mu = np.zeros((len(classes), D), np.float32)
        for c in classes:
            mask = (y == int(c)) & (sess_arr == s)
            if mask.any():
                mu[c2i[int(c)]] = Zw[mask].mean(0)
            else:
                mu[c2i[int(c)]] = all_mu[c2i[int(c)]]
        sess_mu[s] = mu
    Zn = Zq / (np.linalg.norm(Zq, axis=1, keepdims=True) + 1e-8)
    L = np.zeros((len(Zq), len(classes)), np.float32)
    for i, s in enumerate(q_sess):
        base = sess_mu.get(s, all_mu)
        mu = (1.0 - alpha) * base + alpha * all_mu
        mun = mu / (np.linalg.norm(mu, axis=1, keepdims=True) + 1e-8)
        L[i] = Zn[i] @ mun.T
    return L


def run_fold_head(
    *,
    fold: int,
    head: str,
    device,
    bin_pics,
    S,
    memo,
    targets_emb,
    epochs: int = 8,
    cfg: dict | None = None,
) -> dict:
    """Evaluate one head on one fold. Returns per-task / per-mouse OCF means."""
    cfg = cfg or {}
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    proto = build_fold_protocol(root, fold=fold, seed=0)
    rg, cz = {}, {}
    for key, block in proto["blocks"].items():
        raw = load_raw(key, block)
        rg[key] = rank_gauss_block(raw)
        mu, sd = raw.mean(0), raw.std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        cz[key] = soft_clip_np((raw - mu) / sd)

    out = {"fold": fold, "heldout": proto["heldout_session"], "per_mouse": {}, "tasks": {}}
    from siclink.ocf_bank import eval_ocf_closed_bank

    only_mice = cfg.get("only_mice")
    mice_iter = tuple(only_mice) if only_mice else ("mice1", "mice2")

    for mouse in mice_iter:
        fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
        Xrg, y, sess = explode(rg, fit)
        Xcz, _, _ = explode(cz, fit)
        st = fit_whitened_centroids(Xrg, y, pca_dim=256)
        st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)
        Zw = embed_whitened(st, Xrg)
        model_rg, classes, p_rg = train_residual_adapter(Zw, y, targets_emb, device=device, epochs=epochs)
        model_cz, _, p_cz = train_residual_adapter(
            embed_whitened(st_cz, Xcz), y, targets_emb, device=device, epochs=max(6, epochs // 2)
        )
        hub = adapter_logits(model_rg, Zw[:: max(1, len(Zw) // 2000)], p_rg, device).mean(0)

        # optional dPCA noise whiten on Zw (H4): project out top-k residual PCs
        k_noise = int(cfg.get("noise_pcs", 0))
        if k_noise > 0:
            resid = []
            for c in np.unique(y):
                m = y == c
                if m.sum() < 2:
                    continue
                resid.append(Zw[m] - Zw[m].mean(0))
            if resid:
                R = np.concatenate(resid, 0)
                # SVD on CPU
                _, _, Vt = np.linalg.svd(R.astype(np.float64), full_matrices=False)
                P = Vt[:k_noise].T  # (D,k)
                Zw = Zw - (Zw @ P) @ P.T
                Zw = Zw.astype(np.float32)

        alpha = float(cfg.get("session_alpha", 0.5))  # H2
        beta = float(cfg.get("beta", 0.0))  # H3 CSLS
        tau = float(cfg.get("tau", 0.75))
        top_m = int(cfg.get("top_m", 32))
        huber = bool(cfg.get("huber", True))

        for tname, items_all in (("S1", proto["val_s1"]), ("S2", proto["val_s2"]), ("S3", proto["val_s3"])):
            # task filter for specialist heads
            only = cfg.get("only_tasks")
            if only and tname not in only:
                continue
            items = [it for it in items_all if it["mouse"] == mouse]
            if not items:
                continue
            use_huber = huber and tname in ("S1", "S2")
            Xr = np.stack([pool(rg, it, huber=use_huber) for it in items]).astype(np.float32)
            Xc = np.stack([pool(cz, it, huber=use_huber) for it in items]).astype(np.float32)
            yt = np.array([int(it["target"]) for it in items], np.int64)
            # query sessions
            q_sess = []
            for it in items:
                m0 = it["members"][0]
                q_sess.append(m0.block_key.split("/")[-1])

            Lrg = adapter_logits(model_rg, embed_whitened(st, Xr), p_rg, device)
            Lcz = adapter_logits(model_cz, embed_whitened(st_cz, Xc), p_cz, device)
            Llda = embed_whitened(st, Xr) @ st["centroids_n"].T
            Z = blend([Lrg, Lcz, Llda])

            if head in ("H2_S3_InSession_Shrinkage", "H2") and tname == "S3":
                # Train-only session prototypes (NO query labels — prior leak fixed).
                Zq = embed_whitened(st, Xr)
                Lsh = _session_shrink_query_logits(
                    Zw, y, sess, Zq, q_sess, classes, alpha=alpha
                )
                Z = blend([Lrg, Lcz, Lsh], (0.4, 0.3, 0.3))

            # High-ceiling v2 heads (blend on inner OOF with closed-set bank)
            if head in ("H6_v2_STA_Whitened_ForwardV1", "H6_Forward_V1_DigitalTwin") and cfg.get("v2", head.startswith("H6_v2")):
                try:
                    from siclink.autoresearch.heads_v2 import h6_v2_logits

                    L_v1 = h6_v2_logits(
                        X_train=Zw,
                        y_train=y,
                        sess_train=sess,
                        X_query=embed_whitened(st, Xr),
                        sess_query=q_sess,
                        bin_pics=bin_pics,
                        classes=classes,
                        device=device,
                        epochs=max(4, epochs // 2),
                    )
                    Z = blend([Z, L_v1], (0.55, 0.45))
                except Exception as e:
                    print(f"  H6_v2 fallback: {e}", flush=True)

            if head in ("H8_v2_OpenSet_S1", "H8_S1_Retinotopic_CrispManifold") and tname == "S1":
                if cfg.get("v2", head.startswith("H8_v2")):
                    try:
                        from siclink.autoresearch.heads_v2 import h8_v2_spatial_logits

                        L_sp = h8_v2_spatial_logits(
                            X_train=Zw,
                            y_train=y,
                            X_query=embed_whitened(st, Xr),
                            bin_pics=bin_pics,
                            classes=classes,
                        )
                        Z = blend([Z, L_sp], (0.5, 0.5))
                    except Exception as e:
                        print(f"  H8_v2 fallback: {e}", flush=True)

            Zi = row_zscore(csls_debias(Z, beta=beta, hub_means=hub))
            rng = np.random.default_rng(0 if mouse == "mice1" else 1)
            # Anti-proxy: full_fold=True (or FULL_FOLD=1) uses entire Val-S* — no n≤400.
            full_fold = bool(cfg.get("full_fold", False)) or (
                str(__import__("os").environ.get("FULL_FOLD", "")).lower() in ("1", "true", "yes")
            )
            if full_fold:
                expected = {"S1": 340, "S2": 2408, "S3": 7224}[tname]
                assert len(items) == expected, (
                    f"full_fold {mouse}/{tname}: got n={len(items)} expected {expected}"
                )
                idx = np.arange(len(items))
                # Soft-IoU MBR on full fold (tractable); ExactPair MBR only on ≤400 proxy.
                t_mbr = time.perf_counter()
                print(
                    f"  fold{fold} {mouse}/{tname} soft_mbr n={len(idx)}…",
                    flush=True,
                )
                pred = soft_mbr(Zi[idx], classes, S, tau=tau, top_m=top_m, K=64)
                print(
                    f"  fold{fold} {mouse}/{tname} soft_mbr done {time.perf_counter()-t_mbr:.1f}s",
                    flush=True,
                )
                decode = "soft_mbr"
            else:
                n_take = min(len(items), 340 if tname == "S1" else 400)
                idx = (
                    np.arange(len(items))
                    if len(items) <= n_take
                    else rng.choice(len(items), n_take, replace=False)
                )
                pred = exact_mbr(Zi[idx], classes, S, memo, tau=tau, top_m=top_m, K=64)
                decode = "exact_mbr"
            n_workers = 8 if full_fold else 1
            sc = eval_ocf_closed_bank(pred, yt[idx], bin_pics, memo, n_workers=n_workers)
            key = f"{mouse}/{tname}"
            out["per_mouse"][key] = {
                "ocf": float(sc.mean()),
                "n": int(len(sc)),
                "cfg": cfg,
                "full_fold": full_fold,
                "decode": decode,
            }
            print(
                f"  fold{fold} {key} {head} OCF={sc.mean():.3f} n={len(sc)} "
                f"full_fold={full_fold} decode={decode}",
                flush=True,
            )

    for tname in ("S1", "S2", "S3"):
        vals = [v["ocf"] for k, v in out["per_mouse"].items() if k.endswith("/" + tname)]
        out["tasks"][tname] = float(np.mean(vals)) if vals else float("nan")
    memo.save()
    return out


def two_fold_eval(head: str, cfg: dict, epochs: int = 8) -> dict:
    from siclink.features import load_pictures

    t0 = time.perf_counter()
    device = pick_device()
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    S = np.load(CACHE / "S_soft_iou.npz")["S"].astype(np.float32)
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    G = len(bin_pics)
    for (i, j), v in list(memo._dict.items()):
        if i < G and j < G:
            S[i, j] = v
    np.fill_diagonal(S, 100.0)
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)
    folds = {}
    for fold in (0, 1):
        folds[f"fold{fold}"] = run_fold_head(
            fold=fold,
            head=head,
            device=device,
            bin_pics=bin_pics,
            S=S,
            memo=memo,
            targets_emb=targets,
            epochs=epochs,
            cfg=cfg,
        )
    summary = {"head": head, "cfg": cfg, "folds": folds, "two_fold": {}, "elapsed_sec": time.perf_counter() - t0}
    for t in ("S1", "S2", "S3"):
        a = folds["fold0"]["tasks"].get(t, float("nan"))
        b = folds["fold1"]["tasks"].get(t, float("nan"))
        if np.isfinite(a) and np.isfinite(b):
            summary["two_fold"][t] = {"fold0": a, "fold1": b, "mean": 0.5 * (a + b), "delta_folds": abs(a - b)}
    AR.mkdir(parents=True, exist_ok=True)
    (AR / f"cv_{head}.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary
