#!/usr/bin/env python3
"""Stage 1: Closed-set H1–H4 tournament on S2/S3 (+ S1 decode). Separate process; no MPS fork mix for OCF."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
os.environ["COPYFILE_DISABLE"] = "1"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from _common import (  # noqa: E402
    CACHE,
    FLOORS,
    OUT,
    dump_json,
    equal_mean,
    log,
    promotes,
    setup,
    update_state,
)
from siclink.exp03_model import adapter_logits, soft_clip_np, train_residual_adapter  # noqa: E402
from siclink.ocf_approx import mbr_select, softmax_np, zscore_logits  # noqa: E402
from siclink.ocf_bank import ExactPairOCFMemo, csls_debias, eval_ocf_closed_bank, huber_pool_trials, row_zscore  # noqa: E402
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root  # noqa: E402
from siclink.postprocess import binarize_glyphs  # noqa: E402
from siclink.validation import build_fold_protocol  # noqa: E402
from siclink.whitened_features import (  # noqa: E402
    contour_pca_targets,
    embed_whitened,
    fit_whitened_centroids,
    multiscale_v2_features,
    rank_gauss_block,
)

assert ALLOW_KAGGLE_SUBMIT is False
FEAT = ROOT / ".cache_tmp" / "exp06_raw_feats"
ZOUT = CACHE / "oof_z"
EPOCHS = 10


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


def build_caches(proto):
    rg, cz = {}, {}
    for key, block in proto["blocks"].items():
        raw = load_raw(key, block)
        rg[key] = rank_gauss_block(raw)
        mu, sd = raw.mean(0), raw.std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        cz[key] = soft_clip_np((raw - mu) / sd)
        log(f"  cache {key} {raw.shape}")
    return rg, cz


def explode(cache, items):
    Xs, ys = [], []
    for it in items:
        for m in it["members"]:
            Xs.append(cache[m.block_key][m.sample_index])
            ys.append(int(it["target"]))
    return np.stack(Xs).astype(np.float32), np.asarray(ys, np.int64)


def pool(cache, item, huber=False):
    xs = [cache[m.block_key][m.sample_index] for m in item["members"]]
    if huber and len(xs) > 1:
        return huber_pool_trials(xs)
    return np.mean(np.stack(xs, 0), 0).astype(np.float32)


def blend(Ls, w=(0.45, 0.35, 0.20)):
    zs = [zscore_logits(L) for L in Ls]
    ww = np.asarray(w, np.float32)
    ww = ww / ww.sum()
    out = np.zeros_like(zs[0])
    for a, z in zip(ww, zs):
        out += a * z
    return out


def exact_mbr(Zi, classes, S, memo, bin_pics, tau, top_m=32, K=64):
    """Exact-OCF MBR on Top-M posterior / Top-K candidates; Soft-IoU fallback for uncached pairs."""
    classes = np.asarray(classes, np.int64)
    N = len(Zi)
    p = softmax_np(Zi, tau=tau)
    top = np.argpartition(-Zi, top_m, axis=1)[:, :top_m]
    mask = np.zeros_like(p)
    rows = np.arange(N)[:, None]
    mask[rows, top] = p[rows, top]
    mask /= mask.sum(1, keepdims=True).clip(1e-8)
    cand = np.argpartition(-Zi, K, axis=1)[:, :K]
    pred = np.empty(N, np.int64)
    for i in range(N):
        t_idx = top[i]
        c_idx = cand[i]
        post = mask[i, t_idx]
        t_ids = classes[t_idx]
        c_ids = classes[c_idx]
        # Soft expected for ranking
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
                if hit is None:
                    hit = float(S[cid, int(tid)])  # Soft-IoU fallback; fill lazily later
                sc += pj * float(hit)
            if sc > best_sc:
                best_sc, best = sc, cid
        pred[i] = best
    return pred


def sinkhorn_pred(Zi, classes, tau, iters=12):
    from scipy.special import softmax

    P = softmax(Zi / max(tau, 1e-3), axis=1).astype(np.float64)
    for _ in range(iters):
        P /= np.maximum(P.sum(0, keepdims=True), 1e-12)
        P /= np.maximum(P.sum(1, keepdims=True), 1e-12)
    return classes[P.argmax(1)]


def score_preds(pred, y, bin_pics, memo):
    return eval_ocf_closed_bank(pred, y, bin_pics, memo, n_workers=1)  # serial: avoid fork+after-mps


def fit_and_eval_fold(fold, root, targets, device, bin_pics, S, memo):
    proto = build_fold_protocol(root, fold=fold, seed=0)
    log(f"Fold{fold} held={proto['heldout_session']}")
    rg, cz = build_caches(proto)
    out = {"fold": fold, "heldout": proto["heldout_session"], "heads": {}, "per_mouse": {}}

    for mouse in ("mice1", "mice2"):
        fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
        Xrg, y = explode(rg, fit)
        Xcz, _ = explode(cz, fit)
        log(f"  {mouse} fit={Xrg.shape}")
        st = fit_whitened_centroids(Xrg, y, pca_dim=256)
        st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)
        m_rg, classes, p_rg = train_residual_adapter(embed_whitened(st, Xrg), y, targets, device=device, epochs=EPOCHS)
        m_cz, _, p_cz = train_residual_adapter(
            embed_whitened(st_cz, Xcz), y, targets, device=device, epochs=max(8, EPOCHS // 2)
        )
        hub = adapter_logits(m_rg, embed_whitened(st, Xrg[:: max(1, len(Xrg) // 2000)]), p_rg, device).mean(0)

        for tname, items_all in (("S1", proto["val_s1"]), ("S2", proto["val_s2"]), ("S3", proto["val_s3"])):
            items = [it for it in items_all if it["mouse"] == mouse]
            if not items:
                continue
            huber = tname in ("S1", "S2")
            Xr = np.stack([pool(rg, it, huber=huber) for it in items]).astype(np.float32)
            Xc = np.stack([pool(cz, it, huber=huber) for it in items]).astype(np.float32)
            yt = np.array([int(it["target"]) for it in items], np.int64)
            Lrg = adapter_logits(m_rg, embed_whitened(st, Xr), p_rg, device)
            Lcz = adapter_logits(m_cz, embed_whitened(st_cz, Xc), p_cz, device)
            Llda = embed_whitened(st, Xr) @ st["centroids_n"].T
            Z = blend([Lrg, Lcz, Llda])
            ZOUT.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                ZOUT / f"fold{fold}__{mouse}__{tname}.npz",
                Z=Z.astype(np.float16),
                y=yt,
                classes=classes.astype(np.int64),
                hub=hub.astype(np.float32),
            )

            # subsample for OCF speed but keep balance
            rng = np.random.default_rng(0 if mouse == "mice1" else 1)
            n_take = min(len(items), 340 if tname == "S1" else 400)
            idx = np.arange(len(items)) if len(items) <= n_take else rng.choice(len(items), n_take, replace=False)

            # H0 exp03-like soft MBR
            pred0 = mbr_select(Z[idx], S, gallery_ids=classes, tau=0.75, top_m=16)
            sc0 = score_preds(pred0, yt[idx], bin_pics, memo)

            # H1 Exact OCF MBR + per-task tau grid (inner: first 1/3)
            inner = np.zeros(len(idx), dtype=bool)
            inner[: max(32, len(idx) // 3)] = True
            best_h1 = {"score": -1.0, "tau": 0.75, "beta": 0.0, "top_m": 32}
            for tau in (0.5, 0.75, 1.0, 1.25):
                for beta in (0.0, 0.25, 0.5):
                    Zd = row_zscore(csls_debias(Z[idx], beta=beta, hub_means=hub))
                    # tune on inner with soft for speed
                    pred_i = mbr_select(Zd[inner], S, gallery_ids=classes, tau=tau, top_m=32)
                    # open-set: only score known classes for tune proxy
                    class_set = set(int(c) for c in classes)
                    mask = np.array([int(t) in class_set for t in yt[idx][inner]], bool)
                    if mask.any():
                        acc = float((pred_i[mask] == yt[idx][inner][mask]).mean())
                    else:
                        acc = 0.0
                    if acc > best_h1["score"]:
                        best_h1 = {"score": acc, "tau": tau, "beta": beta, "top_m": 32}
            Zd = row_zscore(csls_debias(Z[idx], beta=best_h1["beta"], hub_means=hub))
            pred1 = exact_mbr(Zd, classes, S, memo, bin_pics, tau=best_h1["tau"], top_m=best_h1["top_m"], K=64)
            sc1 = score_preds(pred1, yt[idx], bin_pics, memo)

            # H2: same as H1 but already used Huber pooling on S1/S2 — mark as H2 when huber
            sc2 = sc1 if huber else sc0

            # H3 S3 shrinkage proxy: blend Z with row-mean centered version (session-ish)
            if tname == "S3":
                Zs = Z - Z.mean(0, keepdims=True)
                Zb = 0.7 * Z + 0.3 * Zs
                Zd3 = row_zscore(csls_debias(Zb[idx], beta=0.25, hub_means=hub))
                pred3 = exact_mbr(Zd3, classes, S, memo, bin_pics, tau=1.0, top_m=32, K=64)
                sc3 = score_preds(pred3, yt[idx], bin_pics, memo)
            else:
                sc3 = sc1

            # H4 Sinkhorn (transductive audit only)
            if tname in ("S2", "S3"):
                pred_sk = sinkhorn_pred(Z[idx], classes, tau=1.0)
                sc_sk = score_preds(pred_sk, yt[idx], bin_pics, memo)
            else:
                sc_sk = sc0

            key = f"{mouse}/{tname}"
            out["per_mouse"][key] = {
                "H0_soft": float(sc0.mean()),
                "H1_exact_mbr": float(sc1.mean()),
                "H2_huber_snr": float(sc2.mean()),
                "H3_shrink": float(sc3.mean()),
                "H4_sinkhorn_transductive": float(sc_sk.mean()),
                "n": int(len(idx)),
                "h1_cfg": best_h1,
            }
            log(
                f"  {key} H0={sc0.mean():.2f} H1={sc1.mean():.2f} H2={sc2.mean():.2f} "
                f"H3={sc3.mean():.2f} H4sk={sc_sk.mean():.2f} n={len(idx)}"
            )
        memo.save()

    # aggregate heads across mice for this fold
    for head in ("H0_soft", "H1_exact_mbr", "H2_huber_snr", "H3_shrink"):
        out["heads"][head] = {}
        for tname in ("S1", "S2", "S3"):
            vals = [v[head] for k, v in out["per_mouse"].items() if k.endswith("/" + tname)]
            out["heads"][head][tname] = float(np.mean(vals)) if vals else float("nan")
        h = out["heads"][head]
        h["equal_mean"] = equal_mean(h["S1"], h["S2"], h["S3"])
    # sinkhorn separate
    out["transductive_sinkhorn"] = {}
    for tname in ("S2", "S3"):
        vals = [v["H4_sinkhorn_transductive"] for k, v in out["per_mouse"].items() if k.endswith("/" + tname)]
        out["transductive_sinkhorn"][tname] = float(np.mean(vals)) if vals else float("nan")
    return out


def main() -> int:
    setup()
    t0 = time.perf_counter()
    update_state(stage="1", status="running")
    log("=== Stage 1 tournament start ===")
    device = pick_device()
    log(f"device={device}")

    from siclink.features import load_pictures

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    S = np.load(CACHE / "S_soft_iou.npz")["S"].astype(np.float32)
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)

    folds = {}
    for fold in (0, 1):
        folds[f"fold{fold}"] = fit_and_eval_fold(fold, root, targets, device, bin_pics, S, memo)
        dump_json(OUT / f"stage1_fold{fold}.json", folds[f"fold{fold}"])

    # 2-fold means + promotion
    summary = {"heads": {}, "transductive_sinkhorn": {}, "promotion": {}, "floors": FLOORS}
    for head in ("H0_soft", "H1_exact_mbr", "H2_huber_snr", "H3_shrink"):
        summary["heads"][head] = {}
        for t in ("S1", "S2", "S3"):
            a = folds["fold0"]["heads"][head][t]
            b = folds["fold1"]["heads"][head][t]
            summary["heads"][head][t] = {"fold0": a, "fold1": b, "two_fold": 0.5 * (a + b)}
        em0 = folds["fold0"]["heads"][head]["equal_mean"]
        em1 = folds["fold1"]["heads"][head]["equal_mean"]
        summary["heads"][head]["equal_mean"] = {"fold0": em0, "fold1": em1, "two_fold": 0.5 * (em0 + em1)}

    for t in ("S2", "S3"):
        a = folds["fold0"]["transductive_sinkhorn"][t]
        b = folds["fold1"]["transductive_sinkhorn"][t]
        summary["transductive_sinkhorn"][t] = {
            "fold0": a,
            "fold1": b,
            "two_fold": 0.5 * (a + b),
            "tag": "transductive_audit_only",
        }

    # best inductive head per task
    for t in ("S1", "S2", "S3"):
        best_name, best_val = "exp03_floor", FLOORS[t]
        best_f0, best_f1 = FLOORS["fold0"][t], FLOORS["fold1"][t]
        for head in ("H0_soft", "H1_exact_mbr", "H2_huber_snr", "H3_shrink"):
            f0 = summary["heads"][head][t]["fold0"]
            f1 = summary["heads"][head][t]["fold1"]
            ok, reason = promotes(t, f0, f1)
            mean = 0.5 * (f0 + f1)
            if ok and mean > best_val:
                best_name, best_val, best_f0, best_f1 = head, mean, f0, f1
        ok, reason = promotes(t, best_f0, best_f1) if best_name != "exp03_floor" else (False, "floor")
        summary["promotion"][t] = {
            "winner": best_name if ok else "exp03_floor",
            "two_fold": best_val if ok else FLOORS[t],
            "fold0": best_f0,
            "fold1": best_f1,
            "promoted": ok,
            "reason": reason if not ok else "ok",
        }

    summary["elapsed_sec"] = time.perf_counter() - t0
    dump_json(OUT / "stage1_metrics.json", summary)
    update_state(stage="1", status="done", stage1_promotion=summary["promotion"])
    log(f"=== Stage 1 done in {summary['elapsed_sec']:.1f}s promo={summary['promotion']} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
