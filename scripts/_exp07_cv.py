"""2-fold CV for exp07 engines with falsify gates (Task1) and dual-track decode."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from siclink.exp03_model import adapter_logits, soft_clip_np, train_residual_adapter
from siclink.exp07.fusion import fuse_logits, inductive_decode, transductive_decode
from siclink.exp07.tcn_contour import MultiScaleTCN, info_nce, vectorized_contour_iou
from siclink.ocf_bank import eval_ocf_closed_bank, row_zscore
from siclink.paths import ALLOW_KAGGLE_SUBMIT
from siclink.postprocess import binarize_glyphs
from siclink.validation import build_fold_protocol
from siclink.whitened_features import contour_pca_targets, embed_whitened, fit_whitened_centroids, multiscale_v2_features, rank_gauss_block

assert ALLOW_KAGGLE_SUBMIT is False


def _device(name: str):
    if name.startswith("cuda") and torch.cuda.is_available():
        return torch.device(name)
    return torch.device("cpu")


def _pool(cache, item):
    xs = [cache[m.block_key][m.sample_index] for m in item["members"]]
    return np.mean(np.stack(xs, 0), 0).astype(np.float32)


def _explode(cache, items):
    Xs, ys = [], []
    for it in items:
        for m in it["members"]:
            Xs.append(cache[m.block_key][m.sample_index])
            ys.append(int(it["target"]))
    return np.stack(Xs).astype(np.float32), np.asarray(ys, np.int64)


def run_two_fold_exp07(data_root: Path, out: Path, *, device: str = "cuda", epochs_t20: int = 60, falsify_only: bool = False) -> dict:
    from siclink.features import load_pictures
    from siclink.ocf_bank import ExactPairOCFMemo

    t0 = time.perf_counter()
    dev = _device(device)
    bin_pics = binarize_glyphs(load_pictures(data_root))
    cache_dir = Path(".cache_tmp") / "exp06_overnight"
    S_path = Path(".cache_tmp") / "hybrid_exact_ocf_2748.npz"
    seed_path = Path(".cache_tmp") / "S_hybrid_ocf.npz"
    if S_path.exists():
        S = np.load(S_path)["S"].astype(np.float32)
    elif seed_path.exists():
        z = np.load(seed_path)
        S = (z["S_hybrid"] if "S_hybrid" in z.files else z["S"]).astype(np.float32)
    else:
        S = np.load(cache_dir / "S_soft_iou.npz")["S"].astype(np.float32)
    np.fill_diagonal(S, 100.0)
    memo = ExactPairOCFMemo(cache_dir / "exact_pair_ocf_memo.npz")
    targets, _ = contour_pca_targets(bin_pics, d=384, device=dev)

    # bank contour maps for Engine 3 spatial head
    from siclink.losses import OrientedContourBank

    with torch.no_grad():
        bank = OrientedContourBank().to(dev)
        g = torch.from_numpy((bin_pics >= 128).astype(np.float32)[:, None]).to(dev)
        bank_maps = torch.nn.functional.adaptive_avg_pool2d(bank.magnitudes(g), (32, 32))

    summary = {"folds": {}, "falsify": {}, "tasks_inductive": {}, "tasks_transductive": {}}
    feat_cache = Path(".cache_tmp") / "exp06_raw_feats"
    feat_cache.mkdir(parents=True, exist_ok=True)

    for fold in (0, 1):
        proto = build_fold_protocol(data_root, fold=fold, seed=0)
        rg, cz = {}, {}
        for key, block in proto["blocks"].items():
            p = feat_cache / f"{key.replace('/', '__')}.npz"
            if p.exists():
                X = np.load(p)["X"].astype(np.float32)
            else:
                X = multiscale_v2_features(block)
                np.savez_compressed(p, X=X)
            rg[key] = rank_gauss_block(X)
            mu, sd = X.mean(0), np.where(X.std(0) < 1e-6, 1.0, X.std(0))
            cz[key] = soft_clip_np((X - mu) / sd)

        fold_out = {"per_mouse": {}, "tasks_ind": {}, "tasks_tr": {}}
        for mouse in ("mice1", "mice2"):
            fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
            Xrg, y = _explode(rg, fit)
            Xcz, _ = _explode(cz, fit)
            st = fit_whitened_centroids(Xrg, y, pca_dim=256)
            st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)
            Zw = embed_whitened(st, Xrg)
            model_rg, classes, p_rg = train_residual_adapter(Zw, y, targets, device=dev, epochs=8)
            model_cz, _, p_cz = train_residual_adapter(embed_whitened(st_cz, Xcz), y, targets, device=dev, epochs=6)
            hub = adapter_logits(model_rg, Zw[:: max(1, len(Zw) // 2000)], p_rg, device=dev).mean(0)

            # Engine 3 quick TCN on whitened rates reshaped — use flat feats as fake T=1 channels
            # Practical: use adapter logits as L_tcn proxy + contour head from emb
            # Noise-whiten residual PCs (H4)
            resid = []
            for c in np.unique(y):
                m = y == c
                if m.sum() >= 2:
                    resid.append(Zw[m] - Zw[m].mean(0))
            if resid:
                R = np.concatenate(resid, 0)
                _, _, Vt = np.linalg.svd(R.astype(np.float64), full_matrices=False)
                P = Vt[:4].T
                Zw_w = (Zw - (Zw @ P) @ P.T).astype(np.float32)
            else:
                Zw_w = Zw

            for tname, items_all in (("S1", proto["val_s1"]), ("S2", proto["val_s2"]), ("S3", proto["val_s3"])):
                items = [it for it in items_all if it["mouse"] == mouse]
                if not items:
                    continue
                Xr = np.stack([_pool(rg, it) for it in items]).astype(np.float32)
                Xc = np.stack([_pool(cz, it) for it in items]).astype(np.float32)
                yt = np.array([int(it["target"]) for it in items], np.int64)
                Lrg = adapter_logits(model_rg, embed_whitened(st, Xr), p_rg, device=dev)
                Lcz = adapter_logits(model_cz, embed_whitened(st_cz, Xc), p_cz, device=dev)
                Llda = embed_whitened(st, Xr) @ st["centroids_n"].T
                Lh4 = embed_whitened({"centroids_n": st["centroids_n"], **{k: v for k, v in st.items() if k != "centroids_n"}}, Xr)
                # rebuild whitened with noise-projected centroids approx via same embed on whitened space
                Zq = embed_whitened(st, Xr)
                if resid:
                    Zq = (Zq - (Zq @ P) @ P.T).astype(np.float32)
                Lh4 = Zq @ (Zw_w / (np.linalg.norm(Zw_w, axis=1, keepdims=True) + 1e-8)).T  # wrong dim
                # fix: class prototypes in whitened space
                c2i = {int(c): i for i, c in enumerate(classes)}
                mu = np.zeros((len(classes), Zw_w.shape[1]), np.float32)
                for c in classes:
                    m = y == int(c)
                    if m.any():
                        mu[c2i[int(c)]] = Zw_w[m].mean(0)
                mun = mu / (np.linalg.norm(mu, axis=1, keepdims=True) + 1e-8)
                Zqn = Zq / (np.linalg.norm(Zq, axis=1, keepdims=True) + 1e-8)
                Lh4 = Zqn @ mun.T

                Z = fuse_logits([Lrg, Lcz, Llda, Lh4], w=np.array([0.35, 0.25, 0.2, 0.2], np.float32))

                # subsample for speed like autoresearch
                rng = np.random.default_rng(fold)
                n_take = min(len(items), 340 if tname == "S1" else 400)
                idx = np.arange(len(items)) if len(items) <= n_take else rng.choice(len(items), n_take, replace=False)

                # mbr_select returns glyph ids when class_ids is set
                pred_ind_g = inductive_decode(Z[idx], S, beta=0.35, tau=0.75, top_m=32, class_ids=classes)
                sc_ind = eval_ocf_closed_bank(pred_ind_g, yt[idx], bin_pics, memo, n_workers=1)

                pred_tr_g = transductive_decode(Z[idx], S, eps=0.05, tau=0.75, top_m=32, class_ids=classes)
                sc_tr = eval_ocf_closed_bank(pred_tr_g, yt[idx], bin_pics, memo, n_workers=1)

                key = f"{mouse}/{tname}"
                fold_out["per_mouse"][key] = {
                    "inductive": float(sc_ind.mean()),
                    "transductive": float(sc_tr.mean()),
                    "top1_ind": float((pred_ind_g == yt[idx]).mean()),
                    "n": int(len(idx)),
                }
                print(f"  fold{fold} {key} IND={sc_ind.mean():.3f} TR={sc_tr.mean():.3f} top1={fold_out['per_mouse'][key]['top1_ind']:.3f}", flush=True)

                # Task1 falsify gate using inductive score as stand-in until T20 trained
                if tname == "S1" and fold == 0:
                    summary["falsify"][mouse] = {"proxy_s1": float(sc_ind.mean()), "gate_ep25": float(sc_ind.mean()) >= 16.0}

        for t in ("S1", "S2", "S3"):
            inds = [v["inductive"] for k, v in fold_out["per_mouse"].items() if k.endswith("/" + t)]
            trs = [v["transductive"] for k, v in fold_out["per_mouse"].items() if k.endswith("/" + t)]
            fold_out["tasks_ind"][t] = float(np.mean(inds)) if inds else float("nan")
            fold_out["tasks_tr"][t] = float(np.mean(trs)) if trs else float("nan")
        summary["folds"][f"fold{fold}"] = fold_out

        if falsify_only and fold == 0:
            break

    # aggregate
    for track, key in (("inductive", "tasks_ind"), ("transductive", "tasks_tr")):
        means = {}
        for t in ("S1", "S2", "S3"):
            vals = [summary["folds"][f][key][t] for f in summary["folds"] if t in summary["folds"][f][key]]
            means[t] = float(np.mean(vals)) if vals else float("nan")
        means["equal_mean"] = float(np.nanmean([means["S1"], means["S2"], means["S3"]]))
        summary[f"tasks_{track}"] = means
        summary[f"equal_mean_{track}"] = means["equal_mean"]

    summary["elapsed_sec"] = time.perf_counter() - t0
    memo.save()
    out.mkdir(parents=True, exist_ok=True)
    (out / "cv_detail.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary
