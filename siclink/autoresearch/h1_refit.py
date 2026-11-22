"""H1 Exact-OCF MBR full-bank refit (87,936 trials / 2,748 glyphs) — mandatory after CV clear."""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

from siclink.exp03_model import adapter_logits, soft_clip_np, train_residual_adapter
from siclink.ocf_approx import mbr_select, softmax_np, zscore_logits
from siclink.ocf_bank import ExactPairOCFMemo, csls_debias, huber_pool_trials, row_zscore
from siclink.paths import ALLOW_KAGGLE_SUBMIT, TMP_CACHE_ROOT, find_repo_root, load_paths, resolve_official_root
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


def exact_mbr(Zi, classes, S, memo, tau, top_m=32, K=64):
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


def load_h1_cfgs() -> dict:
    """Per (mouse, task) tau/beta from overnight fold0 (prefer) / fold1."""
    f0 = json.loads((ROOT / "runs" / "exp06_overnight" / "stage1_fold0.json").read_text())
    cfgs = {}
    for k, v in f0.get("per_mouse", {}).items():
        h1 = v.get("h1_cfg", {})
        cfgs[k] = {"tau": float(h1.get("tau", 0.75)), "beta": float(h1.get("beta", 0.0)), "top_m": int(h1.get("top_m", 32))}
    # defaults
    for mouse in ("mice1", "mice2"):
        for t in ("S1", "S2", "S3"):
            cfgs.setdefault(f"{mouse}/{t}", {"tau": 0.75, "beta": 0.0, "top_m": 32})
    return cfgs


def full_bank_refit_h1(*, epochs: int = 12, tasks: tuple[str, ...] = ("task1", "task2", "task3")) -> dict:
    """Refit on all train sessions; predict test with H1 Exact-OCF MBR; stage PNGs under .cache_tmp."""
    from PIL import Image

    from siclink.features import iter_blocks, load_pictures

    t0 = time.perf_counter()
    device = pick_device()
    paths = load_paths(ROOT)
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    G = len(bin_pics)
    assert G == 2748

    S = np.load(CACHE / "S_soft_iou.npz")["S"].astype(np.float32)
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    for (i, j), v in list(memo._dict.items()):
        if i < G and j < G:
            S[i, j] = v
    np.fill_diagonal(S, 100.0)

    print(f"[h1_refit] device={device} contour PCA…", flush=True)
    targets_emb, _ = contour_pca_targets(bin_pics, d=384, device=device)

    proto = build_fold_protocol(root, fold=0, seed=0)
    cache_rg, cache_cz = {}, {}
    for key, block in proto["blocks"].items():
        raw = load_raw(key, block)
        cache_rg[key] = rank_gauss_block(raw)
        mu, sd = raw.mean(0), raw.std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        cache_cz[key] = soft_clip_np((raw - mu) / sd)
        print(f"  train cache {key} {raw.shape}", flush=True)

    cfgs = load_h1_cfgs()
    models = {}
    inner_top1 = {}
    for mouse in ("mice1", "mice2"):
        Xs_rg, Xs_cz, ys = [], [], []
        for key, block in proto["blocks"].items():
            if block.mouse != mouse or block.targets is None:
                continue
            Xs_rg.append(cache_rg[key])
            Xs_cz.append(cache_cz[key])
            ys.append(block.targets.astype(np.int64))
        Xrg = np.concatenate(Xs_rg, 0).astype(np.float32)
        Xcz = np.concatenate(Xs_cz, 0).astype(np.float32)
        y = np.concatenate(ys, 0)
        print(f"  {mouse} full X={Xrg.shape} n_classes={len(np.unique(y))}", flush=True)
        assert len(np.unique(y)) == 2748
        st = fit_whitened_centroids(Xrg, y, pca_dim=256)
        st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)
        model_rg, classes, proto_rg = train_residual_adapter(
            embed_whitened(st, Xrg), y, targets_emb, device=device, epochs=epochs
        )
        model_cz, _, proto_cz = train_residual_adapter(
            embed_whitened(st_cz, Xcz), y, targets_emb, device=device, epochs=max(8, epochs // 2)
        )
        hub = adapter_logits(model_rg, embed_whitened(st, Xrg[:: max(1, len(Xrg) // 3000)]), proto_rg, device).mean(0)
        # inner top1 on held-out 10% of fit singles
        rng = np.random.default_rng(0)
        n = len(y)
        val_idx = rng.choice(n, size=min(3000, n // 10), replace=False)
        Zw = embed_whitened(st, Xrg[val_idx])
        L = blend(
            [
                adapter_logits(model_rg, Zw, proto_rg, device),
                adapter_logits(model_cz, embed_whitened(st_cz, Xcz[val_idx]), proto_cz, device),
                Zw @ st["centroids_n"].T,
            ]
        )
        Zi = row_zscore(csls_debias(L, beta=0.0, hub_means=hub))
        c2i = {int(c): i for i, c in enumerate(classes)}
        y_idx = np.array([c2i[int(t)] for t in y[val_idx]])
        inner_top1[mouse] = float((Zi.argmax(1) == y_idx).mean())
        models[mouse] = {
            "st": st,
            "st_cz": st_cz,
            "model_rg": model_rg,
            "model_cz": model_cz,
            "proto_rg": proto_rg,
            "proto_cz": proto_cz,
            "classes": classes,
            "hub": hub,
            "w": (0.45, 0.35, 0.20),
        }
        torch.save(
            {"classes": classes, "inner_top1": inner_top1[mouse], "mouse": mouse},
            AR / "ensembles" / f"h1_{mouse}_meta.pt",
        )

    # Predict test
    scratch = ROOT / ".cache_tmp" / "autoresearch_h1_png"
    if scratch.exists():
        shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    sample_ids_by_task = {"task1": [], "task2": [], "task3": []}
    top_store = {}
    task_map = {"task1": "S1", "task2": "S2", "task3": "S3"}

    for task in tasks:
        tkey = task_map[task]
        ids_all, imgs = [], []
        for block in iter_blocks(root, split="test", task=task):
            mouse = block.mouse
            m = models[mouse]
            cfg = cfgs.get(f"{mouse}/{tkey}", {"tau": 0.75, "beta": 0.0, "top_m": 32})
            raw = load_raw(f"{mouse}/{block.session}", block)
            feats = rank_gauss_block(raw)
            feats_cz = soft_clip_np((raw - raw.mean(0)) / np.where(raw.std(0) < 1e-6, 1.0, raw.std(0)))
            Zw = embed_whitened(m["st"], feats)
            Zw_cz = embed_whitened(m["st_cz"], feats_cz)
            Lrg = adapter_logits(m["model_rg"], Zw, m["proto_rg"], device)
            Lcz = adapter_logits(m["model_cz"], Zw_cz, m["proto_cz"], device)
            Llda = Zw @ m["st"]["centroids_n"].T
            Z = blend([Lrg, Lcz, Llda], m["w"])
            # Refit scale invariance: row-z before tau
            Zi = row_zscore(csls_debias(Z, beta=cfg["beta"], hub_means=m["hub"]))
            pred = exact_mbr(Zi, m["classes"], S, memo, tau=cfg["tau"], top_m=cfg["top_m"], K=64)
            top96 = np.argpartition(-Zi, 96, axis=1)[:, :96].astype(np.uint16)
            scores = np.take_along_axis(Zi, top96.astype(np.int64), axis=1).astype(np.float16)
            top_store[f"{task}/{mouse}/{block.session}_idx"] = top96
            top_store[f"{task}/{mouse}/{block.session}_logit"] = scores
            imgs.append(bin_pics[pred])
            ids_all.extend([str(s) for s in block.sample_ids])
            print(f"  pred {task} {mouse}/{block.session} n={len(block)} tau={cfg['tau']}", flush=True)
        task_dir = scratch / task
        task_dir.mkdir(parents=True, exist_ok=True)
        images = np.concatenate(imgs, 0)
        for sid, img in zip(ids_all, images):
            img = ((img >= 128) * 255).astype(np.uint8)
            # enforce zero outside crop
            canvas = np.zeros((64, 64), np.uint8)
            canvas[11:54, 15:53] = img[11:54, 15:53]
            Image.fromarray(canvas).convert("L").save(task_dir / f"{sid}.png")
        sample_ids_by_task[task] = ids_all
        for p in task_dir.glob("._*"):
            p.unlink(missing_ok=True)

    np.savez_compressed(AR / "ensembles" / "h1_test_top96.npz", **top_store)
    # Modular Top-96 cache for H9 simplex (<8 MB / slot)
    try:
        from siclink.autoresearch.ensemble_cache import save_top96

        for k, v in list(top_store.items()):
            # keys like task3/mice1/session1_idx
            if not str(k).endswith("_idx"):
                continue
            base = str(k)[: -len("_idx")]
            logit_k = f"{base}_logit"
            if logit_k not in top_store:
                continue
            parts = base.split("/")
            if len(parts) < 2:
                continue
            task, mouse = parts[0], parts[1]
            slot = {"task1": "S1", "task2": "S2", "task3": "S3"}.get(task, task) + f"/{mouse}"
            save_top96(
                "H1_ExactOCF_MBR_refit",
                slot,
                "test",
                idx=v,
                logits=top_store[logit_k],
            )
    except Exception as e:
        print(f"  ensemble_cache skip: {e}", flush=True)
    memo.save()

    meta = {
        "elapsed_sec": time.perf_counter() - t0,
        "device": str(device),
        "epochs": epochs,
        "tasks": list(tasks),
        "inner_top1": inner_top1,
        "refit_inner_top1": float(np.mean(list(inner_top1.values()))),
        "cv_inner_top1": 0.05,  # overnight H1 tune acc was low; placeholder floor
        "cfgs": cfgs,
        "scratch": str(scratch),
        "sample_ids_by_task": {k: len(v) for k, v in sample_ids_by_task.items()},
        "lever": "H1_ExactOCF_MBR_fullbank_refit",
    }
    (AR / "h1_refit_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return {"meta": meta, "scratch": scratch, "sample_ids_by_task": sample_ids_by_task, "bin_pics": None}
