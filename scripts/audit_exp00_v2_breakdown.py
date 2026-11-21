#!/usr/bin/env python3
"""Step 0: print exp00_v2 Fold-0 diagnostics + Top-k on 2408 vs full 2748 galleries.

No Kaggle submit. Caches stay on the data volume.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from siclink.features import compact_v1_features  # noqa: E402
from siclink.metrics import equal_mean  # noqa: E402
from siclink.paths import (  # noqa: E402
    ALLOW_KAGGLE_SUBMIT,
    ensure_volume_tmpdir,
    load_paths,
    resolve_official_root,
)
from siclink.postprocess import ACTIVE_CROP, PostParams, apply_postprocess, binarize_glyphs  # noqa: E402
from siclink.validation import build_fold_protocol  # noqa: E402

assert ALLOW_KAGGLE_SUBMIT is False


def _pool(cache, item) -> np.ndarray:
    xs = [cache[m.block_key][m.sample_index] for m in item["members"]]
    return np.mean(np.stack(xs, 0), 0).astype(np.float32)


def _stack(cache, items):
    X = np.stack([_pool(cache, it) for it in items], 0).astype(np.float32)
    y = np.array([int(it["target"]) for it in items], dtype=np.int64)
    return X, y


def _fit_proto(X, y, pca_dim=256):
    classes = np.unique(y)
    d = int(min(pca_dim, X.shape[0] - 1, X.shape[1]))
    pca = PCA(n_components=d, random_state=0)
    Z = pca.fit_transform(X).astype(np.float32)
    resid = []
    for c in classes:
        zc = Z[y == c]
        resid.append(zc - zc.mean(0, keepdims=True))
    R = np.concatenate(resid, 0)
    lw = LedoitWolf().fit(R.astype(np.float64))
    evals, evecs = np.linalg.eigh(lw.covariance_)
    evals = np.clip(evals, 1e-6, None)
    W = (evecs * (1.0 / np.sqrt(evals))) @ evecs.T
    W = W.astype(np.float32)
    Zw = (Z @ W).astype(np.float32)
    C = np.stack([Zw[y == c].mean(0) for c in classes]).astype(np.float32)
    Cn = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-8)
    return {"pca": pca, "W": W, "classes": classes.astype(np.int64), "centroids_n": Cn}


def _embed(st, X):
    Z = st["pca"].transform(X).astype(np.float32)
    Zw = (Z @ st["W"]).astype(np.float32)
    return Zw / (np.linalg.norm(Zw, axis=1, keepdims=True) + 1e-8)


def _topk(sim, yi, ks=(1, 5, 20)):
    order = np.argsort(-sim, axis=1)
    return {f"top{k}_acc": float((order[:, :k] == yi[:, None]).any(1).mean()) for k in ks}


def _fit_m1(Xtr, ytr, bin_pics):
    r0, r1, c0, c1 = ACTIVE_CROP
    crop = bin_pics[ytr][:, r0:r1, c0:c1].reshape(len(ytr), -1).astype(np.float32) / 255.0
    mean = crop.mean(0, keepdims=True)
    xc = crop - mean
    k = min(96, xc.shape[0] - 1, xc.shape[1])
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    basis = vt[:k].astype(np.float32)
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.array([1e2, 1e3, 1e4, 5e4])))
    model.fit(Xtr, (xc @ basis.T).astype(np.float32))
    return model, basis, mean, (r0, r1, c0, c1)


def _crop_bank(bin_pics):
    r0, r1, c0, c1 = ACTIVE_CROP
    crop = bin_pics[:, r0:r1, c0:c1].reshape(len(bin_pics), -1).astype(np.float32) / 255.0
    crop = crop - crop.mean(1, keepdims=True)
    n = np.linalg.norm(crop, axis=1, keepdims=True) + 1e-8
    return crop / n


def main():
    ensure_volume_tmpdir()
    t0 = time.perf_counter()
    paths = load_paths(ROOT)
    metrics_path = paths.runs / "exp00_v2" / "official_fold0" / "metrics.json"
    stored = json.loads(metrics_path.read_text(encoding="utf-8"))

    print("=" * 72)
    print("exp00_v2 Fold-0 STORED primary pipeline (from metrics.json)")
    print("=" * 72)
    primary = stored["pipelines"]["primary_S1open_S2S3top1"]
    print(
        f"MACRO  S1={primary['S1']:.4f}  S2={primary['S2']:.4f}  S3={primary['S3']:.4f}  "
        f"Equal_Mean={primary['equal_mean']:.4f}  "
        f"CI95={primary['bootstrap']['ci95']}"
    )
    for mouse in ("mice1", "mice2"):
        pm = stored["per_mouse"][mouse]
        s1 = pm["S1"]["seen_prototype_knn"]
        s2 = pm["S2"]["top1_glyph"]
        s3 = pm["S3"]["top1_glyph"]
        em = equal_mean(s1, s2, s3)
        print(f"{mouse} S1={s1:.4f}  S2={s2:.4f}  S3={s3:.4f}  Equal_Mean={em:.4f}")
        acc = stored["accuracy"][mouse]
        for t in ("S2", "S3"):
            a = acc[t]
            print(
                f"  {t} Top1/5/20 (gallery=2408 seen centroids) = "
                f"{a['top1_acc']:.4%} / {a['top5_acc']:.4%} / {a['top20_acc']:.4%}  n={a['n']}"
            )

    print()
    print("=" * 72)
    print("Fit-count explanation (protocol structure)")
    print("=" * 72)
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    proto = build_fold_protocol(root, fold=0, seed=0)
    fit = proto["train_fit"]
    n_members = sum(len(it["members"]) for it in fit)
    print(f"heldout={proto['heldout_session']} train_sessions={proto['train_sessions']}")
    print(f"train_fit GROUPS = {len(fit)}  (= 2 mice × 3 sessions × 2408 seen glyphs)")
    print(f"sum(members) SINGLE TRIALS = {n_members}  (= groups × 3 fit repeats)")
    print(
        "exp01 Fit=14448 used GROUP-level pooled features (mean of 3 repeats), "
        "not exploded single-trial rows. 43344 = 14448 × 3."
    )

    print()
    print("=" * 72)
    print("Recompute Top-k: gallery=2408 vs gallery=2748 (crop cosine via M1)")
    print("=" * 72)
    bin_pics = binarize_glyphs(proto["pictures"])
    assert len(bin_pics) == 2748
    cache = {k: compact_v1_features(b, standardize_block=True) for k, b in proto["blocks"].items()}
    crop_all = _crop_bank(bin_pics)
    seen = set(int(x) for x in proto["split"].seen_targets)

    out = {"allow_kaggle_submit": False, "mice": {}, "fit_groups": len(fit), "fit_singles": n_members}

    for mouse in ("mice1", "mice2"):
        fit_m = [it for it in fit if it["mouse"] == mouse]
        Xtr, ytr = _stack(cache, fit_m)
        st = _fit_proto(Xtr, ytr)
        m1, basis, mean, box = _fit_m1(Xtr, ytr, bin_pics)
        class_to_i = {int(c): i for i, c in enumerate(st["classes"])}
        mouse_out = {}
        for tname, items_all in (("S2", proto["val_s2"]), ("S3", proto["val_s3"])):
            items = [it for it in items_all if it["mouse"] == mouse]
            X, y = _stack(cache, items)
            # --- gallery 2408: whitened prototype cosine ---
            Xe = _embed(st, X)
            sim2408 = Xe @ st["centroids_n"].T
            yi2408 = np.array([class_to_i[int(t)] for t in y], dtype=np.int64)
            acc2408 = _topk(sim2408, yi2408)
            # --- gallery 2748: M1 predicted crop vs all glyph crops ---
            r0, r1, c0, c1 = box
            Z = m1.predict(X).astype(np.float32)
            pred = (Z @ basis + mean).astype(np.float32)
            pred = pred - pred.mean(1, keepdims=True)
            pred = pred / (np.linalg.norm(pred, axis=1, keepdims=True) + 1e-8)
            sim2748 = pred @ crop_all.T  # (N, 2748)
            # also prototype scores for seen only, -inf for unseen → same as 2408 for true-class rank
            # report both M1-full and proto-with-unseen-masked
            sim_proto_full = np.full((len(y), 2748), -1e9, dtype=np.float32)
            for i, c in enumerate(st["classes"]):
                sim_proto_full[:, int(c)] = sim2408[:, i]
            acc_proto_full = _topk(sim_proto_full, y)
            acc_m1_full = _topk(sim2748, y)
            mouse_out[tname] = {
                "n": int(len(y)),
                "gallery_2408_proto": acc2408,
                "gallery_2748_proto_masked": acc_proto_full,
                "gallery_2748_m1_crop": acc_m1_full,
                "note": (
                    "proto_masked Top-k == 2408 Top-k for S2/S3 (true class always seen; "
                    "unseen get -inf). m1_crop ranks all 2748 via ridge→crop cosine."
                ),
            }
            print(f"{mouse} {tname} n={len(y)}")
            print(
                f"  gallery=2408 proto: "
                f"Top1={acc2408['top1_acc']:.4%} Top5={acc2408['top5_acc']:.4%} Top20={acc2408['top20_acc']:.4%}"
            )
            print(
                f"  gallery=2748 proto_masked: "
                f"Top1={acc_proto_full['top1_acc']:.4%} Top5={acc_proto_full['top5_acc']:.4%} "
                f"Top20={acc_proto_full['top20_acc']:.4%}  (identical to 2408)"
            )
            print(
                f"  gallery=2748 m1_crop: "
                f"Top1={acc_m1_full['top1_acc']:.4%} Top5={acc_m1_full['top5_acc']:.4%} "
                f"Top20={acc_m1_full['top20_acc']:.4%}"
            )
        out["mice"][mouse] = mouse_out

    out["elapsed_sec"] = time.perf_counter() - t0
    dest = paths.runs / "exp00_v2" / "official_fold0" / "topk_gallery_audit.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {dest} elapsed={out['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
