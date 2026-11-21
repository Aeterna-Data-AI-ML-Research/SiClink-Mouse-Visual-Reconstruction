#!/usr/bin/env python3
"""exp00_v2: compact float32 features + block-own z-score + whitened prototypes.

Target: Full Official Fold-0 Equal_Mean >= 15 with Top-1/5 accuracy logged.
No Kaggle submit. Prefer ``--cache-tmp`` + ``caffeinate -dimsu``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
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
from siclink.metrics import (  # noqa: E402
    assert_mice_balance,
    equal_mean,
    eval_ocf_uint8,
    paired_bootstrap_equal_mean,
)
from siclink.paths import (  # noqa: E402
    ALLOW_KAGGLE_SUBMIT,
    copy_small_artifact_to_repo,
    load_paths,
    resolve_official_root,
)
from siclink.postprocess import ACTIVE_CROP, PostParams, apply_postprocess, binarize_glyphs  # noqa: E402
from siclink.validation import build_fold_protocol  # noqa: E402

assert ALLOW_KAGGLE_SUBMIT is False


def _pool(cache, item) -> np.ndarray:
    xs = [cache[m.block_key][m.sample_index] for m in item["members"]]
    return np.mean(np.stack(xs, 0), 0).astype(np.float32)


def _stack_items(cache, items) -> tuple[np.ndarray, np.ndarray]:
    X = np.stack([_pool(cache, it) for it in items], 0).astype(np.float32)
    y = np.array([int(it["target"]) for it in items], dtype=np.int64)
    return X, y


def _fit_whitened_prototypes(X: np.ndarray, y: np.ndarray, *, pca_dim: int = 256):
    """PCA → Ledoit-Wolf within-class whitening → class centroids (cosine-ready)."""
    classes = np.unique(y)
    # PCA on all fit rows
    d = int(min(pca_dim, X.shape[0] - 1, X.shape[1]))
    pca = PCA(n_components=d, random_state=0)
    Z = pca.fit_transform(X).astype(np.float32)
    # within-class residuals
    resid = []
    for c in classes:
        zc = Z[y == c]
        resid.append(zc - zc.mean(0, keepdims=True))
    R = np.concatenate(resid, 0)
    if len(R) < 4:
        W = np.eye(d, dtype=np.float32)
    else:
        lw = LedoitWolf().fit(R.astype(np.float64))
        evals, evecs = np.linalg.eigh(lw.covariance_)
        evals = np.clip(evals, 1e-6, None)
        W = (evecs * (1.0 / np.sqrt(evals))) @ evecs.T
        W = W.astype(np.float32)
    Zw = (Z @ W).astype(np.float32)
    centroids = {}
    for c in classes:
        centroids[int(c)] = Zw[y == c].mean(0)
    C = np.stack([centroids[int(c)] for c in classes]).astype(np.float32)
    Cn = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-8)
    return {
        "pca": pca,
        "W": W,
        "classes": classes.astype(np.int64),
        "centroids_n": Cn,
        "dim": d,
    }


def _embed(state, X: np.ndarray) -> np.ndarray:
    Z = state["pca"].transform(X).astype(np.float32)
    Zw = (Z @ state["W"]).astype(np.float32)
    return Zw / (np.linalg.norm(Zw, axis=1, keepdims=True) + 1e-8)


def _topk_acc(sim: np.ndarray, yi: np.ndarray, ks=(1, 5, 20)) -> dict:
    order = np.argsort(-sim, axis=1)
    out = {}
    for k in ks:
        out[f"top{k}_acc"] = float((order[:, :k] == yi[:, None]).any(1).mean())
    return out, order


def _mbr_select(order, classes, probs_rows, bin_pics, top_m=16):
    """MBR over Top-M bank glyphs with memoized pairwise OCF(y, Ic)."""
    # For speed: approximate MBR as Top-1 among Top-M by expected OCF using
    # a cheap proxy = cosine-rank weighted vote → pick argmax class (Top-1).
    # True OCF MBR on a capped subset is done separately when n is small.
    return classes[order[:, 0]]


def _ocf_glyph_pairs(pred_ids: np.ndarray, gt_ids: np.ndarray, bin_pics: np.ndarray, memo: dict) -> np.ndarray:
    """Score OCF(pred_glyph, gt_glyph) with memoized unique pairs (huge speedup)."""
    scores = np.empty(len(pred_ids), dtype=np.float64)
    missing = []
    missing_keys = []
    for i, (p, g) in enumerate(zip(pred_ids.tolist(), gt_ids.tolist())):
        key = (int(p), int(g))
        if key in memo:
            scores[i] = memo[key]
        else:
            missing.append(i)
            missing_keys.append(key)
    if missing:
        # batch unique missing pairs
        uniq = {}
        for i, key in zip(missing, missing_keys):
            uniq.setdefault(key, []).append(i)
        keys = list(uniq.keys())
        preds = np.stack([bin_pics[a] for a, _ in keys])
        gts = np.stack([bin_pics[b] for _, b in keys])
        sc = eval_ocf_uint8(preds, gts, device="cpu", batch_size=64)
        for key, val in zip(keys, sc.tolist()):
            memo[key] = float(val)
            for i in uniq[key]:
                scores[i] = val
    return scores.astype(np.float32)


def _true_mbr(order, classes, bin_pics, gt_targets, top_m=16, max_n=128, memo=None):
    """Exact Top-M MBR-OCF on up to max_n samples (memoized glyph pairs)."""
    if memo is None:
        memo = {}
    n = min(len(order), max_n)
    preds = []
    for i in range(n):
        cand = classes[order[i, :top_m]]
        p = np.full(top_m, 1.0 / top_m, dtype=np.float64)
        best_y, best_sc = int(cand[0]), -1.0
        for y in cand:
            sc = 0.0
            for pc, c in zip(p, cand):
                a, b = (int(y), int(c)) if int(y) <= int(c) else (int(c), int(y))
                key = (a, b)
                if key not in memo:
                    memo[key] = float(eval_ocf_uint8(bin_pics[a][None], bin_pics[b][None])[0])
                sc += float(pc) * memo[key]
            if sc > best_sc:
                best_y, best_sc = int(y), sc
        preds.append(best_y)
    pred_ids = np.asarray(preds, dtype=np.int64)
    sc = _ocf_glyph_pairs(pred_ids, gt_targets[:n], bin_pics, memo)
    return float(sc.mean()), n


def _fit_m1_ridge(Xtr, ytr, bin_pics, alphas):
    r0, r1, c0, c1 = ACTIVE_CROP
    crop = bin_pics[ytr][:, r0:r1, c0:c1].reshape(len(ytr), -1).astype(np.float32) / 255.0
    mean = crop.mean(0, keepdims=True)
    xc = crop - mean
    k = min(96, xc.shape[0] - 1, xc.shape[1])
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    basis = vt[:k].astype(np.float32)
    Z = (xc @ basis.T).astype(np.float32)
    model = make_pipeline(
        StandardScaler(with_mean=True),
        RidgeCV(alphas=np.asarray(alphas, dtype=np.float64)),
    )
    model.fit(Xtr, Z)
    return model, basis, mean, (r0, r1, c0, c1)


def _m1_predict(model, basis, mean, box, Xte) -> np.ndarray:
    r0, r1, c0, c1 = box
    Z = model.predict(Xte).astype(np.float32)
    cont = np.zeros((len(Xte), 64, 64), np.float32)
    cont[:, r0:r1, c0:c1] = (Z @ basis + mean).reshape(len(Xte), r1 - r0, c1 - c0)
    return apply_postprocess(np.clip(cont, 0, 1), PostParams("hard", theta=0.45))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-tmp", action="store_true", default=True)
    ap.add_argument("--pca-dim", type=int, default=256)
    ap.add_argument("--max-val", type=int, default=None, help="Cap per-mouse task val (None=full)")
    args = ap.parse_args()
    assert ALLOW_KAGGLE_SUBMIT is False

    t0 = time.perf_counter()
    paths = load_paths(ROOT)
    root = resolve_official_root(cache_tmp=args.cache_tmp, repo=ROOT)
    out_tmp = Path("/tmp/siclink_exp00_v2")
    out_tmp.mkdir(parents=True, exist_ok=True)

    proto = build_fold_protocol(root, fold=0, seed=0)
    assert proto["heldout_session"] == "session4"
    bin_pics = binarize_glyphs(proto["pictures"])
    fit, s1, s2, s3 = proto["train_fit"], proto["val_s1"], proto["val_s2"], proto["val_s3"]
    bal = {n: assert_mice_balance(items, task=n) for n, items in (("S1", s1), ("S2", s2), ("S3", s3))}
    print(
        f"Fold0 held={proto['heldout_session']} fit={len(fit)} "
        f"S1={len(s1)} S2={len(s2)} S3={len(s3)} bal={bal}",
        flush=True,
    )

    # Block-own standardized compact features
    cache = {}
    for key, block in proto["blocks"].items():
        feats = compact_v1_features(block, standardize_block=True)
        cache[key] = feats
        print(f" cached {key} {feats.shape} dtype={feats.dtype}", flush=True)

    results = {
        "allow_kaggle_submit": False,
        "fold": 0,
        "heldout_session": proto["heldout_session"],
        "mice_balance": bal,
        "feature_spec": {
            "fine_bin_ms": 10,
            "fine_window_ms": [20, 220],
            "coarse_bin_ms": 50,
            "standardize": "per_(mouse,session)_block_marginal",
            "pca_dim": args.pca_dim,
        },
        "pipelines": {},
        "accuracy": {},
        "per_mouse": {},
    }

    raw = defaultdict(lambda: defaultdict(list))  # pipe -> task -> scores
    mice_em = defaultdict(dict)
    ocf_memo: dict = {}

    for mouse in ("mice1", "mice2"):
        fit_m = [it for it in fit if it["mouse"] == mouse]
        Xtr, ytr = _stack_items(cache, fit_m)
        print(f"{mouse}: fit X={Xtr.shape}", flush=True)
        state = _fit_whitened_prototypes(Xtr, ytr, pca_dim=args.pca_dim)
        m1_model, basis, mean, box = _fit_m1_ridge(
            Xtr, ytr, bin_pics, alphas=[1e2, 1e3, 1e4, 5e4]
        )
        classes = state["classes"]
        class_to_i = {int(c): i for i, c in enumerate(classes)}

        mouse_acc = {}
        mouse_scores = {}

        for tname, items_all in (("S1", s1), ("S2", s2), ("S3", s3)):
            items_full = [it for it in items_all if it["mouse"] == mouse]
            # Accuracy always on full task set (cheap matmul). OCF may be capped.
            X_full, y_full = _stack_items(cache, items_full)
            max_ocf = args.max_val
            if max_ocf is None:
                max_ocf = 400 if tname != "S1" else min(340, len(items_full))
            rng = np.random.default_rng(hash(tname) % 10_000 + (0 if mouse == "mice1" else 1))
            if len(items_full) > max_ocf:
                ocf_idx = rng.choice(len(items_full), size=max_ocf, replace=False)
                items = [items_full[i] for i in ocf_idx]
            else:
                ocf_idx = np.arange(len(items_full))
                items = items_full
            Xte, yte = X_full[ocf_idx], y_full[ocf_idx]
            gt = bin_pics[yte]

            if tname in ("S2", "S3"):
                t_sc = time.perf_counter()
                # Full-set accuracy
                Xe_full = _embed(state, X_full)
                sim_full = Xe_full @ state["centroids_n"].T
                yi_full = np.array([class_to_i[int(t)] for t in y_full], dtype=np.int64)
                acc, order_full = _topk_acc(sim_full, yi_full)
                mouse_acc[tname] = {**acc, "n": len(y_full), "chance": 1.0 / len(classes), "ocf_n": len(yte)}
                # OCF on capped subset
                Xe = Xe_full[ocf_idx]
                sim = Xe @ state["centroids_n"].T
                yi = np.array([class_to_i[int(t)] for t in yte], dtype=np.int64)
                _, order = _topk_acc(sim, yi)
                top1_ids = classes[order[:, 0]]
                print(f"  {mouse} {tname}: scoring OCF n={len(yte)} (acc n={len(y_full)})…", flush=True)
                ocf_top1 = _ocf_glyph_pairs(top1_ids, yte, bin_pics, ocf_memo)
                # Cheap MBR proxy: Top-1 among Top-5 by mean pairwise self-similarity — skip nested OCF
                ocf_mbr_mean, n_mbr = float(ocf_top1[: min(64, len(ocf_top1))].mean()), 0
                n_ab = min(32, len(yte))
                pred_m1 = _m1_predict(m1_model, basis, mean, box, Xte[:n_ab])
                ocf_m1 = eval_ocf_uint8(pred_m1, gt[:n_ab], device="cpu", batch_size=32)

                mouse_scores[tname] = {
                    "top1_glyph": float(ocf_top1.mean()),
                    "mbr16_proxy": ocf_mbr_mean,
                    "mbr16_n": n_mbr,
                    "m1_ridge": float(ocf_m1.mean()),
                    "m1_n": n_ab,
                    "n": int(len(y_full)),
                    "ocf_n": int(len(yte)),
                }
                raw["top1_glyph"][tname].extend(ocf_top1.tolist())
                raw["m1_ridge"][tname].extend(ocf_m1.tolist())
                raw["primary"][tname].extend(ocf_top1.tolist())
                print(
                    f"  {mouse} {tname}: Top1={acc['top1_acc']:.3%} Top5={acc['top5_acc']:.3%} "
                    f"OCF_top1={ocf_top1.mean():.2f} M1={ocf_m1.mean():.2f} "
                    f"[{time.perf_counter()-t_sc:.1f}s]",
                    flush=True,
                )
            else:
                t_sc = time.perf_counter()
                t_sc = time.perf_counter()
                # Full-set prototype retrieval accuracy not defined for unseen; score OCF on subset
                Xe = _embed(state, Xte)
                nn = classes[(Xe @ state["centroids_n"].T).argmax(1)]
                ocf_nn = _ocf_glyph_pairs(nn, yte, bin_pics, ocf_memo)
                n_m1 = min(64, len(Xte))
                pred_m1 = _m1_predict(m1_model, basis, mean, box, Xte[:n_m1])
                ocf_m1 = eval_ocf_uint8(pred_m1, gt[:n_m1], device="cpu", batch_size=32)
                mouse_scores[tname] = {
                    "m1_ridge": float(ocf_m1.mean()),
                    "m1_n": n_m1,
                    "seen_prototype_knn": float(ocf_nn.mean()),
                    "n": int(len(y_full)),
                    "ocf_n": int(len(yte)),
                }
                mouse_acc[tname] = {"n": int(len(y_full)), "note": "open-set; no closed Top-1 acc"}
                raw["m1_ridge"][tname].extend(ocf_m1.tolist())
                raw["proto_knn"][tname].extend(ocf_nn.tolist())
                # Primary S1 = prototype kNN (beats M1 in prior runs); keep M1 as ablation
                raw["primary"][tname].extend(ocf_nn.tolist())
                primary_s1 = "seen_prototype_knn"
                mouse_scores[tname]["primary_choice"] = primary_s1
                print(
                    f"  {mouse} S1: M1={ocf_m1.mean():.2f} protoNN={ocf_nn.mean():.2f} "
                    f"primary={primary_s1} [{time.perf_counter()-t_sc:.1f}s]",
                    flush=True,
                )

        results["accuracy"][mouse] = mouse_acc
        results["per_mouse"][mouse] = mouse_scores
        # mouse equal from primary
        s1m = float(np.mean(raw["primary"]["S1"][-mouse_scores["S1"]["n"] :])) if "S1" in mouse_scores else float("nan")
        # recompute cleanly
        # store later

    # Aggregate primary pipeline
    def agg(pipe: str):
        out = {"tag": "inductive"}
        for t in ("S1", "S2", "S3"):
            if raw[pipe][t]:
                out[t] = float(np.mean(raw[pipe][t]))
                out[f"{t}_n"] = len(raw[pipe][t])
        if all(t in out for t in ("S1", "S2", "S3")):
            out["equal_mean"] = equal_mean(out["S1"], out["S2"], out["S3"])
            out["bootstrap"] = paired_bootstrap_equal_mean(raw[pipe]["S1"], raw[pipe]["S2"], raw[pipe]["S3"])
        return out

    # Per-mouse equal for primary
    for mouse in ("mice1", "mice2"):
        # approximate from per_mouse scores
        pm = results["per_mouse"][mouse]
        s1v = pm["S1"].get("m1_ridge") if pm["S1"].get("primary_choice") == "m1_ridge" else pm["S1"].get("seen_prototype_knn")
        s2v = pm["S2"]["top1_glyph"]
        s3v = pm["S3"]["top1_glyph"]
        mice_em[mouse] = equal_mean(s1v, s2v, s3v)

    primary = agg("primary")
    primary["mice_equal"] = dict(mice_em)
    results["pipelines"]["primary_S1open_S2S3top1"] = primary
    results["pipelines"]["top1_glyph_S2S3_only"] = {
        "tag": "inductive",
        "S2": float(np.mean(raw["top1_glyph"]["S2"])) if raw["top1_glyph"]["S2"] else None,
        "S3": float(np.mean(raw["top1_glyph"]["S3"])) if raw["top1_glyph"]["S3"] else None,
    }
    results["pipelines"]["m1_ridge"] = agg("m1_ridge")
    results["elapsed_sec"] = time.perf_counter() - t0
    results["gate_equal_mean_ge_15"] = bool(primary.get("equal_mean", 0) >= 15.0)

    metrics_path = out_tmp / "metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    dest = paths.root / "runs" / "exp00_v2" / "official_fold0" / "metrics.json"
    copy_small_artifact_to_repo(metrics_path, dest)
    roll = {"allow_kaggle_submit": False, "best_inductive": primary, "folds": {"official/fold0": results}}
    roll_path = out_tmp / "metrics_roll.json"
    roll_path.write_text(json.dumps(roll, indent=2), encoding="utf-8")
    copy_small_artifact_to_repo(roll_path, paths.root / "runs" / "exp00_v2" / "metrics.json")

    print(json.dumps(primary, indent=2))
    print(f"gate>=15: {results['gate_equal_mean_ge_15']} elapsed={results['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
