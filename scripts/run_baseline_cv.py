#!/usr/bin/env python3
"""Fold-0 ML baseline / ablation suite (inductive + separately tagged transductive)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from siclink.features import coral_align, count_matrix, multi_resolution_features
from siclink.metrics import eval_ocf_uint8, float_to_uint8_png_pixels
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths
from siclink.validation import build_fold_protocol

assert ALLOW_KAGGLE_SUBMIT is False


def _cache_block_features(proto, kind: str, transform: str) -> dict[str, np.ndarray]:
    cache = {}
    for key, block in proto["blocks"].items():
        if kind == "binary_1ms":
            cache[key] = count_matrix(block, bin_ms=1, binary=True, average_trials=True)
        elif kind == "binary_10ms":
            cache[key] = count_matrix(block, bin_ms=10, binary=True, average_trials=True)
        elif kind == "counts_10ms":
            cache[key] = count_matrix(block, bin_ms=10, binary=False, average_trials=True)
        elif kind == "multires":
            cache[key] = multi_resolution_features(block, transform=transform)  # type: ignore[arg-type]
        else:
            raise ValueError(kind)
    return cache


def _item_feat(cache, item) -> np.ndarray:
    xs = [cache[m.block_key][m.sample_index] for m in item["members"]]
    return np.mean(np.stack(xs, axis=0), axis=0).astype(np.float32)


def _gt(proto, item) -> np.ndarray:
    return proto["pictures"][int(item["target"])]


def build_xy(proto, items, cache):
    if not items:
        return np.zeros((0, 1), np.float32), np.zeros((0, 64, 64), np.uint8), []
    X = np.stack([_item_feat(cache, it) for it in items], axis=0)
    Y = np.stack([_gt(proto, it) for it in items], axis=0)
    return X, Y, items


def ridge_pixel_decoder(Xtr, Ytr, Xte, k_svd: int = 32):
    ink = (Ytr.mean(0) >= 64)
    rows = np.where(ink.any(1))[0]
    cols = np.where(ink.any(0))[0]
    if len(rows) == 0 or len(cols) == 0:
        r0, r1, c0, c1 = 0, 64, 0, 64
    else:
        r0, r1, c0, c1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    crop = Ytr[:, r0:r1, c0:c1].reshape(len(Ytr), -1).astype(np.float32) / 255.0
    xc = crop - crop.mean(0, keepdims=True)
    k = max(1, int(min(k_svd, xc.shape[0] - 1, xc.shape[1])))
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    basis = vt[:k]
    Z = xc @ basis.T
    reg = MultiOutputRegressor(make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))))
    reg.fit(Xtr, Z)
    out = np.zeros((len(Xte), 64, 64), dtype=np.float32)
    recon = reg.predict(Xte) @ basis + crop.mean(0, keepdims=True)
    out[:, r0:r1, c0:c1] = recon.reshape(len(Xte), r1 - r0, c1 - c0)
    tr_img = np.zeros((len(Xtr), 64, 64), np.float32)
    tr_img[:, r0:r1, c0:c1] = (reg.predict(Xtr) @ basis + crop.mean(0)).reshape(len(Xtr), r1 - r0, c1 - c0)
    best_thr, best_score = 0.5, -1.0
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7):
        u8 = float_to_uint8_png_pixels((tr_img >= thr).astype(np.float32))
        sc = float(eval_ocf_uint8(u8[: min(32, len(u8))], Ytr[: min(32, len(Ytr))], device="cpu").mean())
        if sc > best_score:
            best_score, best_thr = sc, thr
    return float_to_uint8_png_pixels((out >= best_thr).astype(np.float32)), {"thr": best_thr, "k": k}


def closed_set_decoder(Xtr, Ytr, targets_tr, Xte, pictures, bank_targets, mode: str):
    classes = np.unique(targets_tr)
    if len(classes) < 2:
        mean = pictures[bank_targets].mean(0).astype(np.uint8) if len(bank_targets) else np.zeros((64, 64), np.uint8)
        return np.stack([mean] * max(len(Xte), 1))[: len(Xte)], {"mode": mode, "note": "degenerate"}
    if len(classes) > 200:
        rng = np.random.default_rng(0)
        keep = set(rng.choice(classes, size=200, replace=False).tolist())
        mask = np.array([t in keep for t in targets_tr])
        Xtr, targets_tr = Xtr[mask], targets_tr[mask]
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, solver="lbfgs", C=1.0))
    clf.fit(Xtr, targets_tr)
    proba = clf.predict_proba(Xte)
    cls = clf.named_steps["logisticregression"].classes_
    if mode == "top1":
        return pictures[cls[proba.argmax(1)]], {"mode": mode}
    if mode == "blend":
        out = []
        for i in range(len(Xte)):
            top = np.argsort(proba[i])[-5:]
            w = proba[i][top]
            w = w / (w.sum() + 1e-8)
            img = np.tensordot(w, pictures[cls[top]].astype(np.float32), axes=(0, 0))
            out.append(((img >= 128) * 255).astype(np.uint8))
        return np.stack(out), {"mode": mode}
    out = []
    for i in range(len(Xte)):
        top = np.argsort(proba[i])[-8:]
        cands = cls[top]
        best_y, best_u = int(cands[0]), -1.0
        for y in cands:
            gy = pictures[int(y)] >= 128
            uy = 0.0
            for j, c in enumerate(cands):
                gc = pictures[int(c)] >= 128
                inter = np.logical_and(gy, gc).sum()
                union = np.logical_or(gy, gc).sum() + 1e-8
                uy += float(proba[i][top[j]]) * (inter / union)
            if uy > best_u:
                best_u, best_y = uy, int(y)
        out.append(pictures[best_y])
    return np.stack(out), {"mode": mode}


def score_split(preds_u8, gts):
    if len(preds_u8) == 0:
        return np.array([])
    return eval_ocf_uint8(preds_u8, gts, device="cpu")


def run_fold0(
    root: Path,
    out_dir: Path,
    *,
    max_items: int | None = None,
    fast: bool = False,
) -> dict:
    t0 = time.time()
    proto = build_fold_protocol(root, fold=0, seed=0)
    out_dir.mkdir(parents=True, exist_ok=True)

    def cap(items):
        if max_items is None or len(items) <= max_items:
            return items
        rng = np.random.default_rng(0)
        idx = rng.choice(len(items), size=max_items, replace=False)
        return [items[i] for i in idx]

    val_s1, val_s2, val_s3 = map(cap, (proto["val_s1"], proto["val_s2"], proto["val_s3"]))
    # Cap fit set too (official has tens of thousands of fit members)
    fit_cap = max_items if max_items is None else max(max_items * 4, max_items)
    fit = cap(proto["train_fit"]) if fit_cap is None else (
        proto["train_fit"] if len(proto["train_fit"]) <= fit_cap else
        [proto["train_fit"][i] for i in np.random.default_rng(0).choice(len(proto["train_fit"]), size=fit_cap, replace=False)]
    )
    results = {
        "fold": 0,
        "demo_fallback": proto["demo_fallback"],
        "n": {"fit": len(fit), "S1": len(val_s1), "S2": len(val_s2), "S3": len(val_s3)},
        "pipelines": {},
        "per_mouse": {},
        "compliance_tags": {
            "inductive": "within-mouse; fit on train_fit only",
            "transductive": "CORAL on unlabeled val features — separate tag",
        },
    }

    eval_items = val_s3 or val_s2 or val_s1
    if eval_items:
        gts = np.stack([_gt(proto, it) for it in eval_items])
        mean = proto["pictures"].mean(0)
        mean_u8 = np.clip(mean, 0, 255).astype(np.uint8)
        mean_bin = ((mean >= 128) * 255).astype(np.uint8)
        results["pipelines"]["trivial_black"] = {"tag": "inductive", "S3": float(score_split(np.zeros_like(gts), gts).mean())}
        results["pipelines"]["trivial_mean_gray"] = {"tag": "inductive", "S3": float(score_split(np.stack([mean_u8] * len(gts)), gts).mean())}
        results["pipelines"]["trivial_mean_bin128"] = {"tag": "inductive", "S3": float(score_split(np.stack([mean_bin] * len(gts)), gts).mean())}

    mice = sorted({it["mouse"] for it in fit + val_s1 + val_s2 + val_s3})
    macro_collect: dict[str, list] = {}

    for mouse in mice:
        fit_m = [it for it in fit if it["mouse"] == mouse]
        s1_m = [it for it in val_s1 if it["mouse"] == mouse]
        s2_m = [it for it in val_s2 if it["mouse"] == mouse]
        s3_m = [it for it in val_s3 if it["mouse"] == mouse]
        mouse_blocks = {k: b for k, b in proto["blocks"].items() if b.mouse == mouse}
        sub = {**proto, "blocks": mouse_blocks}
        mouse_res = {}

        feature_kinds = (
            (("binary_10ms", "binary"), ("counts_10ms", "raw"), ("multires", "anscombe"))
            if fast
            else (
                ("binary_1ms", "binary"),
                ("binary_10ms", "binary"),
                ("counts_10ms", "raw"),
                ("multires", "anscombe"),
            )
        )
        closed_modes = ("top1",) if fast else ("top1", "blend", "mbr")

        for kind, transform in feature_kinds:
            cache = _cache_block_features(sub, kind, transform)
            Xtr, Ytr, meta_tr = build_xy(sub, fit_m, cache)
            if len(Xtr) < 2:
                continue
            targets_tr = np.array([it["target"] for it in meta_tr], dtype=np.int64)
            pipe = {"tag": "inductive", "mouse": mouse, "feature": kind, "transform": transform}
            for task_name, items in (("S1", s1_m), ("S2", s2_m), ("S3", s3_m)):
                if not items:
                    pipe[task_name] = None
                    continue
                Xte, Yte, _ = build_xy(sub, items, cache)
                preds, _ = ridge_pixel_decoder(Xtr, Ytr, Xte, k_svd=16 if (proto["demo_fallback"] or fast) else 32)
                sc = score_split(preds, Yte)
                pipe[task_name] = float(sc.mean()) if len(sc) else None
                pipe[f"{task_name}_n"] = int(len(sc))
            svals = [pipe.get(k) for k in ("S1", "S2", "S3")]
            if all(v is not None for v in svals):
                pipe["equal_mean"] = float(sum(svals) / 3.0)
            key = f"ridge_{kind}_{transform}"
            mouse_res[key] = pipe
            macro_collect.setdefault(key, []).append(pipe)

            for mode in closed_modes:
                cs = {"tag": "inductive", "mouse": mouse, "feature": kind, "mode": mode}
                for task_name, items in (("S2", s2_m), ("S3", s3_m)):
                    if not items:
                        cs[task_name] = None
                        continue
                    Xte, Yte, _ = build_xy(sub, items, cache)
                    preds, _ = closed_set_decoder(
                        Xtr, Ytr, targets_tr, Xte, proto["pictures"], sorted({it["target"] for it in meta_tr}), mode
                    )
                    sc = score_split(preds, Yte)
                    cs[task_name] = float(sc.mean()) if len(sc) else None
                mouse_res[f"closed_{kind}_{mode}"] = cs

            if (not fast) and s2_m and len(Xtr) >= 2:
                Xte, Yte, _ = build_xy(sub, s2_m, cache)
                try:
                    preds, _ = ridge_pixel_decoder(Xtr, Ytr, coral_align(Xte, Xtr), k_svd=16)
                    sc = score_split(preds, Yte)
                    mouse_res[f"transductive_coral_ridge_{kind}"] = {
                        "tag": "transductive",
                        "mouse": mouse,
                        "S2": float(sc.mean()) if len(sc) else None,
                    }
                except Exception as e:  # noqa: BLE001
                    mouse_res[f"transductive_coral_ridge_{kind}"] = {"tag": "transductive", "error": str(e)}
            elif fast and s2_m and kind == "multires" and len(Xtr) >= 2:
                Xte, Yte, _ = build_xy(sub, s2_m, cache)
                try:
                    preds, _ = ridge_pixel_decoder(Xtr, Ytr, coral_align(Xte, Xtr), k_svd=16)
                    sc = score_split(preds, Yte)
                    mouse_res[f"transductive_coral_ridge_{kind}"] = {
                        "tag": "transductive",
                        "mouse": mouse,
                        "S2": float(sc.mean()) if len(sc) else None,
                    }
                except Exception as e:  # noqa: BLE001
                    mouse_res[f"transductive_coral_ridge_{kind}"] = {"tag": "transductive", "error": str(e)}

        results["per_mouse"][mouse] = mouse_res

    for key, rows in macro_collect.items():
        agg = {"tag": "inductive", "macro": "unweighted_mouse_mean"}
        for task in ("S1", "S2", "S3", "equal_mean"):
            vals = [r[task] for r in rows if r.get(task) is not None]
            agg[task] = float(np.mean(vals)) if vals else None
        results["pipelines"][key] = agg

    results["elapsed_sec"] = time.time() - t0
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({k: results["pipelines"][k] for k in list(results["pipelines"])[:8]}, indent=2))
    print(f"wrote {out_dir / 'metrics.json'} in {results['elapsed_sec']:.1f}s")
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--official", action="store_true")
    args = ap.parse_args()
    paths = load_paths(ROOT)
    if not args.demo and not args.official:
        args.demo = True
    if args.demo:
        run_fold0(paths.demo, paths.runs / "exp00_ml_baselines" / "demo_fold0", max_items=None)
    if args.official:
        run_fold0(
            paths.official,
            paths.runs / "exp00_ml_baselines" / "official_fold0",
            max_items=48,
            fast=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
