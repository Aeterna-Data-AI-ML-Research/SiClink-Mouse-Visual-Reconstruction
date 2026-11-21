#!/usr/bin/env python3
"""Full Fold-0/1 DS+ML baseline suite (inductive primary; transductive tagged).

Demo-first: ``python scripts/run_baseline_cv.py``
Official:   ``python scripts/run_baseline_cv.py --official --fold 0``
Fold-1 S2:  ``python scripts/run_baseline_cv.py --official --fold 1 --s2-only``
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from siclink.features import (  # noqa: E402
    apply_feature_weights,
    coral_align,
    huber_pool_vectors,
    multi_resolution_features,
    snr_weights_from_fit,
    standardize_apply,
    standardize_fit,
)
from siclink.gates import evaluate_promotion, load_promotion_gates  # noqa: E402
from siclink.metrics import (  # noqa: E402
    assert_mice_balance,
    binarize_ref_uint8,
    bootstrap_ci,
    equal_mean,
    eval_ocf_uint8,
    paired_bootstrap_equal_mean,
    run_ocf_parity_benchmark,
)
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths  # noqa: E402
from siclink.postprocess import (  # noqa: E402
    ACTIVE_CROP,
    PostParams,
    apply_postprocess,
    binarize_glyphs,
    tune_postprocess_loo,
)
from siclink.validation import build_fold_protocol  # noqa: E402

assert ALLOW_KAGGLE_SUBMIT is False


def _cache_feats(proto) -> dict[str, np.ndarray]:
    cache = {}
    for key, block in proto["blocks"].items():
        cache[key] = multi_resolution_features(block, transform="anscombe")
    return cache


def _pool(cache, item, *, robust: bool) -> np.ndarray:
    xs = [cache[m.block_key][m.sample_index] for m in item["members"]]
    if robust and len(xs) > 1:
        return huber_pool_vectors(xs)
    return np.mean(np.stack(xs, 0), 0).astype(np.float32)


def _session_norms(proto, fit_items, cache, robust: bool):
    """Fit per-(mouse,session) mean/std on fit split only."""
    buckets: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
    for it in fit_items:
        x = _pool(cache, it, robust=robust)
        buckets[(it["mouse"], it["session"])].append(x)
    norms = {}
    for k, xs in buckets.items():
        X = np.stack(xs, 0)
        norms[k] = standardize_fit(X)
    return norms


def _featurize(proto, items, cache, norms, *, robust: bool, snr_w=None) -> np.ndarray:
    rows = []
    for it in items:
        sess = it.get("session")
        key = (it["mouse"], sess) if sess else None
        if key is not None and key in norms:
            x = _pool(cache, it, robust=robust)
            mu, sd = norms[key]
            x = standardize_apply(x, mu, sd)
        else:
            # Val-S1 / missing session: standardize each member then pool
            xs = []
            for m in it["members"]:
                xv = cache[m.block_key][m.sample_index]
                nk = (m.mouse, m.session)
                if nk in norms:
                    mu, sd = norms[nk]
                    xv = standardize_apply(xv, mu, sd)
                xs.append(xv)
            x = huber_pool_vectors(xs) if (robust and len(xs) > 1) else np.mean(np.stack(xs), 0)
        rows.append(x)
    X = np.stack(rows, 0).astype(np.float32)
    if snr_w is not None:
        X = apply_feature_weights(X, snr_w)
    return X


def _svd_targets(bin_pics: np.ndarray, targets: np.ndarray, k: int = 256):
    r0, r1, c0, c1 = ACTIVE_CROP
    crop = bin_pics[targets][:, r0:r1, c0:c1].reshape(len(targets), -1).astype(np.float32) / 255.0
    mean = crop.mean(0, keepdims=True)
    xc = crop - mean
    kk = max(1, min(k, xc.shape[0] - 1, xc.shape[1]))
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    basis = vt[:kk]
    Z = xc @ basis.T
    return Z, basis, mean, (r0, r1, c0, c1), kk


def _recon(Z, basis, mean, box) -> np.ndarray:
    r0, r1, c0, c1 = box
    crop = Z @ basis + mean
    out = np.zeros((len(Z), 64, 64), np.float32)
    out[:, r0:r1, c0:c1] = crop.reshape(len(Z), r1 - r0, c1 - c0)
    return np.clip(out, 0, 1)


def _fit_ridge(X, Z):
    # Analytical GCV via RidgeCV when enough rows; else fixed-alpha Ridge
    if len(X) >= 8:
        model = make_pipeline(
            StandardScaler(with_mean=True),
            RidgeCV(alphas=np.logspace(-2, 4, 15), store_cv_results=True),
        )
    else:
        model = make_pipeline(StandardScaler(with_mean=True), Ridge(alpha=10.0))
    model.fit(X, Z)
    return model


def _score_u8(pred, gt, *, device="cpu", batch_size=16):
    if len(pred) == 0:
        return np.zeros(0, np.float32)
    return eval_ocf_uint8(pred, gt, device=device, batch_size=batch_size)


def _subsample(items, n, seed):
    if n is None or n >= len(items):
        return items
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(items), size=n, replace=False)
    return [items[i] for i in idx]


def _task_metrics(scores: np.ndarray) -> dict:
    m, lo, hi = bootstrap_ci(scores, n_boot=500, seed=0)
    return {"mean": m, "ci95": [lo, hi], "n": int(len(scores))}


def _summarize_error_slices(rows: list[dict]) -> dict:
    try:
        import pandas as pd

        df = pd.DataFrame(rows)
        slices: dict = {}
        if "ink" in df.columns and df["ink"].nunique() > 1:
            df["ink_q"] = pd.qcut(df["ink"], 4, labels=["q1", "q2", "q3", "q4"], duplicates="drop")
            slices["by_ink"] = df.groupby(["pipe", "ink_q"], observed=False)["ocf"].mean().unstack().fillna(0).to_dict()
        if "feat_mean" in df.columns and df["feat_mean"].nunique() > 1:
            df["spike_q"] = pd.qcut(df["feat_mean"], 4, labels=["q1", "q2", "q3", "q4"], duplicates="drop")
            slices["by_spike"] = (
                df.groupby(["pipe", "spike_q"], observed=False)["ocf"].mean().unstack().fillna(0).to_dict()
            )
        slices["by_session"] = (
            df.groupby(["pipe", "session"], observed=False)["ocf"].mean().unstack().fillna(0).to_dict()
        )
        return slices
    except Exception as exc:
        # Fallback: session means only
        by_sess: dict = defaultdict(lambda: defaultdict(list))
        for r in rows:
            by_sess[r["pipe"]][str(r.get("session"))].append(r["ocf"])
        return {
            "by_session": {p: {s: float(np.mean(v)) for s, v in sess.items()} for p, sess in by_sess.items()},
            "note": f"pandas_fallback:{type(exc).__name__}",
        }


def run_fold(root: Path, fold: int, *, out_dir: Path, max_val: int | None, s2_only: bool, robust: bool):
    t_all = time.perf_counter()
    proto = build_fold_protocol(root, fold=fold, seed=0)
    bin_pics = binarize_glyphs(proto["pictures"])
    fit = proto["train_fit"]
    tasks = {
        "S1": proto["val_s1"],
        "S2": proto["val_s2"],
        "S3": proto["val_s3"],
    }
    if s2_only:
        tasks = {"S2": proto["val_s2"]}

    mice_bal = {}
    for name, items in tasks.items():
        if items and not proto["demo_fallback"]:
            mice_bal[name] = assert_mice_balance(items, task=name)
        else:
            mice_bal[name] = dict(Counter(it["mouse"] for it in items))

    print(f"[fold{fold}] fit={len(fit)} "
          + " ".join(f"{k}={len(v)}" for k, v in tasks.items())
          + f" held={proto['heldout_session']} demo={proto['demo_fallback']}",
          flush=True)

    cache = _cache_feats(proto)
    print(f"[fold{fold}] features cached in {time.perf_counter()-t_all:.1f}s", flush=True)

    # OCF parity / ceiling on a glyph sample
    n_par = min(256, len(bin_pics))
    parity = run_ocf_parity_benchmark(
        bin_pics[:n_par],
        proto["pictures"][:n_par],
        out_path=out_dir / "ocf_parity_check.json",
    )
    ceiling = float(_score_u8(bin_pics[:8], proto["pictures"][:8]).mean())
    parity["self_bin128_vs_aa_gt_mean"] = ceiling
    parity["self_bin128_vs_bin128"] = float(_score_u8(bin_pics[:8], bin_pics[:8]).mean())
    (out_dir / "ocf_parity_check.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")
    # also copy to reports/
    paths = load_paths(ROOT)
    (paths.root / "reports" / "ocf_parity_check.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")

    results: dict = {
        "fold": fold,
        "heldout_session": proto["heldout_session"],
        "demo_fallback": proto["demo_fallback"],
        "mice_balance": mice_bal,
        "ocf_parity": parity,
        "pipelines": {},
        "error_slices": {},
        "allow_kaggle_submit": False,
    }

    mice = sorted({it["mouse"] for it in fit}) or ["mice1"]

    # ---- M0 priors (global) ----
    if not s2_only:
        ref_items = _subsample(tasks.get("S3") or tasks.get("S1") or [], max_val or 128, 0)
        if ref_items:
            gts = np.stack([bin_pics[int(it["target"])] for it in ref_items])
            black = np.zeros_like(gts)
            mean_g = binarize_ref_uint8(proto["pictures"][proto["split"].seen_targets].mean(0).round().astype(np.uint8))
            mean_stack = np.stack([mean_g] * len(gts))
            rng = np.random.default_rng(0)
            rand_idx = rng.choice(proto["split"].seen_targets, size=len(gts), replace=True)
            rand_stack = bin_pics[rand_idx]
            results["pipelines"]["M0_black"] = {
                "tag": "inductive",
                "S_ref": float(_score_u8(black, gts).mean()),
                "n": len(gts),
            }
            results["pipelines"]["M0_mean_bin"] = {
                "tag": "inductive",
                "S_ref": float(_score_u8(mean_stack, gts).mean()),
                "n": len(gts),
            }
            results["pipelines"]["M0_random_bin"] = {
                "tag": "inductive",
                "S_ref": float(_score_u8(rand_stack, gts).mean()),
                "n": len(gts),
            }

    # Per-mouse inductive M1/M2
    per_mouse_scores = defaultdict(lambda: defaultdict(list))
    slice_rows = []

    for mouse in mice:
        fit_m = [it for it in fit if it["mouse"] == mouse]
        if len(fit_m) < 2:
            continue
        norms = _session_norms(proto, fit_m, cache, robust=robust)
        Xtr = _featurize(proto, fit_m, cache, norms, robust=robust)
        tgt_tr = np.array([int(it["target"]) for it in fit_m], dtype=np.int64)
        snr_w = snr_weights_from_fit(Xtr, tgt_tr)
        Xtr_w = apply_feature_weights(Xtr, snr_w)

        # Inner holdout for postproc (never Val); on tiny demo reuse train preds
        rng = np.random.default_rng(fold + 11)
        if len(fit_m) >= 5:
            n_inner = max(2, len(fit_m) // 5)
            inner_idx = rng.choice(len(fit_m), size=min(n_inner, len(fit_m) - 2), replace=False)
            train_idx = np.setdiff1d(np.arange(len(fit_m)), inner_idx)
        else:
            inner_idx = np.arange(len(fit_m))
            train_idx = np.arange(len(fit_m))

        Z_all, basis, mean, box, k_eff = _svd_targets(bin_pics, tgt_tr, k=256 if not proto["demo_fallback"] else 8)
        model = _fit_ridge(Xtr_w[train_idx], Z_all[train_idx])
        cont_inner = _recon(model.predict(Xtr_w[inner_idx]), basis, mean, box)
        gt_inner = bin_pics[tgt_tr[inner_idx]]

        # T-specific postprocessors (T=1,4,20 share candidates; tag by typical task T)
        posts = {}
        for T in (1, 4, 20):
            posts[T] = tune_postprocess_loo(
                cont_inner, gt_inner, T_tag=T, eval_fn=lambda a, b: _score_u8(a, b), max_tune=min(64, len(inner_idx))
            )

        # Refit on all fit
        model = _fit_ridge(Xtr_w, Z_all)

        # Closed-set prototypes on whitened features (cosine via normalized ridge/NCC)
        # Use class means in standardized space
        class_ids = np.unique(tgt_tr)
        prototypes = {}
        for c in class_ids:
            prototypes[int(c)] = Xtr_w[tgt_tr == c].mean(0)

        def predict_tasks(tag: str, post: PostParams, use_snr: bool = True):
            nonlocal slice_rows
            w = snr_w if use_snr else np.ones_like(snr_w)
            out = {"tag": "inductive", "mouse": mouse, "post": post.name, "post_params": post.__dict__}
            for tname, items in tasks.items():
                items_m = [it for it in items if it["mouse"] == mouse]
                items_m = _subsample(items_m, max_val, fold * 17 + hash(tname) % 1000)
                if not items_m:
                    continue
                Xte = _featurize(proto, items_m, cache, norms, robust=robust, snr_w=w)
                cont = _recon(model.predict(Xte), basis, mean, box)
                T = {"S1": 20, "S2": 4, "S3": 1}[tname]
                post_t = posts.get(T, post)
                pred = apply_postprocess(cont, post_t)
                gt = bin_pics[np.array([int(it["target"]) for it in items_m])]
                sc = _score_u8(pred, gt)
                out[tname] = float(sc.mean())
                out[f"{tname}_n"] = len(sc)
                out[f"{tname}_ci95"] = list(bootstrap_ci(sc)[1:])
                per_mouse_scores[tag][tname].extend(sc.tolist())
                # error slices
                ink = proto["pictures"][np.array([int(it["target"]) for it in items_m])].mean(axis=(1, 2))
                spikes = Xte.mean(1)
                for i, it in enumerate(items_m):
                    slice_rows.append(
                        {
                            "pipe": tag,
                            "mouse": mouse,
                            "task": tname,
                            "session": it.get("session", ",".join(sorted({m.session for m in it["members"]}))),
                            "target": int(it["target"]),
                            "ocf": float(sc[i]),
                            "ink": float(ink[i]),
                            "feat_mean": float(spikes[i]),
                        }
                    )
            return out

        # Unweighted vs SNR-weighted ablation on S2 small
        if "S2" in tasks:
            items_m = _subsample([it for it in tasks["S2"] if it["mouse"] == mouse], min(64, max_val or 64), 1)
            if items_m:
                for label, use_snr in (("M1_unweighted", False), ("M1_snr_weighted", True)):
                    w = snr_w if use_snr else np.ones_like(snr_w)
                    Xte = _featurize(proto, items_m, cache, norms, robust=robust, snr_w=w if use_snr else None)
                    if not use_snr:
                        Xte = _featurize(proto, items_m, cache, norms, robust=robust, snr_w=None)
                        # still need comparable scale — apply identity
                    model_u = _fit_ridge(apply_feature_weights(Xtr, w), Z_all)
                    cont = _recon(model_u.predict(apply_feature_weights(Xte, w) if use_snr else Xte), basis, mean, box)
                    pred = apply_postprocess(cont, posts[4])
                    gt = bin_pics[np.array([int(it["target"]) for it in items_m])]
                    results["pipelines"][f"{label}_{mouse}"] = {
                        "tag": "inductive",
                        "S2": float(_score_u8(pred, gt).mean()),
                        "n": len(items_m),
                    }

        # M1 postprocessor ablations
        for pname, Tkey in (("hard", 1), ("soft_ramp", 4), ("hard_morph", 20)):
            post = posts[Tkey]
            # force name variants from tuned pool
            variants = [posts[1], posts[4], posts[20]]
            # pick matching name if present else use posts[Tkey]
            chosen = next((p for p in variants if p.name == pname), post)
            pipe = predict_tasks(f"M1_{pname}_{mouse}", chosen)
            results["pipelines"][f"M1_{pname}_{mouse}"] = pipe

        best_m1_post = posts[4]
        m1_summary = predict_tasks(f"M1_best_{mouse}", best_m1_post)
        results["pipelines"][f"M1_best_{mouse}"] = m1_summary

        # M2 closed-set Top-1 + MBR (capped)
        def closed_predict(items_m, mode: str):
            Xte = _featurize(proto, items_m, cache, norms, robust=robust, snr_w=snr_w)
            # cosine to prototypes
            P = np.stack([prototypes[c] for c in class_ids])
            Pn = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-8)
            Xn = Xte / (np.linalg.norm(Xte, axis=1, keepdims=True) + 1e-8)
            logits = Xn @ Pn.T
            # temperature by T
            T = 4 if items_m and items_m[0]["task"] == "S2" else 1
            tau = {1: 0.5, 4: 1.0, 20: 2.0}.get(T, 1.0)
            # softmax
            logits = logits / tau
            logits = logits - logits.max(1, keepdims=True)
            prob = np.exp(logits)
            prob = prob / prob.sum(1, keepdims=True)
            top1 = class_ids[prob.argmax(1)]
            if mode == "top1":
                return bin_pics[top1], top1, prob
            # MBR Top-16 + M1 injection
            M = min(16, len(class_ids))
            topM = np.argpartition(-prob, M - 1, axis=1)[:, :M]
            cont = _recon(model.predict(Xte), basis, mean, box)
            m1 = apply_postprocess(cont, best_m1_post)
            preds = []
            ocf_memo: dict[tuple[int, int], float] = {}
            for i in range(len(items_m)):
                cand_ids = [int(class_ids[j]) for j in topM[i]]
                # scores for bank candidates
                best_y, best_sc = cand_ids[0], -1.0
                p_row = prob[i, topM[i]]
                p_row = p_row / p_row.sum()
                for y in cand_ids:
                    sc = 0.0
                    for pc, c in zip(p_row, cand_ids):
                        key = (y, c) if y <= c else (c, y)
                        if key not in ocf_memo:
                            ocf_memo[key] = float(_score_u8(bin_pics[y][None], bin_pics[c][None])[0])
                        sc += float(pc) * ocf_memo[key]
                    if sc > best_sc:
                        best_y, best_sc = y, sc
                # M1 candidate
                sc_m1 = 0.0
                for pc, c in zip(p_row, cand_ids):
                    sc_m1 += float(pc) * float(_score_u8(m1[i][None], bin_pics[c][None])[0])
                if sc_m1 > best_sc:
                    preds.append(m1[i])
                else:
                    preds.append(bin_pics[best_y])
            return np.stack(preds), top1, prob

        for tname in ("S2", "S3"):
            if tname not in tasks:
                continue
            items_m = [it for it in tasks[tname] if it["mouse"] == mouse]
            items_m = _subsample(items_m, max_val, fold * 31 + (0 if tname == "S2" else 1))
            if not items_m:
                continue
            for mode in ("top1", "mbr"):
                # cap MBR harder
                use_items = items_m if mode == "top1" else _subsample(items_m, min(len(items_m), 48), 99)
                pred, _, _ = closed_predict(use_items, mode)
                gt = bin_pics[np.array([int(it["target"]) for it in use_items])]
                sc = _score_u8(pred, gt)
                key = f"M2_{mode}_{mouse}"
                results["pipelines"].setdefault(key, {"tag": "inductive", "mouse": mouse})
                results["pipelines"][key][tname] = float(sc.mean())
                results["pipelines"][key][f"{tname}_n"] = len(sc)
                per_mouse_scores[key][tname].extend(sc.tolist())

        # M3 transductive CORAL on S2 (tagged)
        if "S2" in tasks:
            items_m = [it for it in tasks["S2"] if it["mouse"] == mouse]
            items_m = _subsample(items_m, max_val, 123)
            if items_m and len(Xtr_w) > 10:
                Xte = _featurize(proto, items_m, cache, norms, robust=robust, snr_w=snr_w)
                try:
                    Xte_a = coral_align(Xte, Xtr_w[: min(512, len(Xtr_w))])
                except Exception:
                    Xte_a = Xte
                cont = _recon(model.predict(Xte_a), basis, mean, box)
                pred = apply_postprocess(cont, best_m1_post)
                gt = bin_pics[np.array([int(it["target"]) for it in items_m])]
                results["pipelines"][f"M3_coral_{mouse}"] = {
                    "tag": "transductive",
                    "mouse": mouse,
                    "S2": float(_score_u8(pred, gt).mean()),
                    "S2_n": len(items_m),
                }

    # Aggregate inductive M1_best across mice
    def _agg_pipe(prefix: str, tag: str = "inductive"):
        s_maps = {"S1": [], "S2": [], "S3": []}
        mice_em = {}
        for mouse in mice:
            key = f"{prefix}_{mouse}"
            if key not in results["pipelines"]:
                continue
            p = results["pipelines"][key]
            vals = []
            for t in ("S1", "S2", "S3"):
                if t in p:
                    s_maps[t].append(p[t])
                    vals.append(p[t])
            if len(vals) == 3:
                mice_em[mouse] = equal_mean(*vals)
            elif vals:
                mice_em[mouse] = float(np.mean(vals))
        out = {"tag": tag}
        for t, vals in s_maps.items():
            if vals:
                out[t] = float(np.mean(vals))
        if all(t in out for t in ("S1", "S2", "S3")):
            out["equal_mean"] = equal_mean(out["S1"], out["S2"], out["S3"])
            # bootstrap from per-mouse means is coarse; use if raw lists exist
            raw = per_mouse_scores.get(f"{prefix}_{mice[0]}", {})
            if all(raw.get(t) for t in ("S1", "S2", "S3")):
                # merge all mice raw
                a1, a2, a3 = [], [], []
                for mouse in mice:
                    r = per_mouse_scores.get(f"{prefix}_{mouse}", {})
                    a1 += r.get("S1", [])
                    a2 += r.get("S2", [])
                    a3 += r.get("S3", [])
                if a1 and a2 and a3:
                    out["bootstrap"] = paired_bootstrap_equal_mean(a1, a2, a3)
        out["mice_equal"] = mice_em
        return out

    for pref in ("M1_best", "M1_hard", "M1_soft_ramp", "M1_hard_morph", "M2_top1", "M2_mbr"):
        results["pipelines"][f"{pref}_macro"] = _agg_pipe(pref)

    # Error slices summary (numpy; pandas optional)
    if slice_rows:
        slices = _summarize_error_slices(slice_rows)
        results["error_slices"] = slices
        (out_dir / "error_slices.json").write_text(json.dumps(slices, indent=2, default=str), encoding="utf-8")

    # Promotion gate vs prior if present
    prior_path = out_dir / "prior_best.json"
    prior = json.loads(prior_path.read_text()) if prior_path.exists() else None
    cand = results["pipelines"].get("M1_best_macro") or results["pipelines"].get("M2_top1_macro")
    if cand and "equal_mean" in cand:
        gate_in = {
            "track": "inductive",
            "equal_mean": cand["equal_mean"],
            "S1": cand.get("S1", 0.0),
            "S2": cand.get("S2", 0.0),
            "S3": cand.get("S3", 0.0),
            "mice1_equal": cand.get("mice_equal", {}).get("mice1", cand["equal_mean"]),
            "mice2_equal": cand.get("mice_equal", {}).get("mice2", cand["equal_mean"]),
        }
        results["promotion"] = evaluate_promotion(gate_in, prior, gates=load_promotion_gates())
        if results["promotion"].get("promote") and prior is None:
            prior_path.write_text(json.dumps(gate_in, indent=2), encoding="utf-8")

    results["elapsed_sec"] = time.perf_counter() - t_all
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: results["pipelines"].get(k) for k in list(results["pipelines"])[:12]}, indent=2, default=str))
    print(f"[fold{fold}] done in {results['elapsed_sec']:.1f}s → {out_dir}", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", action="store_true")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--fold1-s2-check", action="store_true", help="Also run fold 1 S2-only")
    ap.add_argument("--s2-only", action="store_true")
    ap.add_argument("--max-val", type=int, default=None, help="Cap per-mouse per-task val size (default: full on demo, 256 official)")
    ap.add_argument("--robust-pool", action="store_true", default=True)
    ap.add_argument("--mean-pool", action="store_true", help="Disable Huber pooling")
    args = ap.parse_args()
    assert ALLOW_KAGGLE_SUBMIT is False

    paths = load_paths(ROOT)
    root = paths.official if args.official else paths.demo
    out = paths.root / "runs" / "exp00_full_official" / ("official" if args.official else "demo") / f"fold{args.fold}"
    out.mkdir(parents=True, exist_ok=True)

    max_val = args.max_val
    if max_val is None:
        max_val = None if not args.official else 256

    robust = not args.mean_pool
    run_fold(root, args.fold, out_dir=out, max_val=max_val, s2_only=args.s2_only, robust=robust)

    if args.fold1_s2_check and args.official:
        out1 = paths.root / "runs" / "exp00_full_official" / "official" / "fold1_s2"
        out1.mkdir(parents=True, exist_ok=True)
        run_fold(root, 1, out_dir=out1, max_val=max_val, s2_only=True, robust=robust)

    # Roll up metrics.json at exp root
    roll = {"allow_kaggle_submit": False, "folds": {}}
    base = paths.root / "runs" / "exp00_full_official"
    for p in sorted(base.glob("**/metrics.json")):
        roll["folds"][str(p.parent.relative_to(base))] = json.loads(p.read_text())
    (base / "metrics.json").write_text(json.dumps(roll, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
