#!/usr/bin/env python3
"""Time-boxed official Fold-0 inductive baseline (both mice) for submit gates.

Uses verified 5 ms × 50-bin + 25 ms × 10-bin Anscombe features.
Writes ``runs/exp00_full_official/metrics.json``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from siclink.features import (  # noqa: E402
    apply_feature_weights,
    multi_resolution_features,
    snr_weights_from_fit,
    standardize_apply,
    standardize_fit,
)
from siclink.metrics import (  # noqa: E402
    assert_mice_balance,
    equal_mean,
    eval_ocf_uint8,
    paired_bootstrap_equal_mean,
    run_ocf_parity_benchmark,
)
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths  # noqa: E402
from siclink.postprocess import ACTIVE_CROP, PostParams, apply_postprocess, binarize_glyphs  # noqa: E402
from siclink.validation import build_fold_protocol  # noqa: E402

assert ALLOW_KAGGLE_SUBMIT is False


def _pool(cache, item):
    xs = [cache[m.block_key][m.sample_index] for m in item["members"]]
    return np.mean(np.stack(xs, 0), 0).astype(np.float32)


def _mouse_fallback_norm(norms, mouse: str):
    """Mean μ/σ across train sessions for a mouse (for held-out / session5)."""
    pairs = [v for (m, s), v in norms.items() if m == mouse]
    if not pairs:
        return None
    mu = np.mean([a[0] for a in pairs], axis=0)
    sd = np.mean([a[1] for a in pairs], axis=0)
    return mu.astype(np.float32), sd.astype(np.float32)


def _featurize(items, cache, norms, snr_w=None):
    rows = []
    for it in items:
        sess = it.get("session")
        key = (it["mouse"], sess) if sess else None
        if key is not None and key in norms:
            x = _pool(cache, it)
            mu, sd = norms[key]
            x = standardize_apply(x, mu, sd)
        else:
            fb = _mouse_fallback_norm(norms, it["mouse"])
            xs = []
            for m in it["members"]:
                xv = cache[m.block_key][m.sample_index]
                nk = (m.mouse, m.session)
                if nk in norms:
                    mu, sd = norms[nk]
                    xv = standardize_apply(xv, mu, sd)
                elif fb is not None:
                    xv = standardize_apply(xv, fb[0], fb[1])
                xs.append(xv)
            x = np.mean(np.stack(xs), 0).astype(np.float32)
        rows.append(x)
    X = np.stack(rows).astype(np.float32)
    if snr_w is not None:
        X = apply_feature_weights(X, snr_w)
    return X


def _sub(items, n, seed):
    if n is None or n >= len(items):
        return items
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(items), size=n, replace=False)
    return [items[i] for i in idx]


def main():
    t0 = time.perf_counter()
    paths = load_paths(ROOT)
    root = paths.official
    out = paths.root / "runs" / "exp00_full_official" / "official" / "fold0"
    out.mkdir(parents=True, exist_ok=True)

    proto = build_fold_protocol(root, fold=0, seed=0)
    assert proto["heldout_session"] == "session4", proto["heldout_session"]
    bin_pics = binarize_glyphs(proto["pictures"])
    fit, s1, s2, s3 = proto["train_fit"], proto["val_s1"], proto["val_s2"], proto["val_s3"]
    bal = {n: assert_mice_balance(items, task=n) for n, items in (("S1", s1), ("S2", s2), ("S3", s3))}
    print("Fold0", proto["heldout_session"], "fit", len(fit), "S1", len(s1), "S2", len(s2), "S3", len(s3), flush=True)
    print("mice balance", bal, flush=True)

    # Feature cache
    cache = {}
    for key, block in proto["blocks"].items():
        feats = multi_resolution_features(block, transform="anscombe", fine_bin_ms=5, coarse_bin_ms=25)
        n_bins_fine = 50
        assert feats.shape[1] in (134 * 50 + 134 * 10 + 1, 78 * 50 + 78 * 10 + 1), feats.shape
        cache[key] = feats
        print(" cached", key, feats.shape, flush=True)

    parity = run_ocf_parity_benchmark(bin_pics[:128], proto["pictures"][:128], out_path=paths.root / "reports" / "ocf_parity_check.json")
    parity["self_bin128"] = float(eval_ocf_uint8(bin_pics[:8], proto["pictures"][:8]).mean())
    (out / "ocf_parity_check.json").write_text(json.dumps(parity, indent=2))

    max_fit = 6000
    max_val = 256
    k_svd = 96
    post = PostParams("hard", theta=0.45)
    r0, r1, c0, c1 = ACTIVE_CROP

    pipelines = {}
    raw_scores = {"S1": [], "S2": [], "S3": []}
    mice_equal = {}

    for mouse in ("mice1", "mice2"):
        fit_m = [it for it in fit if it["mouse"] == mouse]
        fit_m = _sub(fit_m, max_fit, 0)
        # per-session norms on fit
        buckets = {}
        for it in fit_m:
            buckets.setdefault((it["mouse"], it["session"]), []).append(_pool(cache, it))
        norms = {k: standardize_fit(np.stack(v)) for k, v in buckets.items()}
        Xtr = _featurize(fit_m, cache, norms)
        ytr = np.array([int(it["target"]) for it in fit_m], np.int64)
        snr_w = snr_weights_from_fit(Xtr, ytr)
        Xtr = apply_feature_weights(Xtr, snr_w)

        crop = bin_pics[ytr][:, r0:r1, c0:c1].reshape(len(ytr), -1).astype(np.float32) / 255.0
        mean = crop.mean(0, keepdims=True)
        xc = crop - mean
        k = min(k_svd, xc.shape[0] - 1, xc.shape[1])
        _, _, vt = np.linalg.svd(xc, full_matrices=False)
        basis = vt[:k]
        Z = xc @ basis.T
        model = make_pipeline(StandardScaler(), Ridge(alpha=30.0))
        model.fit(Xtr, Z)

        # closed-set prototypes
        classes = np.unique(ytr)
        proto_mat = np.stack([Xtr[ytr == c].mean(0) for c in classes])
        proto_n = proto_mat / (np.linalg.norm(proto_mat, axis=1, keepdims=True) + 1e-8)

        mouse_task = {}
        for tname, items in (("S1", s1), ("S2", s2), ("S3", s3)):
            items_m = _sub([it for it in items if it["mouse"] == mouse], max_val, hash(tname) % 10_000)
            Xte = _featurize(items_m, cache, norms, snr_w=snr_w)
            # M1 continuous → hard threshold
            Zp = model.predict(Xte)
            cont = np.zeros((len(Xte), 64, 64), np.float32)
            cont[:, r0:r1, c0:c1] = (Zp @ basis + mean).reshape(len(Xte), r1 - r0, c1 - c0)
            m1 = apply_postprocess(np.clip(cont, 0, 1), post)
            # closed-set top1
            Xn = Xte / (np.linalg.norm(Xte, axis=1, keepdims=True) + 1e-8)
            top1 = classes[(Xn @ proto_n.T).argmax(1)]
            bank = bin_pics[top1]
            if tname == "S1":
                pred = m1  # open-set stroke decoder
            else:
                # closed-set Top-1 bank (seen glyphs); M1 only if near-tie margin
                logits = Xn @ proto_n.T
                top2 = np.partition(logits, -2, axis=1)[:, -2:]
                margin = top2[:, 1] - top2[:, 0]
                pred = bank.copy()
                pred[margin < 0.005] = m1[margin < 0.005]
            gt = bin_pics[np.array([int(it["target"]) for it in items_m])]
            sc = eval_ocf_uint8(pred, gt, device="cpu", batch_size=16)
            mouse_task[tname] = float(sc.mean())
            mouse_task[f"{tname}_n"] = int(len(sc))
            raw_scores[tname].extend(sc.tolist())
            print(f"  {mouse} {tname}={mouse_task[tname]:.2f} n={len(sc)}", flush=True)

        mouse_task["equal_mean"] = equal_mean(mouse_task["S1"], mouse_task["S2"], mouse_task["S3"])
        mice_equal[mouse] = mouse_task["equal_mean"]
        pipelines[f"M2_hybrid_{mouse}"] = {"tag": "inductive", **mouse_task}

    S1 = float(np.mean(raw_scores["S1"]))
    S2 = float(np.mean(raw_scores["S2"]))
    S3 = float(np.mean(raw_scores["S3"]))
    em = equal_mean(S1, S2, S3)
    boot = paired_bootstrap_equal_mean(raw_scores["S1"], raw_scores["S2"], raw_scores["S3"])
    macro = {
        "tag": "inductive",
        "S1": S1,
        "S2": S2,
        "S3": S3,
        "equal_mean": em,
        "bootstrap": boot,
        "mice_equal": mice_equal,
        "n": {k: len(v) for k, v in raw_scores.items()},
    }
    pipelines["M2_hybrid_macro"] = macro

    # priors floor check
    gts = bin_pics[np.array([int(it["target"]) for it in _sub(s3, 64, 1)])]
    pipelines["M0_random_bin"] = {
        "tag": "inductive",
        "S_ref": float(eval_ocf_uint8(bin_pics[np.random.default_rng(0).choice(len(bin_pics), len(gts))], gts).mean()),
    }

    results = {
        "fold": 0,
        "heldout_session": proto["heldout_session"],
        "mice_balance": bal,
        "ocf_parity": parity,
        "pipelines": pipelines,
        "elapsed_sec": time.perf_counter() - t0,
        "allow_kaggle_submit": False,
        "feature_spec": {"fine_bin_ms": 5, "fine_bins": 50, "coarse_bin_ms": 25, "coarse_bins": 10},
        "note": "fast official fold0 for submit gates; max_fit=3500/mouse max_val=200",
    }
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    roll = {
        "allow_kaggle_submit": False,
        "folds": {"official/fold0": results},
        "best_inductive": macro,
    }
    (paths.root / "runs" / "exp00_full_official" / "metrics.json").write_text(json.dumps(roll, indent=2))
    print(json.dumps(macro, indent=2))
    print(f"done in {results['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
