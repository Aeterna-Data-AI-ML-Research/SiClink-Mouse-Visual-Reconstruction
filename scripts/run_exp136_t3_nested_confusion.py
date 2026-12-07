#!/usr/bin/env python3
"""EXP136 Nested T3 confusion-set reranker.

Selection lever (not new spike features): glyph↔glyph swap graph C from
train-rep LORO, then nested LR rerank inside union(top20 revised, top20 base).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["COPYFILE_DISABLE"] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
LOCAL = Path("/Users/mz/.cache/exp136_local")
sys.path.insert(0, "/Users/mz/.cache/exp129_torch_site")
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ALLOW_KAGGLE_SUBMIT = False
assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs/exp136_t3_nested_confusion"
CACHE = ROOT / ".cache_tmp/exp136_t3_nested_confusion"
G = 2408
MICE = ("mice1", "mice2")
TOPK = 20
NEG_FRAC = 0.07
MIX = 0.5
EXP70 = 22.520
SEED = 136


def log(msg: str) -> None:
    print(msg, flush=True)


def top_idx(P: np.ndarray, k: int) -> np.ndarray:
    # unsorted top-k indices
    return np.argpartition(-P, kth=k - 1, axis=1)[:, :k]


def log_rank_of(P: np.ndarray, ix: np.ndarray) -> np.ndarray:
    # 0-based rank → log1p(rank+1); ix (n,m)
    order = np.argsort(-P, axis=1)
    ranks = np.empty_like(order)
    rows = np.arange(len(P))[:, None]
    ranks[rows, order] = np.arange(P.shape[1])[None, :]
    return np.log1p(ranks[rows, ix].astype(np.float64))


def build_C_viewtime(mouse: str, ctx, ker_t3) -> dict:
    """Rep-LORO confusion: C_hold[h] from posterior on hold rep; gallery other reps.

    Uses T3 view+time@0.35 (stable, available). Matcher weight deferred — C is
    emission structure over glyphs, not a new neural score fused into exp70.
    """
    from scripts.exp32_expected_ocf import posterior
    from scripts.exp32_gaussian import add_evidence
    from scripts.exp35_residual_metric import view
    from scripts.exp50_temporal_filters import time_bank, time_components, score_time
    from siclink.exp121_core.common import load_train

    ids = ctx["ids"]
    sessions = list(ctx["train_sessions"])
    raw = [load_train(mouse, s)[0][ids].astype(np.float32) for s in sessions]
    C_holds = []
    for hold in (0, 1, 2):
        train_reps = [r for r in (0, 1, 2) if r != hold]
        # fit gallery on train_reps across sessions
        train = [x[:, train_reps] for x in raw]
        from scripts.exp66_visual_retrieval import neural_features as nf

        # view/time fit like exp69 gallery path
        profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train]
        fit, days = map(list, zip(*(time_bank(x, p) for x, p in zip(train, profiles))))
        filters = time_components(days, "t3")
        # query hold rep each session → accumulate posterior rows
        acc = np.zeros((G, G), np.float64)
        for j in range(3):
            trial = raw[j][:, hold : hold + 1]
            qq, y = time_bank(trial, profiles[j])
            lv = view(fit, qq, ker_t3, j)[2]
            lt = score_time(days, filters, y, ker_t3, j)
            L = add_evidence(lv, lt, 0.35).astype(np.float32)
            P = posterior(L, 0.36).astype(np.float64)
            acc += P
        acc = acc / 3.0 + 1.0 / G  # Laplace
        acc /= acc.sum(1, keepdims=True)
        C_holds.append(acc.astype(np.float32))
        log(f"  {mouse} C hold={hold} diag_mean={float(np.mean(np.diag(acc))):.4f}")
    return {h: C_holds[h] for h in range(3)}


def shortlist_union(rev: np.ndarray, base: np.ndarray, k: int = TOPK) -> np.ndarray:
    """(n, m) candidate indices, m<=2k, padded with -1; valid mask separate."""
    a = top_idx(rev, k)
    b = top_idx(base, k)
    n = len(rev)
    out = np.full((n, 2 * k), -1, np.int32)
    for i in range(n):
        u = np.unique(np.concatenate([a[i], b[i]]))
        out[i, : len(u)] = u
    return out


def pack_features(rev, base, other, ix, C, map_idx):
    """Feature matrix for valid candidates in ix (n,m) with -1 pads."""
    n, m = ix.shape
    rows = np.arange(n)[:, None]
    valid = ix >= 0
    # safe gather with 0 fill
    ix_clip = np.where(valid, ix, 0)
    lr = np.log(np.maximum(rev[rows, ix_clip], 1e-30))
    lb = np.log(np.maximum(base[rows, ix_clip], 1e-30))
    lo = np.log(np.maximum(other[rows, ix_clip], 1e-30))
    rr = log_rank_of(rev, ix_clip)
    rb = log_rank_of(base, ix_clip)
    ro = log_rank_of(other, ix_clip)
    # graph feats: C[c,MAP], C[MAP,c], C[c,c], mean_s log C[c,s] over shortlist
    map_b = np.broadcast_to(map_idx[:, None], ix_clip.shape)
    c_c_map = np.log(np.maximum(C[ix_clip, map_b], 1e-30))
    c_map_c = np.log(np.maximum(C[map_b, ix_clip], 1e-30))
    c_diag = np.log(np.maximum(C[ix_clip, ix_clip], 1e-30))
    mean_cs = np.zeros((n, m), np.float64)
    for i in range(n):
        sl = ix[i][ix[i] >= 0]
        if len(sl) == 0:
            continue
        mean_cs[i] = np.log(np.maximum(C[ix_clip[i]][:, sl], 1e-30)).mean(1)
    x = np.stack([lr, lb, lo, rr, rb, ro, c_c_map, c_map_c, c_diag, mean_cs], -1)
    return x, valid


def fit_lr(X, y, seed: int = SEED):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=350, random_state=seed),
    )
    model.fit(X, y)
    return model


def apply_mix(rev: np.ndarray, ix: np.ndarray, valid: np.ndarray, logits: np.ndarray) -> np.ndarray:
    """Mass-conserving 0.5 mix inside shortlist; outside unchanged."""
    new = rev.copy()
    n, m = ix.shape
    rows = np.arange(n)
    # softmax over valid logits
    masked = np.full((n, m), -np.inf, np.float64)
    masked[valid] = logits[valid]
    w = softmax(masked, axis=1)
    for i in range(n):
        sl = ix[i][valid[i]]
        if len(sl) == 0:
            continue
        mass = float(rev[i, sl].sum())
        orig = rev[i, sl]
        ww = w[i][valid[i]]
        new[i, sl] = (1.0 - MIX) * orig + MIX * (ww * mass)
        # renorm full row lightly
    new = np.maximum(new, 0)
    new /= np.maximum(new.sum(1, keepdims=True), 1e-30)
    return new.astype(np.float32)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    from scripts.exp40_portable import corrected_utility
    from siclink.exp121_core.common import fold_ctx, kernel_t3, make_memo, exact_png
    from siclink.paired_gate import paired_sample_bootstrap_z

    log("=" * 72)
    log("EXP136 Nested T3 confusion-set reranker")
    log("  C from view+time rep-LORO; LR session-LOSO on outer shortlists")
    log("  mix=0.5 mass-conserving; no τ/γ sweep; no exp70 logit fusion")
    log("=" * 72)

    ctx = fold_ctx(0)
    ids = np.asarray(ctx["ids"], np.int64)
    pix = ctx["pix"]
    ker_t3 = kernel_t3(ctx)
    u = np.load(LOCAL / "utility_f0.npy")
    with np.load(LOCAL / "correction_f0.npz") as z:
        util = corrected_utility(np.asarray(u), dict(z)).astype(np.float64)

    memo = make_memo("exp136_t3_f0", [LOCAL / "pairs_f0.npz"])
    memo.path = OUT / "pairs_f0.npz"
    truth = np.tile(ids, 3)

    report = {}
    all_scores = {}
    all_arch = {}

    for mouse in MICE:
        log(f"\n===== {mouse} =====")
        z = np.load(LOCAL / f"t3_f0_{mouse}.npz")
        rev = np.asarray(z["revised"], np.float32)  # (3,G,G)
        base = np.asarray(z["base"], np.float32)
        other = np.asarray(z["other"], np.float32)
        arch = np.load(LOCAL / f"f0_{mouse}.npz")
        arch_pred = np.asarray(arch["pred"], np.int64)
        arch_score = np.asarray(arch["score"], np.float64)

        # Parity diagnostics
        pred_loc = np.concatenate([(rev[s] @ util.T).argmax(1) for s in range(3)])
        pred_g = ids[pred_loc]
        parity = float(np.mean(pred_g == arch_pred))
        log(f"{mouse} revised@util parity vs arch pred: {parity:.4f}")
        # Use archived scores as official ctrl; working posterior = revised

        log(f"{mouse} building C (view+time rep-LORO)…")
        C_holds = build_C_viewtime(mouse, ctx, ker_t3)
        C_full = (C_holds[0] + C_holds[1] + C_holds[2]) / 3.0
        C_full = C_full / C_full.sum(1, keepdims=True)

        # Session-LOSO LR on outer blocks (leak-free: never train on eval session)
        rng = np.random.default_rng(SEED + int(mouse[-1]))
        new_blocks = []
        ctrl_blocks = []
        shuffle_blocks = []
        ablate_blocks = []
        r20_keep = []

        for hold_s in range(3):
            train_s = [s for s in range(3) if s != hold_s]
            # --- gather training features from train sessions ---
            feats, labels = [], []
            for s in train_s:
                # C for training: full C from reps (no outer leak). Nested C over
                # holds would require hold posteriors; session LOSO protects labels.
                C = C_full
                ix = shortlist_union(rev[s], base[s], TOPK)
                map_idx = rev[s].argmax(1)
                x, valid = pack_features(rev[s], base[s], other[s], ix, C, map_idx)
                y = ix == np.arange(G)[:, None]
                keep = valid & (y | (rng.random(y.shape) < NEG_FRAC))
                feats.append(x[keep])
                labels.append(y[keep].astype(np.int32))
            Xtr = np.concatenate(feats, 0)
            ytr = np.concatenate(labels, 0)
            # drop NaN/inf
            ok = np.isfinite(Xtr).all(1)
            model = fit_lr(Xtr[ok], ytr[ok])

            # C-ablated model (first 6 feats only)
            model_ab = fit_lr(Xtr[ok][:, :6], ytr[ok])

            # shuffle-C model: rebuild features with column-shuffled C
            perm = rng.permutation(G)
            C_sh = C_full[perm][:, perm]
            feats_sh = []
            labels_sh = []
            for s in train_s:
                ix = shortlist_union(rev[s], base[s], TOPK)
                map_idx = rev[s].argmax(1)
                x, valid = pack_features(rev[s], base[s], other[s], ix, C_sh, map_idx)
                y = ix == np.arange(G)[:, None]
                keep = valid & (y | (rng.random(y.shape) < NEG_FRAC))
                feats_sh.append(x[keep])
                labels_sh.append(y[keep].astype(np.int32))
            Xsh = np.concatenate(feats_sh, 0)
            ysh = np.concatenate(labels_sh, 0)
            oksh = np.isfinite(Xsh).all(1)
            model_sh = fit_lr(Xsh[oksh], ysh[oksh])

            # --- apply to held session ---
            s = hold_s
            C = C_full
            ix = shortlist_union(rev[s], base[s], TOPK)
            map_idx = rev[s].argmax(1)
            x, valid = pack_features(rev[s], base[s], other[s], ix, C, map_idx)
            logits = np.full(ix.shape, -np.inf, np.float64)
            flat = x.reshape(-1, x.shape[-1])
            vflat = valid.reshape(-1)
            fin = np.isfinite(flat).all(1) & vflat
            logits_flat = np.full(len(flat), -np.inf)
            logits_flat[fin] = model.decision_function(flat[fin])
            logits = logits_flat.reshape(ix.shape)

            new_p = apply_mix(rev[s], ix, valid, logits)
            new_blocks.append(new_p)
            ctrl_blocks.append(rev[s])

            # R@20 stability
            truth_row = np.arange(G)
            r20_rev = float((top_idx(rev[s], TOPK) == truth_row[:, None]).any(1).mean())
            r20_new = float((top_idx(new_p, TOPK) == truth_row[:, None]).any(1).mean())
            r20_keep.append((r20_rev, r20_new))

            # shuffle apply
            xsh, validsh = pack_features(rev[s], base[s], other[s], ix, C_sh, map_idx)
            logits_sh = np.full(ix.shape, -np.inf, np.float64)
            flat = xsh.reshape(-1, xsh.shape[-1])
            vflat = validsh.reshape(-1)
            fin = np.isfinite(flat).all(1) & vflat
            lf = np.full(len(flat), -np.inf)
            lf[fin] = model_sh.decision_function(flat[fin])
            shuffle_blocks.append(apply_mix(rev[s], ix, validsh, lf.reshape(ix.shape)))

            # ablate apply
            logits_ab = np.full(ix.shape, -np.inf, np.float64)
            flat6 = x.reshape(-1, x.shape[-1])[:, :6]
            fin = np.isfinite(x.reshape(-1, x.shape[-1])).all(1) & valid.reshape(-1)
            lf = np.full(len(flat6), -np.inf)
            lf[fin] = model_ab.decision_function(flat6[fin])
            ablate_blocks.append(apply_mix(rev[s], ix, valid, lf.reshape(ix.shape)))

            log(
                f"  hold_s={hold_s} R@20 rev={r20_rev:.4f} new={r20_new:.4f} "
                f"n_train={ok.sum()}"
            )

        def decode_blocks(blocks):
            preds = []
            for P in blocks:
                preds.append((P @ util.T).argmax(1))
            return ids[np.concatenate(preds)]

        pred_new = decode_blocks(new_blocks)
        pred_ctrl = decode_blocks(ctrl_blocks)
        pred_sh = decode_blocks(shuffle_blocks)
        pred_ab = decode_blocks(ablate_blocks)

        sc_new = exact_png(pred_new, truth, pix, memo, n_workers=1)
        sc_ctrl = exact_png(pred_ctrl, truth, pix, memo, n_workers=1)
        sc_sh = exact_png(pred_sh, truth, pix, memo, n_workers=1)
        sc_ab = exact_png(pred_ab, truth, pix, memo, n_workers=1)

        log(
            f"{mouse} Exact new={sc_new.mean():.4f} ctrl_rev={sc_ctrl.mean():.4f} "
            f"arch70={arch_score.mean():.4f} shuffle={sc_sh.mean():.4f} ablate={sc_ab.mean():.4f}"
        )

        report[mouse] = dict(
            parity=parity,
            exact_new=float(sc_new.mean()),
            exact_ctrl_rev=float(sc_ctrl.mean()),
            exact_arch70=float(arch_score.mean()),
            exact_shuffle=float(sc_sh.mean()),
            exact_ablate=float(sc_ab.mean()),
            delta_vs_arch=float(sc_new.mean() - arch_score.mean()),
            delta_vs_ctrl=float(sc_new.mean() - sc_ctrl.mean()),
            delta_vs_ablate=float(sc_new.mean() - sc_ab.mean()),
            r20=r20_keep,
        )
        all_scores[mouse] = sc_new
        all_arch[mouse] = arch_score
        np.savez_compressed(
            CACHE / f"{mouse}.npz",
            score=sc_new,
            ctrl=sc_ctrl,
            shuffle=sc_sh,
            ablate=sc_ab,
            arch=arch_score,
            pred=pred_new,
            C_diag=np.diag(C_full),
        )

    memo.save()

    mean_new = 0.5 * (report["mice1"]["exact_new"] + report["mice2"]["exact_new"])
    mean_arch = 0.5 * (report["mice1"]["exact_arch70"] + report["mice2"]["exact_arch70"])
    mean_sh = 0.5 * (report["mice1"]["exact_shuffle"] + report["mice2"]["exact_shuffle"])
    mean_ab = 0.5 * (report["mice1"]["exact_ablate"] + report["mice2"]["exact_ablate"])
    d_m1 = report["mice1"]["delta_vs_arch"]
    d_m2 = report["mice2"]["delta_vs_arch"]
    a = np.concatenate([all_scores[m] for m in MICE])
    b = np.concatenate([all_arch[m] for m in MICE])
    boot = paired_sample_bootstrap_z(a.reshape(-1, G).mean(0), b.reshape(-1, G).mean(0), seed=SEED)
    delta, z = float(a.mean() - b.mean()), float(boot["z"])

    gate_exact = mean_new >= 23.520 and delta >= 1.0 and z >= 3.0
    gate_mice = d_m1 >= 0.20 and d_m2 >= 0.20
    gate_sh = mean_sh <= 22.70
    gate_ab = (mean_new - mean_ab) >= 0.50

    if gate_exact and gate_mice and gate_sh and gate_ab:
        verdict = "LEAP_KEEP"
    elif delta >= 0.50 and z >= 3 and d_m1 > 0 and d_m2 > 0 and gate_ab:
        verdict = "SOLID_KEEP"
    elif delta > 0 and gate_ab and d_m1 > 0 and d_m2 > 0:
        verdict = "SIGNAL_ITERATE"
    else:
        verdict = "KILL"

    wall = time.time() - t0
    rep = dict(
        experiment="EXP136_T3_NESTED_CONFUSION",
        compliance_tag="TRANSDUCTIVE",
        ALLOW_KAGGLE_SUBMIT=False,
        prior_kills=["EXP133", "EXP134", "EXP135"],
        mean_new=mean_new,
        mean_arch70=mean_arch,
        mean_shuffle=mean_sh,
        mean_ablate=mean_ab,
        delta_vs_arch70=delta,
        z=z,
        d_m1=d_m1,
        d_m2=d_m2,
        gates=dict(exact=gate_exact, mice=gate_mice, shuffle=gate_sh, ablate=gate_ab),
        mice=report,
        verdict=verdict,
        wall_s=wall,
        note="C from view+time@0.35 rep-LORO; LR session-LOSO on outer caches; parity may be <1 vs arch pred",
    )
    (OUT / "REPORT_exp136.json").write_text(json.dumps(rep, indent=2, default=float))

    print("\n## EXP136 Nested T3 Confusion Reranker")
    print("| mouse | new | arch70 | Δ | shuffle | ablate | parity |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for m in MICE:
        r = report[m]
        print(
            f"| {m} | {r['exact_new']:.3f} | {r['exact_arch70']:.3f} | {r['delta_vs_arch']:+.3f} | "
            f"{r['exact_shuffle']:.3f} | {r['exact_ablate']:.3f} | {r['parity']:.3f} |"
        )
    print(
        f"| mean | {mean_new:.3f} | {mean_arch:.3f} | {delta:+.3f} | {mean_sh:.3f} | {mean_ab:.3f} | — |"
    )
    print(f"**VERDICT={verdict}** z={z:.2f} gates={rep['gates']} wall_s={wall:.1f}")
    print(f"wrote {OUT / 'REPORT_exp136.json'}")


if __name__ == "__main__":
    main()
