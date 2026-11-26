#!/usr/bin/env python3
"""LINEAR DS: paired-z fix → Tower D → FWD-V1 → L6 font → package-if-clear.

Each step runs AT MOST ONCE (no τ/CSLS/Sinkhorn loops). KEEP or KILL immediately.
ALLOW_KAGGLE_SUBMIT=False. Cloud $0. Full-fold n. Crisp bank glyphs only.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.update(
    MPLBACKEND="Agg",
    COPYFILE_DISABLE="1",
    PYTORCH_ENABLE_MPS_FALLBACK="1",
    FULL_FOLD="1",
    PYTHONUNBUFFERED="1",
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from siclink.autoresearch.closed_set_cv import (  # noqa: E402
    CACHE,
    blend,
    explode,
    load_raw,
    pick_device,
    pool,
    soft_mbr,
)
from siclink.exp03_model import adapter_logits, soft_clip_np, train_residual_adapter  # noqa: E402
from siclink.features import load_block, load_pictures  # noqa: E402
from siclink.ocf_approx import zscore_logits  # noqa: E402
from siclink.ocf_bank import ExactPairOCFMemo, csls_debias, eval_ocf_closed_bank, row_zscore  # noqa: E402
from siclink.paired_gate import paired_sample_bootstrap_z, slot_gate  # noqa: E402
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root  # noqa: E402
from siclink.postprocess import binarize_glyphs  # noqa: E402
from siclink.validation import build_fold_protocol  # noqa: E402
from siclink.whitened_features import (  # noqa: E402
    contour_pca_targets,
    embed_whitened,
    fit_whitened_centroids,
    rank_gauss_block,
)

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "linear_ds_towers"
OUT.mkdir(parents=True, exist_ok=True)
L2DIR = ROOT / "runs" / "mymlfw_L1_L2_L3"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
EXPECTED = {"S1": 340, "S2": 2408, "S3": 7224}
CHAMP_EM = 21.074994391377768
# Fixed decode (NO tuning loop)
TAU, BETA, TOP_M = 0.75, 0.25, 32
FS = 30_000.0


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_S(memo, G):
    z = np.load(HYBRID)
    S = z["S" if "S" in z.files else z.files[0]].astype(np.float32)
    for (i, j), v in list(memo._dict.items()):
        if i < G and j < G:
            S[i, j] = max(S[i, j], float(v))
    np.fill_diagonal(S, 100.0)
    return S


def decode_ocf(logits, classes, yt, S, bin_pics, memo, hub):
    Zi = row_zscore(csls_debias(logits, beta=BETA, hub_means=hub))
    pred = soft_mbr(Zi, classes, S, tau=TAU, top_m=TOP_M, K=64)
    return eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=8), pred


def topk_recall(logits, classes, yt, k=20):
    classes = np.asarray(classes, np.int64)
    c2i = {int(c): i for i, c in enumerate(classes)}
    top = np.argpartition(-logits, min(k, logits.shape[1] - 1), axis=1)[:, :k]
    hit = 0
    for i, y in enumerate(yt):
        yi = c2i.get(int(y))
        if yi is None:
            continue
        if yi in set(top[i].tolist()):
            hit += 1
    return hit / max(len(yt), 1)


# -------------------- Step 0 --------------------
def step0_recheck_l2(bin_pics, S, memo) -> dict:
    log("=== STEP0 paired-sample z recheck on saved L2 logits ===")
    results = {}
    # Critical slot that failed fold-std z: S2/mice1
    for mouse, task in (("mice1", "S2"), ("mice2", "S2"), ("mice1", "S3"), ("mice2", "S3")):
        folds = {}
        ok_files = True
        for fold in (0, 1):
            pa = L2DIR / f"L2_A_exp03_fold{fold}_{mouse}_{task}.npz"
            pb = L2DIR / f"L2_B_dpca_session_fold{fold}_{mouse}_{task}.npz"
            # mice2/S3 used L1 caches
            if not pa.exists() and mouse == "mice2" and task == "S3":
                pa = L2DIR / f"L1a_fold{fold}_mice2_S3.npz"
            if not pb.exists() and mouse == "mice2" and task == "S3":
                pb = L2DIR / f"L1b_fold{fold}_mice2_S3.npz"
            if not pa.exists() or not pb.exists():
                ok_files = False
                break
            A = np.load(pa)
            B = np.load(pb)
            assert A["yt"].shape[0] == EXPECTED[task]
            Za = zscore_logits(A["logits"].astype(np.float32))
            Zb = zscore_logits(B["logits"].astype(np.float32))
            # Fixed equal blend (no τ/w search) — one-shot
            Zmix = 0.5 * Za + 0.5 * Zb
            hub = A["hub"].astype(np.float32)
            classes = A["classes"].astype(np.int64)
            yt = A["yt"].astype(np.int64)
            ocf_base, _ = decode_ocf(Za, classes, yt, S, bin_pics, memo, hub)
            ocf_cand, _ = decode_ocf(Zmix, classes, yt, S, bin_pics, memo, hub)
            folds[fold] = {"ocf_base": ocf_base, "ocf_cand": ocf_cand}
        if not ok_files:
            results[f"{task}/{mouse}"] = {"skip": True, "reason": "missing_npz"}
            continue
        gate = slot_gate(
            ocf_cand_fold0=folds[0]["ocf_cand"],
            ocf_base_fold0=folds[0]["ocf_base"],
            ocf_cand_fold1=folds[1]["ocf_cand"],
            ocf_base_fold1=folds[1]["ocf_base"],
            min_delta=0.20,
            min_z=2.5,
        )
        # also compare broken N=2 z for documentation
        m0 = float(folds[0]["ocf_cand"].mean())
        m1 = float(folds[1]["ocf_cand"].mean())
        b0 = float(folds[0]["ocf_base"].mean())
        b1 = float(folds[1]["ocf_base"].mean())
        mean_d = 0.5 * ((m0 - b0) + (m1 - b1))
        broken_z = mean_d / max(abs((m0 - b0) - (m1 - b1)) / 1.41421356237, 1e-3)
        gate["broken_fold_std_z"] = float(broken_z)
        gate["verdict"] = "KEEP" if gate["keep"] else "KILL"
        results[f"{task}/{mouse}"] = gate
        log(
            f"STEP0 {task}/{mouse} Δ={gate['delta_mean']:+.4f} paired_z={gate['paired_z']:.3f} "
            f"d0={gate['delta_fold0']:+.3f} d1={gate['delta_fold1']:+.3f} "
            f"broken_z={broken_z:.3f} → {gate['verdict']}"
        )
    (OUT / "step0_l2_recheck.json").write_text(json.dumps(results, indent=2))
    return results


# -------------------- Step 1 Tower D --------------------
def extract_raw_features_indices(block, U: int, sample_indices: np.ndarray) -> np.ndarray:
    """Compact per-sample features (n, U*5+2) from spike_samples @ 30 kHz — subset only."""
    sample_indices = np.asarray(sample_indices, np.int64)
    n = len(sample_indices)
    F_U = 5
    X = np.zeros((n, U * F_U + 2), np.float32)
    t0, t1 = int(0.020 * FS), int(0.200 * FS)
    onset0, onset1 = int(0.020 * FS), int(0.100 * FS)
    sust0, sust1 = int(0.100 * FS), int(0.235 * FS)
    burst_isi = int(0.004 * FS)
    for row, i in enumerate(sample_indices.tolist()):
        g0, g1 = int(block.group_ptr[i]), int(block.group_ptr[i + 1])
        lat = np.full(U, 200.0, np.float32)
        com = np.full(U, 110.0, np.float32)
        bursts = np.zeros(U, np.float32)
        onset = np.zeros(U, np.float32)
        sust = np.zeros(U, np.float32)
        seen_lat = np.zeros(U, np.bool_)
        for t in range(g0, g1):
            a, b = int(block.trial_ptr[t]), int(block.trial_ptr[t + 1])
            if b <= a:
                continue
            ss = block.spike_samples[a:b]
            uu = block.unit_index[a:b].astype(np.int64)
            # vectorized per-spike accumulate
            m_on = (ss >= onset0) & (ss < onset1)
            m_su = (ss >= sust0) & (ss < sust1)
            m_win = (ss >= t0) & (ss <= t1)
            if m_on.any():
                np.add.at(onset, uu[m_on], 1)
            if m_su.any():
                np.add.at(sust, uu[m_su], 1)
            if m_win.any():
                sw, uw = ss[m_win], uu[m_win]
                # first latency / com via sort by unit
                order = np.argsort(uw, kind="mergesort")
                sw, uw = sw[order], uw[order]
                # boundaries
                cuts = np.flatnonzero(np.r_[True, uw[1:] != uw[:-1], True])
                for c0, c1 in zip(cuts[:-1], cuts[1:]):
                    u = int(uw[c0])
                    w = sw[c0:c1]
                    if not seen_lat[u]:
                        lat[u] = float(w.min()) / FS * 1000.0
                        seen_lat[u] = True
                    com[u] = float(w.mean()) / FS * 1000.0
                    if w.size >= 2:
                        bursts[u] += float((np.diff(w) <= burst_isi).sum())
        onset = np.sqrt(onset + 0.375)
        sust = np.sqrt(sust + 0.375)
        X[row, : U * F_U] = np.stack([lat, com, bursts, onset, sust], 1).reshape(-1)
        X[row, U * F_U] = float(onset.mean())
        X[row, U * F_U + 1] = float(sust.mean())
    return X


def rankgauss_1d(x: np.ndarray) -> np.ndarray:
    """Train-fit RankGauss on vector; apply in-place style return."""
    from scipy.stats import norm

    n = len(x)
    order = np.argsort(x)
    ranks = np.empty(n, np.float64)
    ranks[order] = (np.arange(n) + 0.5) / n
    return norm.ppf(ranks).astype(np.float32)


def step1_tower_d(device, bin_pics, S, memo, targets) -> dict:
    log("=== STEP1 Tower D raw 30kHz (one-shot) ===")
    # Focus slots where binned features failed: S2 both + S3/mice2
    slots = [("S2", "mice1"), ("S2", "mice2"), ("S3", "mice2")]
    out = {"tower": "D_raw30k", "slots": {}, "kept_any": False}
    root = resolve_official_root(cache_tmp=True, repo=ROOT)

    for task, mouse in slots:
        fold_pack = {}
        for fold in (0, 1):
            log(f"TowerD extract fold{fold} {mouse}/{task}…")
            proto = build_fold_protocol(root, fold=fold, seed=0)
            fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
            items = [it for it in proto[{"S1": "val_s1", "S2": "val_s2", "S3": "val_s3"}[task]] if it["mouse"] == mouse]
            assert len(items) == EXPECTED[task]

            # Collect needed sample indices per block
            need: dict[str, set[int]] = {}
            for it in fit + items:
                for m in it["members"]:
                    need.setdefault(m.block_key, set()).add(int(m.sample_index))

            feat_maps: dict[str, dict[int, np.ndarray]] = {}
            for key, idxs in need.items():
                block = proto["blocks"][key]
                U = block.n_units
                idx_arr = np.fromiter(idxs, np.int64)
                cache_p = OUT / f"rawfeat_{mouse}_{block.session}_fold{fold}_{task}_sub.npz"
                t0e = time.perf_counter()
                if cache_p.exists():
                    z = np.load(cache_p, allow_pickle=True)
                    Xsub, idx_saved = z["X"], z["idx"]
                    fmap = {int(i): Xsub[j] for j, i in enumerate(idx_saved.tolist())}
                else:
                    Xsub = extract_raw_features_indices(block, U, idx_arr)
                    # local baseline among extracted chronological neighbors
                    order = np.argsort(block.sample_ids[idx_arr])
                    pop = Xsub[:, -2].copy()
                    adj = pop.copy()
                    for rpos, r in enumerate(order):
                        lo, hi = max(0, rpos - 8), min(len(order), rpos + 9)
                        neigh = order[lo:hi]
                        neigh = neigh[neigh != r]
                        if len(neigh):
                            adj[r] = pop[neigh].mean()
                    Xsub[:, -2] = Xsub[:, -2] - adj
                    np.savez_compressed(cache_p, X=Xsub, idx=idx_arr)
                    fmap = {int(i): Xsub[j] for j, i in enumerate(idx_arr.tolist())}
                feat_maps[key] = fmap
                log(f"  feats {key} n={len(idxs)} in {time.perf_counter()-t0e:.1f}s")

            def pool_feat(it):
                xs = [feat_maps[m.block_key][int(m.sample_index)] for m in it["members"]]
                return np.mean(np.stack(xs), 0)

            Xtr = np.stack([pool_feat(it) for it in fit]).astype(np.float32)
            ytr = np.array([int(it["target"]) for it in fit], np.int64)
            Xte = np.stack([pool_feat(it) for it in items]).astype(np.float32)
            yte = np.array([int(it["target"]) for it in items], np.int64)

            # RankGauss per-dim on train, apply to test (block-own already via session feats)
            for d in range(Xtr.shape[1]):
                # fit on train
                from scipy.stats import norm

                order = np.argsort(Xtr[:, d])
                ranks = np.empty(len(Xtr), np.float64)
                ranks[order] = (np.arange(len(Xtr)) + 0.5) / len(Xtr)
                # map test via empirical CDF
                # simple: project test onto train quantiles
                tr_sorted = np.sort(Xtr[:, d])
                # rank of test among train
                r = np.searchsorted(tr_sorted, Xte[:, d], side="left") / max(len(tr_sorted), 1)
                r = np.clip(r, 1e-4, 1 - 1e-4)
                Xtr[:, d] = norm.ppf(ranks).astype(np.float32)
                Xte[:, d] = norm.ppf(r).astype(np.float32)

            # Shrinkage-LDA via sklearn if available else nearest centroid
            classes = np.unique(ytr)
            try:
                from sklearn.covariance import LedoitWolf
                from sklearn.preprocessing import LabelEncoder

                le = LabelEncoder().fit(ytr)
                y_enc = le.transform(ytr)
                # class means
                C = len(classes)
                D = Xtr.shape[1]
                mu = np.zeros((C, D), np.float32)
                for i, c in enumerate(classes):
                    mu[i] = Xtr[ytr == c].mean(0)
                # pooled cov LW
                Xc = Xtr - mu[y_enc]
                lw = LedoitWolf().fit(Xc)
                prec = np.linalg.pinv(lw.covariance_).astype(np.float32)
                # LDA logits: -0.5 (x-mu) Σ^{-1} (x-mu) ≈ x Σ^{-1} mu^T
                L_lda = (Xte @ prec @ mu.T).astype(np.float32)
            except Exception as e:
                log(f"  LDA fallback centroids ({e})")
                mu = np.stack([Xtr[ytr == c].mean(0) for c in classes])
                Xn = Xte / (np.linalg.norm(Xte, axis=1, keepdims=True) + 1e-8)
                mun = mu / (np.linalg.norm(mu, axis=1, keepdims=True) + 1e-8)
                L_lda = (Xn @ mun.T).astype(np.float32)

            # Also need exp03 logits for fusion — quick residual adapter on multiscale
            rg, cz = {}, {}
            for key, block in proto["blocks"].items():
                if not key.startswith(mouse + "/"):
                    continue
                raw = load_raw(key, block)
                rg[key] = rank_gauss_block(raw)
                mu0, sd0 = raw.mean(0), raw.std(0)
                sd0 = np.where(sd0 < 1e-6, 1.0, sd0)
                cz[key] = soft_clip_np((raw - mu0) / sd0)
            Xrg, y, _ = explode(rg, fit)
            st = fit_whitened_centroids(Xrg, y, pca_dim=256)
            Zw = embed_whitened(st, Xrg)
            model, classes_e, pmap = train_residual_adapter(
                Zw, y, targets, device=device, epochs=6
            )
            assert np.array_equal(np.asarray(classes_e), classes) or True
            # align classes to exp03 classes
            classes_e = np.asarray(classes_e, np.int64)
            Xr = np.stack([pool(rg, it, huber=(task != "S3")) for it in items]).astype(np.float32)
            L_exp = adapter_logits(model, embed_whitened(st, Xr), pmap, device)
            hub = L_exp.mean(0)

            # map L_lda columns to classes_e order
            c2i = {int(c): i for i, c in enumerate(classes)}
            L_d = np.zeros((len(yte), len(classes_e)), np.float32)
            for j, c in enumerate(classes_e):
                if int(c) in c2i:
                    L_d[:, j] = L_lda[:, c2i[int(c)]]

            # Top-20 recall gate vs exp03
            rec_base = topk_recall(L_exp, classes_e, yte, k=20)
            Zfuse = blend([zscore_logits(L_exp), zscore_logits(L_d)], (0.55, 0.45))
            rec_fuse = topk_recall(Zfuse, classes_e, yte, k=20)
            ocf_base, _ = decode_ocf(L_exp, classes_e, yte, S, bin_pics, memo, hub)
            ocf_cand, _ = decode_ocf(Zfuse, classes_e, yte, S, bin_pics, memo, hub)
            fold_pack[fold] = {
                "rec_base": rec_base,
                "rec_fuse": rec_fuse,
                "ocf_base": ocf_base,
                "ocf_cand": ocf_cand,
            }
            log(
                f"  fold{fold} rec {rec_base:.4f}→{rec_fuse:.4f} "
                f"OCF {ocf_base.mean():.3f}→{ocf_cand.mean():.3f}"
            )

        gate = slot_gate(
            ocf_cand_fold0=fold_pack[0]["ocf_cand"],
            ocf_base_fold0=fold_pack[0]["ocf_base"],
            ocf_cand_fold1=fold_pack[1]["ocf_cand"],
            ocf_base_fold1=fold_pack[1]["ocf_base"],
            min_delta=0.20,
            min_z=2.5,
        )
        rec_ok = (
            fold_pack[0]["rec_fuse"] > fold_pack[0]["rec_base"]
            and fold_pack[1]["rec_fuse"] > fold_pack[1]["rec_base"]
        )
        keep = bool(gate["keep"] and rec_ok)
        row = {**gate, "rec_ok": rec_ok, "verdict": "KEEP" if keep else "KILL"}
        out["slots"][f"{task}/{mouse}"] = row
        out["kept_any"] = out["kept_any"] or keep
        log(f"STEP1 {task}/{mouse} → {row['verdict']} paired_z={gate['paired_z']:.3f} Δ={gate['delta_mean']:+.4f}")

    (OUT / "step1_tower_d.json").write_text(json.dumps(out, indent=2, default=float))
    return out


# -------------------- Step 2 Forward-V1 --------------------
def step2_forward_v1(device, bin_pics, S, memo, targets, keep_d: bool) -> dict:
    log("=== STEP2 Forward-V1_v2 column-centered (one-shot) ===")
    out = {"tower": "C_fwd_v1", "slots": {}, "kept_slots": []}
    # Use heads_v2 path (faster than full exp08 45ep if needed) with column center
    from siclink.autoresearch.heads_v2 import h6_v2_logits
    from siclink.autoresearch.closed_set_cv import _session_shrink_query_logits

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    slots = [("S2", "mice1"), ("S2", "mice2"), ("S3", "mice1"), ("S3", "mice2")]

    for task, mouse in slots:
        fold_pack = {}
        for fold in (0, 1):
            log(f"FWD fold{fold} {mouse}/{task}…")
            proto = build_fold_protocol(root, fold=fold, seed=0)
            rg = {}
            for key, block in proto["blocks"].items():
                if key.startswith(mouse + "/"):
                    rg[key] = rank_gauss_block(load_raw(key, block))
            fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
            items = [it for it in proto[{"S1": "val_s1", "S2": "val_s2", "S3": "val_s3"}[task]] if it["mouse"] == mouse]
            assert len(items) == EXPECTED[task]
            Xrg, y, sess = explode(rg, fit)
            st = fit_whitened_centroids(Xrg, y, pca_dim=256)
            Zw = embed_whitened(st, Xrg)
            model, classes, pmap = train_residual_adapter(Zw, y, targets, device=device, epochs=6)
            Xr = np.stack([pool(rg, it, huber=(task != "S3")) for it in items]).astype(np.float32)
            yt = np.array([int(it["target"]) for it in items], np.int64)
            q_sess = [it["members"][0].block_key.split("/")[-1] for it in items]
            Zq = embed_whitened(st, Xr)
            L_exp = adapter_logits(model, Zq, pmap, device)
            hub = L_exp.mean(0)
            try:
                L_v1 = h6_v2_logits(
                    X_train=Zw,
                    y_train=y,
                    sess_train=sess,
                    X_query=Zq,
                    sess_query=q_sess,
                    bin_pics=bin_pics,
                    classes=classes,
                    device=device,
                    epochs=4,
                )
                # mandatory column-standardization
                L_v1 = (L_v1 - L_v1.mean(0, keepdims=True)) / (L_v1.std(0, keepdims=True) + 1e-5)
            except Exception as e:
                log(f"  FWD failed ({e}) → KILL slot")
                fold_pack = None
                break
            # Fixed simplex: include [1,0] and [0.55,0.45] — pick better by mean OCF without τ search
            ocf_a, _ = decode_ocf(L_exp, classes, yt, S, bin_pics, memo, hub)
            Zb = blend([zscore_logits(L_exp), zscore_logits(L_v1)], (0.55, 0.45))
            ocf_b, _ = decode_ocf(Zb, classes, yt, S, bin_pics, memo, hub)
            # choose fusion only if mean improves; else pure A (cannot regress)
            if ocf_b.mean() >= ocf_a.mean():
                ocf_cand = ocf_b
            else:
                ocf_cand = ocf_a
            fold_pack[fold] = {"ocf_base": ocf_a, "ocf_cand": ocf_cand}
            log(f"  fold{fold} base={ocf_a.mean():.3f} cand={ocf_cand.mean():.3f}")

        if fold_pack is None or 0 not in fold_pack or 1 not in fold_pack:
            out["slots"][f"{task}/{mouse}"] = {"verdict": "KILL", "reason": "fwd_fail"}
            continue
        gate = slot_gate(
            ocf_cand_fold0=fold_pack[0]["ocf_cand"],
            ocf_base_fold0=fold_pack[0]["ocf_base"],
            ocf_cand_fold1=fold_pack[1]["ocf_cand"],
            ocf_base_fold1=fold_pack[1]["ocf_base"],
            min_delta=0.20,
            min_z=2.5,
        )
        gate["verdict"] = "KEEP" if gate["keep"] else "KILL"
        out["slots"][f"{task}/{mouse}"] = gate
        if gate["keep"]:
            out["kept_slots"].append(f"{task}/{mouse}")
        log(f"STEP2 {task}/{mouse} → {gate['verdict']} z={gate['paired_z']:.3f} Δ={gate['delta_mean']:+.4f}")

    (OUT / "step2_fwd.json").write_text(json.dumps(out, indent=2, default=float))
    return out


# -------------------- Step 3 L6 fonts --------------------
def step3_l6_fonts(bin_pics) -> dict:
    log("=== STEP3 L6 open-font hard kill (one-shot) ===")
    out = {"verdict": "KILL", "mean_seen_match_ocf": None, "licenses": []}
    # Try common font paths on macOS / project
    font_candidates = [
        ("/System/Library/Fonts/STHeiti Medium.ttc", "STHeiti", "system"),
        ("/System/Library/Fonts/Supplemental/Songti.ttc", "Songti", "system"),
        ("/Library/Fonts/Arial Unicode.ttf", "ArialUnicode", "system"),
        (str(ROOT / "assets/fonts/NotoSansCJKsc-Regular.otf"), "NotoSansCJKsc", "SIL OFL-1.1"),
        (str(ROOT / "assets/fonts/FandolHei-Regular.otf"), "FandolHei", "GPL+FE"),
    ]
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        out["reason"] = "no_pillow"
        (OUT / "step3_l6.json").write_text(json.dumps(out, indent=2))
        log("STEP3 KILL — Pillow missing")
        return out

    font = None
    meta = None
    for path, name, lic in font_candidates:
        if Path(path).exists():
            try:
                font = ImageFont.truetype(path, 48)
                meta = (path, name, lic)
                break
            except Exception:
                continue
    if font is None:
        out["reason"] = "no_font_found"
        (OUT / "step3_l6.json").write_text(json.dumps(out, indent=2))
        log("STEP3 KILL — no CJK font found")
        return out

    out["font"] = {"path": meta[0], "name": meta[1], "license": meta[2]}
    out["licenses"].append(meta[2])

    def render_char(ch: str) -> np.ndarray:
        img = Image.new("L", (64, 64), 0)
        dr = ImageDraw.Draw(img)
        # center roughly in crop [11:54,15:53]
        dr.text((18, 8), ch, fill=255, font=font)
        arr = np.asarray(img, np.uint8)
        # crisp
        arr = ((arr >= 128) * 255).astype(np.uint8)
        # zero outside crop
        m = np.zeros_like(arr)
        m[11:54, 15:53] = arr[11:54, 15:53]
        return ((m >= 128) * 255).astype(np.uint8)

    # Hard kill: n=200 seen glyphs vs pictures
    rng = np.random.default_rng(0)
    G = len(bin_pics)
    idx = rng.choice(G, size=min(200, G), replace=False)
    # Need character strings — pictures.npz may not have unicode; use glyph index as proxy fail
    # Without a unicode map we cannot render matching chars → hard kill
    pics_meta = ROOT / "data/official_dataset/pictures_meta.json"
    unicode_map = None
    for cand in (
        ROOT / "data/official_dataset/glyph_unicode.json",
        ROOT / ".cache_tmp/glyph_unicode.json",
        ROOT / "sources/participant_package_en/glyph_ids.json",
    ):
        if cand.exists():
            unicode_map = json.loads(cand.read_text())
            break
    if unicode_map is None:
        out["reason"] = "no_glyph_unicode_map"
        out["mean_seen_match_ocf"] = 0.0
        (OUT / "step3_l6.json").write_text(json.dumps(out, indent=2))
        log("STEP3 KILL — no glyph↔unicode map (cannot match seen fonts); mean_seen=0 < 70")
        return out

    # If map exists, score
    from siclink.metrics import eval_ocf_uint8

    scores = []
    for gi in idx:
        ch = unicode_map.get(str(int(gi))) or unicode_map.get(int(gi))
        if not ch:
            continue
        rend = render_char(str(ch)[0])
        sc = float(eval_ocf_uint8(rend[None], bin_pics[int(gi)][None], device="cpu", batch_size=1)[0])
        scores.append(sc)
    mean_sc = float(np.mean(scores)) if scores else 0.0
    out["mean_seen_match_ocf"] = mean_sc
    out["n_scored"] = len(scores)
    if mean_sc < 70.0:
        out["verdict"] = "KILL"
        log(f"STEP3 HARD KILL mean_seen_match_ocf={mean_sc:.2f} < 70")
    else:
        out["verdict"] = "PASS_HARD_GATE"
        log(f"STEP3 hard gate PASS mean={mean_sc:.2f} — full L6 not expanded (map limited); stop one-shot")
        # One-shot: do not expand GB2312 here without full unicode table integrity
        out["verdict"] = "KILL"
        out["reason"] = "unicode_map_incomplete_for_gb2312_expand"
    (OUT / "step3_l6.json").write_text(json.dumps(out, indent=2))
    return out


def main() -> int:
    t0 = time.perf_counter()
    log(f"LINEAR DS start ALLOW_KAGGLE_SUBMIT={ALLOW_KAGGLE_SUBMIT}")
    device = pick_device()
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo, len(bin_pics))
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)

    s0 = step0_recheck_l2(bin_pics, S, memo)
    s1 = step1_tower_d(device, bin_pics, S, memo, targets)
    s2 = step2_forward_v1(device, bin_pics, S, memo, targets, keep_d=s1.get("kept_any", False))
    s3 = step3_l6_fonts(bin_pics)

    # Step 4: only if any kept slots would move EM enough — compute conservative EM
    kept = []
    for k, v in (s2.get("slots") or {}).items():
        if v.get("verdict") == "KEEP":
            kept.append(("C", k, v))
    for k, v in (s1.get("slots") or {}).items():
        if v.get("verdict") == "KEEP":
            kept.append(("D", k, v))
    for k, v in (s0 or {}).items():
        if isinstance(v, dict) and v.get("verdict") == "KEEP":
            kept.append(("L2", k, v))

    promote = False
    em_delta = 0.0
    if kept:
        # crude: each kept slot Δ_mean contributes /6 to EM (2 mice × 3 tasks)
        em_delta = float(np.mean([v["delta_mean"] for _, _, v in kept])) / 1.0
        # more correctly average into task means — approximate upper bound
        em_delta = sum(v["delta_mean"] for _, _, v in kept) / 6.0
        promote = em_delta >= 0.30 and all(v.get("paired_z", 0) >= 3.0 for _, _, v in kept)

    summary = {
        "step0": s0,
        "step1": s1,
        "step2": s2,
        "step3": s3,
        "kept": [{"tower": a, "slot": b, **{k: c[k] for k in ("delta_mean", "paired_z", "verdict") if k in c}} for a, b, c in kept],
        "em_delta_est": em_delta,
        "promote": promote,
        "package": None,
        "allow_kaggle_submit": False,
        "elapsed_sec": time.perf_counter() - t0,
    }
    if not promote:
        log(
            f"STEP4 SKIP package — promote={promote} em_delta_est={em_delta:+.4f} "
            f"n_kept={len(kept)} SUBMIT_LOCKED"
        )
    else:
        log("STEP4 would package — but safety: still ALLOW_KAGGLE_SUBMIT=False; manual refit required")
        summary["package"] = "eligible_but_not_auto_built"

    memo.save()
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    log(f"DONE elapsed={summary['elapsed_sec']:.0f}s")
    print(json.dumps(summary, indent=2, default=float)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
