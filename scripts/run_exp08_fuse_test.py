#!/usr/bin/env python3
"""exp08 fused test packages: column-centered FWD ⊕ full-bank exp03 ⊕ S3 R_in=4.

CV and test share the same math. ALLOW_KAGGLE_SUBMIT=False. Dual IND/TD packages
must SHA≠exp07 and clear 18/18.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sources/participant_package_en"))

from siclink.exp03_model import adapter_logits, soft_clip_np, train_residual_adapter
from siclink.exp08.fast_train import (
    T_BINS,
    apply_whiten,
    build_prototypes_for_fold,
    encode_bank,
    extract_cube40,
    train_fast_v2,
)
from siclink.exp08.fuse import (
    apply_dpca,
    col_center_l2,
    dpca_project,
    fit_fwd_hub,
    logits_fwd_centered,
)
from siclink.exp08.forward_v1_v2 import ForwardV1V2, build_glyph13
from siclink.exp08.session_rg import rank_gauss_apply, rank_gauss_block_own
from siclink.features import iter_blocks
from siclink.ocf_approx import mbr_select
from siclink.ocf_bank import csls_debias, row_zscore
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root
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

OUT = ROOT / "runs/exp08_fwd_fuse"
HYBRID = ROOT / ".cache_tmp/hybrid_exact_ocf_2748.npz"
EXP03_CACHE = ROOT / ".cache_tmp/test_exp03_logits_2748.npz"
FEAT = ROOT / ".cache_tmp/exp06_raw_feats"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
N_EPOCHS = 45
N_SEEDS = 3
EXP07_SHA = "53f1d2455836b65a7dcad34586f0dd26291bd326e0e53f16db5d61904cbc2532"
CROP = (slice(11, 54), slice(15, 53))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def alpha_eb(sig_d2=1.0, sig_n2=4.0, R_in=4) -> float:
    return float(sig_d2 / (sig_d2 + sig_n2 / max(R_in, 1)))


def stable_sinkhorn(Zi, eps, n_iter=40):
    Z = Zi.astype(np.float64) / max(eps, 1e-4)
    Z -= Z.max(axis=1, keepdims=True)
    P = np.exp(Z)
    P *= min(P.shape) / max(P.sum(), 1e-12)
    for _ in range(n_iter):
        P /= P.sum(1, keepdims=True).clip(1e-12)
        P /= P.sum(0, keepdims=True).clip(1e-12)
    return P.astype(np.float32)


def ocf_ids(S, pred, y):
    return float(S[np.asarray(pred, np.int64), np.asarray(y, np.int64)].mean())


def load_raw(key, block, *, split: str | None = None, task: str | None = None):
    """Cache key must include split+task — train/test share session names."""
    FEAT.mkdir(parents=True, exist_ok=True)
    split = split or getattr(block, "split", None) or "train"
    task = task or getattr(block, "task", None) or "na"
    safe = f"{split}__{task}__{key.replace('/', '__')}"
    p = FEAT / f"{safe}.npz"
    if p.exists():
        return np.load(p)["X"].astype(np.float32)
    X = multiscale_v2_features(block)
    np.savez_compressed(p, X=X)
    return X.astype(np.float32)


def blend_views(Ls, w=(0.45, 0.35, 0.20)):
    from siclink.ocf_approx import zscore_logits

    zs = [zscore_logits(L) for L in Ls]
    ww = np.asarray(w, np.float32)
    ww = ww / ww.sum()
    out = np.zeros_like(zs[0])
    for a, z in zip(ww, zs):
        out += a * z
    return out


def query_whitened(foldp, mouse, items, proto, held):
    U = proto["U"]
    train_sess = proto["train_sess"]
    sess_cube = {}
    for block in foldp["blocks"].values():
        if block.mouse != mouse or block.targets is None:
            continue
        sess_cube[block.session] = extract_cube40(block)
    for block in foldp["blocks"].values():
        if block.mouse == mouse and block.session == held and block.session not in sess_cube:
            sess_cube[block.session] = extract_cube40(block)
    whit_cube = {}
    grand_h = np.mean([proto["whiteners"][s]["grand"] for s in train_sess], 0)
    W_h = np.mean([proto["whiteners"][s]["W"] for s in train_sess], 0)
    for s, cube in sess_cube.items():
        flat = cube.reshape(len(cube), -1)
        if s == held or s not in proto["rg_fits"]:
            rg = rank_gauss_block_own(flat).reshape(len(cube), U, T_BINS)
            whit_cube[s] = apply_whiten(rg, grand_h, W_h)
        else:
            rg = rank_gauss_apply(flat, proto["rg_fits"][s]).reshape(len(cube), U, T_BINS)
            w = proto["whiteners"][s]
            whit_cube[s] = apply_whiten(rg, w["grand"], w["W"])
    Q, yt, sess_list = [], [], []
    for it in items:
        vecs = [whit_cube[m.session][m.sample_index] for m in it["members"]]
        Q.append(np.stack(vecs).mean(0))
        yt.append(int(it["target"]))
        sess_list.append(it.get("session") or it["members"][0].session)
    return np.stack(Q).astype(np.float32), np.asarray(yt, np.int64), np.array(sess_list)


def logits_insess(Q, P_sess, sess_list, train_sess, R_in: int):
    a = alpha_eb(R_in=R_in)
    P_all = P_sess.mean(1)
    C = P_sess.shape[0]
    Z = np.zeros((len(Q), C), np.float32)
    sess_to_i = {s: i for i, s in enumerate(train_sess)}
    for i, s in enumerate(sess_list):
        if s in sess_to_i:
            proto = a * P_sess[:, sess_to_i[s]] + (1 - a) * P_all
        else:
            proto = P_all
        q = col_center_l2(Q[i : i + 1])
        p = col_center_l2(proto)
        Z[i] = (q @ p.T)[0]
    return Z, a


def load_exp03_oof(fold, mouse, key, seen):
    path = ROOT / f".cache_tmp/exp03_oof_cache/fold{fold}__{mouse}__{key}.npz"
    z = np.load(path)
    classes = z["classes"].astype(np.int64)
    assert np.array_equal(classes, seen), path
    return z["Z_exp03"].astype(np.float32)


# ---------------------------------------------------------------------------
# Phase 1: CV retune with centered FWD
# ---------------------------------------------------------------------------

def train_cv_fwd(foldp, mouse, fold, g13, device):
    train_sess = sorted(foldp["train_sessions"])
    held = foldp["heldout_session"]
    seen = np.array(sorted({int(it["target"]) for it in foldp["val_s2"] if it["mouse"] == mouse}), np.int64)
    proto = build_prototypes_for_fold(foldp, mouse, seen, train_sess, use_train_fit=True)
    X = torch.from_numpy(g13[seen]).to(device)
    P_sess = torch.from_numpy(proto["P_sess"]).to(device)
    P_all_n = torch.from_numpy(col_center_l2(proto["P_all"])).to(device)  # centered bank for NCE
    # still train against raw P_sess; NCE uses centered norm bank
    P_all_raw_n = torch.from_numpy(proto["P_all_norm"]).to(device)
    model, losses, meta = train_fast_v2(
        X, P_sess, P_all_raw_n,
        n_units=proto["U"], n_sess=proto["n_sess"],
        n_epochs=N_EPOCHS, bs=64, device=device, log_every=15,
        seed=fold * 17 + hash(mouse) % 97,
    )
    Yhat = encode_bank(model, X)
    proto["Yhat"] = Yhat
    proto["held"] = held
    proto["losses"] = losses
    proto["speed"] = meta
    del X, P_sess, P_all_n, P_all_raw_n, model
    if device.type == "mps":
        torch.mps.empty_cache()
    return proto, seen


def score_parts(foldp, mouse, proto, seen, key, R_in=3):
    held = proto["held"]
    items = [it for it in foldp[{"S1": "val_s1", "S2": "val_s2", "S3": "val_s3"}[key]] if it["mouse"] == mouse]
    Q, yt, sess = query_whitened(foldp, mouse, items, proto, held)
    stab = proto["stability"] if key == "S2" else None
    hub = fit_fwd_hub(Q[:: max(1, len(Q) // 500)], proto["Yhat"], stability=stab)
    Z_fwd = logits_fwd_centered(Q, proto["Yhat"], stability=stab, hub_means=hub, beta=0.25)
    Z_e03 = load_exp03_oof(foldp.get("_fold", 0), mouse, key, seen)
    parts = [Z_e03, Z_fwd]
    if key == "S3":
        Z_ins, a = logits_insess(Q, proto["P_sess"], sess, proto["train_sess"], R_in=R_in)
        parts.append(Z_ins)
    else:
        a = None
    return {"parts": parts, "yt": yt, "sess": sess, "hub_fwd": hub, "alpha": a, "Q": Q}


def decode_ind(parts, w, S, seen, yt, *, beta=0.25, tau=0.5):
    w = np.asarray(w, np.float32)
    w = w / w.sum()
    Z = sum(wi * row_zscore(p) for wi, p in zip(w, parts))
    hub = parts[0].mean(0)
    Zi = row_zscore(csls_debias(Z, beta=beta, hub_means=hub))
    pred = mbr_select(Zi, S, gallery_ids=seen, tau=tau, top_m=32)
    return {"ocf_mbr": ocf_ids(S, pred, yt), "w": w.tolist(), "beta": beta, "tau": tau,
            "pred": pred, "n_unique": int(len(np.unique(pred)))}


def decode_td(parts, w, S, seen, yt, sess, *, eps=0.08):
    w = np.asarray(w, np.float32)
    w = w / w.sum()
    Z = sum(wi * row_zscore(p) for wi, p in zip(w, parts))
    Zi = row_zscore(Z)
    N, C = Zi.shape
    preds = np.zeros(N, np.int64)
    by = defaultdict(list)
    for i, s in enumerate(sess):
        by[s].append(i)
    if N == C and len(by) == 1:
        Post = stable_sinkhorn(Zi, eps=eps)
        preds = mbr_select(np.log(Post.clip(1e-12)), S, gallery_ids=seen, tau=1.0, top_m=32)
        shape = f"{C}x{C}"
    else:
        for s, idxs in by.items():
            idxs = np.asarray(idxs, np.int64)
            if len(idxs) == C:
                Post = stable_sinkhorn(Zi[idxs], eps=eps)
                preds[idxs] = mbr_select(np.log(Post.clip(1e-12)), S, gallery_ids=seen, tau=1.0, top_m=32)
            else:
                preds[idxs] = mbr_select(Zi[idxs], S, gallery_ids=seen, tau=1.0, top_m=32)
        shape = f"{len(by)}x[{C}x{C}]"
    return {"ocf_mbr": ocf_ids(S, preds, yt), "w": w.tolist(), "eps": eps, "shape": shape,
            "pred": preds, "n_unique": int(len(np.unique(preds)))}


def cross_fold_tune_slot(slot_src, slot_tgt, S, seen_src, seen_tgt, key):
    """Tune on src, apply to tgt. Grid includes w_exp03=1.0."""
    ps = [p.astype(np.float32) for p in slot_src["parts"]]
    pt = [p.astype(np.float32) for p in slot_tgt["parts"]]
    n = len(ps)
    best_w, best_beta, best_tau, best_ocf = None, 0.25, 0.5, -1.0
    tau0 = 0.75 if key == "S1" else 0.5
    # weight grids: include pure exp03
    if n == 3:
        candidates = []
        for we in (1.0, 0.85, 0.70, 0.55, 0.45):
            for wf in (0.0, 0.10, 0.20, 0.30, 0.35):
                wi = 1.0 - we - wf
                if wi < -1e-6 or wi > 0.35:
                    continue
                if wi < 0:
                    continue
                candidates.append(np.array([we, wf, wi], np.float32))
    else:
        candidates = []
        for we in (1.0, 0.90, 0.80, 0.70, 0.65, 0.55, 0.45):
            wf = 1.0 - we
            if wf < -1e-6:
                continue
            candidates.append(np.array([we, wf], np.float32))
    for w in candidates:
        for beta in (0.0, 0.25, 0.5):
            for tau in (tau0, 0.5, 0.75, 1.0) if key == "S1" else (0.5, 0.75, 1.0):
                sc = decode_ind(ps, w, S, seen_src, slot_src["yt"], beta=beta, tau=tau)["ocf_mbr"]
                if sc > best_ocf:
                    best_ocf, best_w, best_beta, best_tau = sc, w, beta, tau
    applied = decode_ind(pt, best_w, S, seen_tgt, slot_tgt["yt"], beta=best_beta, tau=best_tau)
    td = decode_td(pt, best_w, S, seen_tgt, slot_tgt["yt"], slot_tgt["sess"])
    return {
        "w": best_w.tolist(),
        "beta": best_beta,
        "tau": best_tau,
        "tune_ocf": best_ocf,
        "ind": applied,
        "td": td,
    }


def phase_cv(data, S, g13, device):
    print("\n=== Phase 1: centered FWD CV + per-slot simplex ===", flush=True)
    slots = {}
    for fold in (0, 1):
        foldp = build_fold_protocol(data, fold=fold, seed=0)
        foldp["_fold"] = fold
        for mouse in ("mice1", "mice2"):
            print(f"\n--- train {mouse} fold{fold} ---", flush=True)
            proto, seen = train_cv_fwd(foldp, mouse, fold, g13, device)
            sc = {}
            for key in ("S1", "S2", "S3"):
                sc[key] = score_parts(foldp, mouse, proto, seen, key, R_in=3)
                # standalone FWD uniqueness on S2
                if key == "S2":
                    Zf = sc[key]["parts"][1]
                    pred = seen[Zf.argmax(1)]
                    nu = len(np.unique(pred))
                    print(f"  FWD-only S2 unique={nu} (need >=600)", flush=True)
                    assert nu >= 600, f"FWD hub collapse unique={nu}"
            slots[(fold, mouse)] = {"proto_meta": {"U": proto["U"], "speed": proto["speed"]},
                                    "seen": seen, "tasks": sc}
            em = float(np.mean([
                decode_ind(sc[k]["parts"], [0.7, 0.3] if k != "S3" else [0.5, 0.3, 0.2],
                           S, seen, sc[k]["yt"],
                           tau=0.75 if k == "S1" else 0.5)["ocf_mbr"]
                for k in ("S1", "S2", "S3")
            ]))
            print(f"  rough EM={em:.3f}", flush=True)

    calibrated = {}
    table = {}
    for mouse in ("mice1", "mice2"):
        calibrated[mouse] = {}
        for key in ("S1", "S2", "S3"):
            # tune fold1 → score fold0; tune fold0 → score fold1
            t10 = cross_fold_tune_slot(
                slots[(1, mouse)]["tasks"][key], slots[(0, mouse)]["tasks"][key],
                S, slots[(1, mouse)]["seen"], slots[(0, mouse)]["seen"], key,
            )
            t01 = cross_fold_tune_slot(
                slots[(0, mouse)]["tasks"][key], slots[(1, mouse)]["tasks"][key],
                S, slots[(0, mouse)]["seen"], slots[(1, mouse)]["seen"], key,
            )
            calibrated[mouse][key] = {
                "w": t10["w"],  # use fold1-tuned for production (also store mean)
                "w_alt": t01["w"],
                "beta": t10["beta"],
                "tau": t10["tau"],
                "fold0_ind": t10["ind"]["ocf_mbr"],
                "fold0_td": t10["td"]["ocf_mbr"],
                "fold1_ind": t01["ind"]["ocf_mbr"],
                "fold1_td": t01["td"]["ocf_mbr"],
                "em_ind": float((t10["ind"]["ocf_mbr"] + t01["ind"]["ocf_mbr"]) / 2),
                "em_td": float((t10["td"]["ocf_mbr"] + t01["td"]["ocf_mbr"]) / 2),
            }
            # average weights across directions for production
            w_prod = 0.5 * (np.asarray(t10["w"]) + np.asarray(t01["w"]))
            w_prod = w_prod / w_prod.sum()
            calibrated[mouse][key]["w"] = w_prod.tolist()
            calibrated[mouse][key]["beta"] = float(0.5 * (t10["beta"] + t01["beta"]))
            calibrated[mouse][key]["tau"] = float(0.5 * (t10["tau"] + t01["tau"]))
            table[f"{mouse}/{key}"] = calibrated[mouse][key]
            print(
                f"  {mouse}/{key}: w={w_prod.tolist()} β={calibrated[mouse][key]['beta']:.2f} "
                f"τ={calibrated[mouse][key]['tau']:.2f} "
                f"IND={calibrated[mouse][key]['em_ind']:.3f} TD={calibrated[mouse][key]['em_td']:.3f}",
                flush=True,
            )
    em_ind = float(np.mean([calibrated[m][k]["em_ind"] for m in ("mice1", "mice2") for k in ("S1", "S2", "S3")]))
    em_td = float(np.mean([calibrated[m][k]["em_td"] for m in ("mice1", "mice2") for k in ("S1", "S2", "S3")]))
    # equal-mean over tasks then mice
    em_ind_eq = float(np.mean([
        np.mean([calibrated[m][k]["em_ind"] for k in ("S1", "S2", "S3")])
        for m in ("mice1", "mice2")
    ]))
    em_td_eq = float(np.mean([
        np.mean([calibrated[m][k]["em_td"] for k in ("S1", "S2", "S3")])
        for m in ("mice1", "mice2")
    ]))
    print(f"\n=== CV TABLE (per-slot calibrated) IND_EM={em_ind_eq:.3f} TD_EM={em_td_eq:.3f} ===", flush=True)
    (OUT / "cv_slot_calibrated.json").write_text(json.dumps({
        "calibrated": calibrated, "em_ind_eq": em_ind_eq, "em_td_eq": em_td_eq, "table": table,
    }, indent=2), encoding="utf-8")
    return calibrated, em_ind_eq, em_td_eq


# ---------------------------------------------------------------------------
# Phase 2: full-bank exp03
# ---------------------------------------------------------------------------

def fit_full_bank_exp03(data, bin_pics, device):
    print("\n=== Phase 2: full-bank exp03 (87,936 → 30,200) ===", flush=True)
    if EXP03_CACHE.exists():
        print(f"  cache hit {EXP03_CACHE}", flush=True)
        return dict(np.load(EXP03_CACHE, allow_pickle=True))

    t0 = time.perf_counter()
    targets_emb, _ = contour_pca_targets(bin_pics, d=384, device=device)
    # fold0 blocks include all train sessions with labels
    fold0 = build_fold_protocol(data, fold=0, seed=0)
    gallery = np.arange(2748, dtype=np.int64)
    store = {"classes": gallery}

    for mouse in ("mice1", "mice2"):
        Xs_rg, Xs_cz, ys = [], [], []
        for key, block in fold0["blocks"].items():
            if block.mouse != mouse or block.targets is None:
                continue
            raw = load_raw(key, block, split="train", task="labeled")
            Xs_rg.append(rank_gauss_block(raw))
            mu, sd = raw.mean(0), raw.std(0)
            sd = np.where(sd < 1e-6, 1.0, sd)
            Xs_cz.append(soft_clip_np((raw - mu) / sd))
            ys.append(block.targets.astype(np.int64))
            print(f"  train {key} {raw.shape}", flush=True)
        Xrg = np.concatenate(Xs_rg, 0).astype(np.float32)
        Xcz = np.concatenate(Xs_cz, 0).astype(np.float32)
        y = np.concatenate(ys, 0)
        assert len(np.unique(y)) == 2748
        st = fit_whitened_centroids(Xrg, y, pca_dim=256)
        st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)
        Zw = embed_whitened(st, Xrg)
        Zw, P_dpca = dpca_project(Zw, y, k=4)
        Zw_cz = apply_dpca(embed_whitened(st_cz, Xcz), P_dpca)
        model_rg, classes, proto_rg = train_residual_adapter(
            Zw, y, targets_emb, device=device, epochs=16
        )
        model_cz, _, proto_cz = train_residual_adapter(
            Zw_cz, y, targets_emb, device=device, epochs=10
        )
        hub = adapter_logits(model_rg, Zw[:: max(1, len(Zw) // 3000)], proto_rg, device).mean(0)
        store[f"hub/{mouse}"] = hub.astype(np.float32)
        print(f"  {mouse} fit done classes={len(classes)}", flush=True)

        # predict all test blocks
        for task in ("task1", "task2", "task3"):
            for block in iter_blocks(data, split="test", task=task):
                if block.mouse != mouse:
                    continue
                raw = load_raw(
                    f"{mouse}/{block.session}", block, split="test", task=task
                )
                feats = rank_gauss_block(raw)
                feats_cz = soft_clip_np(
                    (raw - raw.mean(0)) / np.where(raw.std(0) < 1e-6, 1.0, raw.std(0))
                )
                Zw_q = apply_dpca(embed_whitened(st, feats), P_dpca)
                Zw_cz_q = apply_dpca(embed_whitened(st_cz, feats_cz), P_dpca)
                Lrg = adapter_logits(model_rg, Zw_q, proto_rg, device)
                Lcz = adapter_logits(model_cz, Zw_cz_q, proto_cz, device)
                Llda = Zw_q @ st["centroids_n"].T
                Z = blend_views([Lrg, Lcz, Llda], (0.45, 0.35, 0.20))
                key = f"{task}/{mouse}/{block.session}"
                assert Z.shape[1] == 2748, (key, Z.shape)
                assert Z.shape[0] == len(block), (key, Z.shape, len(block))
                store[key] = Z.astype(np.float16)
                print(f"  exp03 {key} {Z.shape}", flush=True)

        # free models
        del model_rg, model_cz
        if device.type == "mps":
            torch.mps.empty_cache()

    np.savez_compressed(EXP03_CACHE, **store)
    print(f"  cached → {EXP03_CACHE} in {time.perf_counter()-t0:.1f}s", flush=True)
    return store


# ---------------------------------------------------------------------------
# Phase 3: full-bank FWD + S3 + fuse + pack
# ---------------------------------------------------------------------------

def train_full_bank_fwd(data, g13, device):
    print("\n=== Phase 3a: full-bank FWD-v2 (3 seeds) ===", flush=True)
    fold0 = build_fold_protocol(data, fold=0, seed=0)
    all_sess = sorted({b.session for b in fold0["blocks"].values() if b.targets is not None})
    assert len(all_sess) == 4, all_sess
    gallery = np.arange(2748, dtype=np.int64)
    X_all = torch.from_numpy(g13[gallery]).to(device)
    out = {}
    for mouse in ("mice1", "mice2"):
        proto = build_prototypes_for_fold(fold0, mouse, gallery, all_sess, use_train_fit=False)
        P_sess = torch.from_numpy(proto["P_sess"]).to(device)
        P_all_n = torch.from_numpy(proto["P_all_norm"]).to(device)
        bags = []
        for seed in range(N_SEEDS):
            model, losses, meta = train_fast_v2(
                X_all, P_sess, P_all_n,
                n_units=proto["U"], n_sess=4,
                n_epochs=N_EPOCHS, bs=128, device=device, log_every=15,
                seed=100 + seed,
            )
            bags.append(encode_bank(model, X_all))
            print(f"  {mouse} seed={seed} loss={losses[-1]:.4f} {meta}", flush=True)
            del model
            if device.type == "mps":
                torch.mps.empty_cache()
        Yhat = np.mean(bags, 0).astype(np.float32)
        out[mouse] = {"proto": proto, "Yhat": Yhat}
        # persist bank for resume
        np.savez_compressed(
            ROOT / f".cache_tmp/exp08_fwd_fullbank_{mouse}.npz",
            Yhat=Yhat,
            P_all=proto["P_all"],
            P_sess=proto["P_sess"],
            stability=proto["stability"],
            train_sess=np.array(proto["train_sess"]),
            U=np.array([proto["U"]]),
        )
        del P_sess, P_all_n
        if device.type == "mps":
            torch.mps.empty_cache()
    del X_all
    return out, all_sess, gallery


def load_full_bank_fwd(data, device):
    """Resume FWD banks from disk; rebuild RG/whiteners for query path."""
    fold0 = build_fold_protocol(data, fold=0, seed=0)
    all_sess = sorted({b.session for b in fold0["blocks"].values() if b.targets is not None})
    gallery = np.arange(2748, dtype=np.int64)
    out = {}
    for mouse in ("mice1", "mice2"):
        path = ROOT / f".cache_tmp/exp08_fwd_fullbank_{mouse}.npz"
        if not path.exists():
            return None
        z = np.load(path, allow_pickle=True)
        proto = build_prototypes_for_fold(fold0, mouse, gallery, all_sess, use_train_fit=False)
        # overwrite banks with trained Yhat / saved protos
        proto["P_all"] = z["P_all"].astype(np.float32)
        proto["P_sess"] = z["P_sess"].astype(np.float32)
        proto["stability"] = z["stability"].astype(np.float32)
        out[mouse] = {"proto": proto, "Yhat": z["Yhat"].astype(np.float32)}
        print(f"  loaded FWD bank {mouse} {out[mouse]['Yhat'].shape}", flush=True)
    return out, all_sess, gallery


def test_query_cube(block, proto):
    U = proto["U"]
    cube = extract_cube40(block)
    flat = cube.reshape(len(cube), -1)
    if block.session in proto["rg_fits"]:
        rg = rank_gauss_apply(flat, proto["rg_fits"][block.session]).reshape(len(cube), U, T_BINS)
        w = proto["whiteners"][block.session]
        return apply_whiten(rg, w["grand"], w["W"])
    rg = rank_gauss_block_own(flat).reshape(len(cube), U, T_BINS)
    grand = np.mean([proto["whiteners"][s]["grand"] for s in proto["train_sess"]], 0)
    W = np.mean([proto["whiteners"][s]["W"] for s in proto["train_sess"]], 0)
    return apply_whiten(rg, grand, W)


def fuse_and_pack(data, S, bin_pics, exp03, fwd, calibrated, gallery):
    print("\n=== Phase 3b: fuse + dual package ===", flush=True)
    # Prefer local SSD scratch — /Volumes/pics PNG writes stall for 30k files
    scratch_root = Path("/tmp/siclink_exp08_png")
    scratch = {tr: scratch_root / tr for tr in ("inductive", "transductive")}
    for p in scratch.values():
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)
        p.mkdir(parents=True)

    sample_ids = {"task1": [], "task2": [], "task3": []}
    preds = {tr: {t: [] for t in sample_ids} for tr in ("inductive", "transductive")}
    ids_by = {t: [] for t in sample_ids}
    unique_report = {}

    task_map = {"task1": "S1", "task2": "S2", "task3": "S3"}
    for task, key in task_map.items():
        for block in iter_blocks(data, split="test", task=task):
            mouse = block.mouse
            mp = fwd[mouse]
            proto = mp["proto"]
            Q = test_query_cube(block, proto)
            stab = proto["stability"] if key == "S2" else None
            hub = fit_fwd_hub(Q[:: max(1, len(Q) // 200)], mp["Yhat"], stability=stab)
            Z_fwd = logits_fwd_centered(Q, mp["Yhat"], stability=stab, hub_means=hub, beta=0.25)
            ekey = f"{task}/{mouse}/{block.session}"
            Z_e03 = exp03[ekey].astype(np.float32)
            parts = [Z_e03, Z_fwd]
            if key == "S3":
                # R_in=4 same-session prototypes
                sess_list = np.array([block.session] * len(Q))
                Z_ins, a = logits_insess(Q, proto["P_sess"], sess_list, proto["train_sess"], R_in=4)
                parts.append(Z_ins)
            cfg = calibrated[mouse][key]
            w = np.asarray(cfg["w"], np.float32)
            if len(w) != len(parts):
                # pad/truncate
                if len(parts) == 2:
                    w = w[:2]
                    w = w / w.sum()
                else:
                    if len(w) == 2:
                        w = np.array([w[0] * 0.85, w[1] * 0.85, 0.15], np.float32)
                    w = w / w.sum()
            # inductive
            Z = sum(wi * row_zscore(p) for wi, p in zip(w, parts))
            hub_e = Z_e03.mean(0)
            Zi = row_zscore(csls_debias(Z, beta=float(cfg["beta"]), hub_means=hub_e))
            pred_i = mbr_select(Zi, S, gallery_ids=gallery, tau=float(cfg["tau"]), top_m=32)
            # transductive
            if key == "S1":
                pred_t = pred_i
            else:
                N = len(Q)
                assert N == 2748, (task, mouse, block.session, N)
                Post = stable_sinkhorn(Zi, eps=0.08)
                pred_t = mbr_select(np.log(Post.clip(1e-12)), S, gallery_ids=gallery, tau=1.0, top_m=32)
            preds["inductive"][task].append(bin_pics[pred_i])
            preds["transductive"][task].append(bin_pics[pred_t])
            ids_by[task].extend([str(s) for s in block.sample_ids])
            ur_key = f"{task}/{mouse}/{block.session}"
            unique_report[ur_key] = {
                "ind_unique": int(len(np.unique(pred_i))),
                "td_unique": int(len(np.unique(pred_t))),
                "n": int(len(pred_i)),
            }
            print(
                f"  {ur_key}: IND unique={unique_report[ur_key]['ind_unique']} "
                f"TD unique={unique_report[ur_key]['td_unique']}",
                flush=True,
            )
            if key in ("S2", "S3"):
                assert unique_report[ur_key]["ind_unique"] >= 800, unique_report[ur_key]
                assert unique_report[ur_key]["td_unique"] >= 1800, unique_report[ur_key]

    for task in sample_ids:
        sample_ids[task] = ids_by[task]
        for tr in ("inductive", "transductive"):
            tdir = scratch[tr] / task
            tdir.mkdir(parents=True, exist_ok=True)
            images = np.concatenate(preds[tr][task], 0)
            for sid, img in zip(ids_by[task], images):
                canvas = np.zeros((64, 64), np.uint8)
                canvas[CROP] = ((img[CROP] >= 128) * 255).astype(np.uint8)
                Image.fromarray(canvas).convert("L").save(tdir / f"{sid}.png")

    # pack
    from src.submission import pack_submission

    adapter = ROOT / "sources/kaggle_submission_adapter/convert_to_kaggle.py"
    spec = importlib.util.spec_from_file_location("c2k_exp08f", adapter)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    packages = {}
    for tr in ("inductive", "transductive"):
        for junk in scratch[tr].rglob("._*"):
            junk.unlink(missing_ok=True)
        dest = ROOT / f"submissions/exp08_{tr}"
        dest.mkdir(parents=True, exist_ok=True)
        png_zip = dest / "submission.zip"
        if png_zip.exists():
            png_zip.unlink()
        pack_submission(scratch[tr], png_zip, sample_ids)
        tmp = ROOT / f".cache_tmp/exp08_{tr}_kaggle.zip"
        if tmp.exists():
            tmp.unlink()
        mod.convert(png_zip, tmp)
        shutil.copy2(tmp, dest / "kaggle_submission.zip")
        # spotcheck
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 6, figsize=(10, 3.5))
        with zipfile.ZipFile(png_zip) as zf:
            names = [n for n in zf.namelist() if n.endswith(".png") and "/._" not in n][:12]
            for ax, name in zip(axes.ravel(), names):
                ax.imshow(np.array(Image.open(zf.open(name))), cmap="gray")
                ax.set_title(Path(name).stem[:18], fontsize=6)
                ax.axis("off")
        fig.suptitle(f"exp08_{tr} fused spotcheck")
        fig.savefig(dest / "spotcheck_grid.png", dpi=120)
        fig.savefig(OUT / "exp08_spotcheck_grid.png", dpi=120)
        plt.close(fig)
        sha = sha256_file(dest / "kaggle_submission.zip")
        packages[tr] = {"dest": str(dest), "sha256": sha}
        print(f"  packed {tr} sha={sha[:16]}…", flush=True)

    return packages, unique_report, sample_ids


def verify_packages(packages):
    import subprocess
    from siclink.autoresearch.gates import run_gates_15_18

    results = {}
    sha_i = packages["inductive"]["sha256"]
    sha_t = packages["transductive"]["sha256"]
    assert sha_i != EXP07_SHA, f"inductive SHA still exp07 {sha_i}"
    assert sha_t != sha_i, "IND and TD SHA identical — tracks not segregated"
    assert not sha_i.startswith(EXP07_SHA[:16])
    print(f"SHA proof: IND={sha_i}\n           TD ={sha_t}\n           exp07={EXP07_SHA}", flush=True)

    for tr, meta in packages.items():
        dest = Path(meta["dest"])
        # README
        (dest / "README.md").write_text(
            f"# exp08_{tr}\n\n- git_sha: exp08-fuse-centered\n"
            f"- ALLOW_KAGGLE_SUBMIT: False\n- sha256: {meta['sha256']}\n"
            f"- fused: exp03 ⊕ col-centered FWD-v2 ⊕ S3 R_in=4\n\n"
            f"## Reproduce\n\n```bash\nexport ALLOW_KAGGLE_SUBMIT=False\n"
            f"python scripts/run_exp08_fuse_test.py\n"
            f"python scripts/verify_kaggle_package.py --dir submissions/exp08_{tr}\n```\n",
            encoding="utf-8",
        )
        r = subprocess.run(
            ["/Users/mz/.venvs/siclink-bci/bin/python",
             str(ROOT / "scripts/verify_kaggle_package.py"), "--dir", str(dest)],
            cwd=str(ROOT), capture_output=True, text=True,
        )
        (dest / "verification_01_14.txt").write_text(r.stdout + "\n" + r.stderr, encoding="utf-8")
        g = run_gates_15_18(dest)
        (dest / "gates_15_18.json").write_text(json.dumps(g, indent=2, default=str), encoding="utf-8")
        results[tr] = {"verify_rc": r.returncode, "gates": g, "sha256": meta["sha256"]}
        print(f"  {tr}: verify_rc={r.returncode} gates={g.get('all_pass')}", flush=True)
        assert r.returncode == 0, r.stdout[-500:]
        assert g.get("all_pass"), g
    return results


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-cv", action="store_true", help="reuse cv_slot_calibrated.json")
    ap.add_argument("--rebuild-exp03", action="store_true", help="delete and refit exp03 cache")
    ap.add_argument("--skip-fwd", action="store_true", help="reuse .cache_tmp/exp08_fwd_fullbank_*.npz")
    args = ap.parse_args()

    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"device={DEVICE} ALLOW={ALLOW_KAGGLE_SUBMIT} cloud=$0", flush=True)
    assert ALLOW_KAGGLE_SUBMIT is False

    data = resolve_official_root(cache_tmp=True)
    S = np.load(HYBRID)["S"].astype(np.float32)
    np.fill_diagonal(S, 100.0)
    fold0 = build_fold_protocol(data, fold=0, seed=0)
    bin_pics = binarize_glyphs(fold0["pictures"])
    g13_path = ROOT / ".cache_tmp/exp08_g13.npy"
    if g13_path.exists():
        g13 = np.load(g13_path)
    else:
        g13 = build_glyph13(bin_pics, DEVICE)
        np.save(g13_path, g13)

    cal_path = OUT / "cv_slot_calibrated.json"
    if args.skip_cv and cal_path.exists():
        cal = json.loads(cal_path.read_text())
        calibrated, em_ind, em_td = cal["calibrated"], cal["em_ind_eq"], cal["em_td_eq"]
        print(f"reused CV calibrated IND_EM={em_ind:.3f} TD_EM={em_td:.3f}", flush=True)
    else:
        calibrated, em_ind, em_td = phase_cv(data, S, g13, DEVICE)

    if args.rebuild_exp03 and EXP03_CACHE.exists():
        EXP03_CACHE.unlink()
        print("deleted stale exp03 cache", flush=True)
    exp03 = fit_full_bank_exp03(data, bin_pics, DEVICE)

    loaded = load_full_bank_fwd(data, DEVICE) if args.skip_fwd else None
    if loaded is not None:
        fwd, all_sess, gallery = loaded
    else:
        fwd, all_sess, gallery = train_full_bank_fwd(data, g13, DEVICE)

    packages, unique_report, _ = fuse_and_pack(
        data, S, bin_pics, exp03, fwd, calibrated, gallery
    )
    verify = verify_packages(packages)

    summary = {
        "allow_kaggle_submit": False,
        "cloud_usd_per_hr": 0,
        "em_ind_calibrated": em_ind,
        "em_td_calibrated": em_td,
        "calibrated": calibrated,
        "unique_report": unique_report,
        "packages": packages,
        "verify": {k: {"verify_rc": v["verify_rc"], "gates_all_pass": v["gates"].get("all_pass"),
                       "sha256": v["sha256"]} for k, v in verify.items()},
        "exp07_sha": EXP07_SHA,
        "elapsed_sec": time.perf_counter() - t0,
    }
    (OUT / "fuse_test_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("\n=== EXP08 FUSE TEST SUMMARY ===", flush=True)
    print(json.dumps({
        "elapsed_sec": summary["elapsed_sec"],
        "em_ind": em_ind, "em_td": em_td,
        "sha_ind": packages["inductive"]["sha256"][:20],
        "sha_td": packages["transductive"]["sha256"][:20],
        "exp07": EXP07_SHA[:20],
        "verify": summary["verify"],
        "allow_kaggle_submit": False,
    }, indent=2), flush=True)
    print("STOP for user review — ALLOW_KAGGLE_SUBMIT=False", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
