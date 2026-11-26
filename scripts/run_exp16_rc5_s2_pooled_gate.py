#!/usr/bin/env python3
"""exp16: 2-fold Val-S2 pooled paired-z gate for fuse_rc5_a{0.5,0.75}.

Concat mice within fold for z; also slot_gate across folds (concat all samples).
ALLOW_KAGGLE_SUBMIT=False. CPU. No packaging.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.update(MPLBACKEND="Agg", PYTHONUNBUFFERED="1", COPYFILE_DISABLE="1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from siclink.autoresearch.closed_set_cv import (
    CACHE,
    blend,
    explode,
    load_raw,
    pool,
    soft_mbr,
)
from siclink.exp03_model import adapter_logits, soft_clip_np, train_residual_adapter
from siclink.features import apply_vst, count_matrix, load_pictures, raised_cosine_basis
from siclink.ocf_bank import ExactPairOCFMemo, csls_debias, eval_ocf_closed_bank, row_zscore
from siclink.paired_gate import paired_sample_bootstrap_z, slot_gate
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root
from siclink.postprocess import binarize_glyphs
from siclink.validation import build_fold_protocol
from siclink.whitened_features import (
    contour_pca_targets,
    embed_whitened,
    fit_whitened_centroids,
    rank_gauss_block,
)

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "exp16_rc5_s2_pooled_gate"
FEAT = ROOT / ".cache_tmp" / "exp16_temporal_feats"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
W_3VIEW = (0.45, 0.35, 0.20)
BETA, TAU, TOP_M, EPOCHS, SEED = 0.25, 0.75, 32, 8, 0
ALPHAS = (0.50, 0.75)
N_S2 = 2408


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


def load_S(memo, G=2748):
    z = np.load(HYBRID)
    S = z["S" if "S" in z.files else z.files[0]].astype(np.float32)
    for (i, j), v in list(memo._dict.items()):
        if i < G and j < G:
            S[i, j] = max(S[i, j], float(v))
    np.fill_diagonal(S, 100.0)
    return S


def prepare_Zi(L):
    Zi0 = row_zscore(L)
    return csls_debias(Zi0, beta=BETA, hub_means=Zi0.mean(0))


def _cube(block, bin_ms: int) -> np.ndarray:
    flat = count_matrix(block, bin_ms=bin_ms, binary=False, average_trials=True)
    T = flat.shape[1] // block.n_units
    return flat.reshape(len(block), block.n_units, T)


def feat_rc5(block) -> np.ndarray:
    cube = _cube(block, 5)
    win = cube[:, :, 4:44]
    B = raised_cosine_basis(win.shape[2], n_basis=8)
    proj = apply_vst(np.einsum("nut,tb->nub", win, B).reshape(len(block), -1), "anscombe")
    coarse = apply_vst(_cube(block, 40)[:, :, :6].reshape(len(block), -1), "anscombe")
    rate = win.mean(axis=(1, 2)).reshape(-1, 1)
    burst = win.max(axis=2).mean(axis=1).reshape(-1, 1)
    return np.concatenate([proj, coarse, rate, burst], 1).astype(np.float32)


def load_rc5(key, block):
    FEAT.mkdir(parents=True, exist_ok=True)
    p = FEAT / f"rc5__{key.replace('/', '__')}.npz"
    if p.exists():
        return np.load(p)["X"].astype(np.float32)
    X = feat_rc5(block)
    np.savez_compressed(p, X=X)
    return X.astype(np.float32)


def build_view_pack(feat_cache, fit_items, targets, device):
    rg, cz = {}, {}
    for key, raw in feat_cache.items():
        rg[key] = rank_gauss_block(raw)
        mu, sd = raw.mean(0), raw.std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        cz[key] = soft_clip_np((raw - mu) / sd)
    Xrg, y, _ = explode(rg, fit_items)
    Xcz, _, _ = explode(cz, fit_items)
    st = fit_whitened_centroids(Xrg, y, pca_dim=256)
    st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)
    Zw = embed_whitened(st, Xrg)
    model_rg, classes, p_rg = train_residual_adapter(
        Zw, y, targets, device=device, epochs=EPOCHS, seed=SEED
    )
    model_cz, _, p_cz = train_residual_adapter(
        embed_whitened(st_cz, Xcz), y, targets, device=device, epochs=max(6, EPOCHS // 2), seed=SEED
    )
    return dict(
        rg=rg, cz=cz, st=st, st_cz=st_cz,
        model_rg=model_rg, model_cz=model_cz, p_rg=p_rg, p_cz=p_cz, classes=classes,
    )


def logits_for(pack, items, device):
    Xr = np.stack([pool(pack["rg"], it, huber=True) for it in items]).astype(np.float32)
    Xc = np.stack([pool(pack["cz"], it, huber=True) for it in items]).astype(np.float32)
    Zq = embed_whitened(pack["st"], Xr)
    Zqc = embed_whitened(pack["st_cz"], Xc)
    return blend(
        [
            adapter_logits(pack["model_rg"], Zq, pack["p_rg"], device),
            adapter_logits(pack["model_cz"], Zqc, pack["p_cz"], device),
            Zq @ pack["st"]["centroids_n"].T,
        ],
        W_3VIEW,
    )


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    device = torch.device("cpu")
    log("exp16 rc5 S2 2-fold pooled gate")

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)

    # fold -> arm -> (cand_vec, base_vec); also per-mouse deltas
    store = {0: {}, 1: {}}
    mouse_delta = {0: {}, 1: {}}

    for fold in (0, 1):
        proto = build_fold_protocol(root, fold=fold)
        base_vecs, cand_vecs = [], {a: [] for a in ALPHAS}
        mouse_delta[fold] = {a: {} for a in ALPHAS}
        for mouse in ("mice1", "mice2"):
            log(f"F{fold} TRAIN {mouse}…")
            fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
            base_raw = {
                key: load_raw(key, block)
                for key, block in proto["blocks"].items()
                if key.startswith(mouse + "/")
            }
            rc5_raw = {
                key: load_rc5(key, block)
                for key, block in proto["blocks"].items()
                if key.startswith(mouse + "/")
            }
            pb = build_view_pack(base_raw, fit, targets, device)
            pr = build_view_pack(rc5_raw, fit, targets, device)
            items = [it for it in proto["val_s2"] if it["mouse"] == mouse]
            assert len(items) == N_S2
            yt = np.array([int(it["target"]) for it in items], np.int64)
            Zi_b = prepare_Zi(logits_for(pb, items, device))
            Zi_r = prepare_Zi(logits_for(pr, items, device))
            ocf_b = eval_ocf_closed_bank(
                soft_mbr(Zi_b, pb["classes"], S, tau=TAU, top_m=TOP_M, K=64),
                yt, bin_pics, memo, n_workers=1,
            )
            base_vecs.append(ocf_b)
            log(f"  F{fold}/{mouse} base={float(ocf_b.mean()):.3f}")
            for a in ALPHAS:
                Zi_f = (1.0 - a) * Zi_b + a * Zi_r
                ocf_f = eval_ocf_closed_bank(
                    soft_mbr(Zi_f, pb["classes"], S, tau=TAU, top_m=TOP_M, K=64),
                    yt, bin_pics, memo, n_workers=1,
                )
                cand_vecs[a].append(ocf_f)
                d = float(ocf_f.mean() - ocf_b.mean())
                mouse_delta[fold][a][mouse] = d
                log(f"  F{fold}/{mouse} fuse_a{a} Δ={d:+.3f}")
        memo.save()
        base_all = np.concatenate(base_vecs)
        for a in ALPHAS:
            cand_all = np.concatenate(cand_vecs[a])
            boot = paired_sample_bootstrap_z(cand_all, base_all)
            store[fold][a] = {
                "cand": cand_all,
                "base": base_all,
                "delta": float(boot["delta_mean"]),
                "z": float(boot["z"]),
            }
            log(
                f"F{fold} pooled fuse_a{a}: Δ={boot['delta_mean']:+.3f} z={boot['z']:+.2f} "
                f"mice={mouse_delta[fold][a]}"
            )

    gates = {}
    for a in ALPHAS:
        g = slot_gate(
            ocf_cand_fold0=store[0][a]["cand"],
            ocf_base_fold0=store[0][a]["base"],
            ocf_cand_fold1=store[1][a]["cand"],
            ocf_base_fold1=store[1][a]["base"],
            min_delta=0.30,
            min_z=2.5,
        )
        # also worst-mouse across folds
        worst = min(
            mouse_delta[0][a]["mice1"],
            mouse_delta[0][a]["mice2"],
            mouse_delta[1][a]["mice1"],
            mouse_delta[1][a]["mice2"],
        )
        g["worst_mouse_delta"] = worst
        g["worst_mouse_ok"] = worst >= -0.25
        g["KEEP"] = bool(g["keep"] and g["worst_mouse_ok"])
        gates[f"fuse_rc5_a{a}"] = g
        log(
            f"SLOT_GATE a{a}: keep={g['keep']} KEEP={g['KEEP']} "
            f"Δf0={g['delta_fold0']:+.3f} Δf1={g['delta_fold1']:+.3f} "
            f"Δmean={g['delta_mean']:+.3f} z={g['paired_z']:+.2f} worst={worst:+.3f}"
        )

    summary = {
        "exp": "exp16_rc5_s2_pooled_gate",
        "allow_kaggle_submit": False,
        "mouse_delta": mouse_delta,
        "fold_pooled": {
            str(f): {f"a{a}": {"delta": store[f][a]["delta"], "z": store[f][a]["z"]} for a in ALPHAS}
            for f in (0, 1)
        },
        "gates": gates,
        "elapsed_s": time.perf_counter() - t0,
    }
    # drop huge arrays
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n=== exp16 S2 pooled 2-fold gate ===")
    for k, g in gates.items():
        print(
            f"{k}: KEEP={g['KEEP']} Δmean={g['delta_mean']:+.3f} z={g['paired_z']:+.2f} "
            f"Δf0/f1={g['delta_fold0']:+.3f}/{g['delta_fold1']:+.3f} worst={g['worst_mouse_delta']:+.3f}"
        )
    print("ALLOW_KAGGLE_SUBMIT=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
