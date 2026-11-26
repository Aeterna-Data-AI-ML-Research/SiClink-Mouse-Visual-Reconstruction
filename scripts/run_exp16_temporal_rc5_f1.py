#!/usr/bin/env python3
"""exp16 / R6 Fold-1 confirm: base vs rc5 fuses (a=0.5, 0.75) on Val-S2/S3.

Reuses temporal feature cache from F0. Reports per-mouse Δ + paired bootstrap z.
KEEP if both folds (F0 already done) Δ>0, meanΔ≥+0.30, z≥2.5, both mice ≥−0.25.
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
from siclink.paired_gate import paired_sample_bootstrap_z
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

OUT = ROOT / "runs" / "exp16_temporal_rc5_f1"
FEAT = ROOT / ".cache_tmp" / "exp16_temporal_feats"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
F0_SUMMARY = ROOT / "runs" / "exp16_temporal_experts_f0" / "summary.json"
W_3VIEW = (0.45, 0.35, 0.20)
BETA, TAU, TOP_M, EPOCHS, SEED = 0.25, 0.75, 32, 8, 0
ALPHAS = (0.50, 0.75)
EXPECTED = {"S2": 2408, "S3": 7224}
FOLD = 1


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


def load_rc5(key: str, block) -> np.ndarray:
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


def logits_for(pack, items, device, *, huber: bool) -> np.ndarray:
    Xr = np.stack([pool(pack["rg"], it, huber=huber) for it in items]).astype(np.float32)
    Xc = np.stack([pool(pack["cz"], it, huber=huber) for it in items]).astype(np.float32)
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


def ocf_vec(Zi, classes, yt, S, bin_pics, memo) -> np.ndarray:
    pred = soft_mbr(Zi, classes, S, tau=TAU, top_m=TOP_M, K=64)
    return eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=1)


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    device = torch.device("cpu")
    log(f"exp16 rc5 Fold-{FOLD} confirm device={device}")

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)
    proto = build_fold_protocol(root, fold=FOLD)

    results = {}
    for mouse in ("mice1", "mice2"):
        log(f"TRAIN {mouse}…")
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
        pack_b = build_view_pack(base_raw, fit, targets, device)
        pack_r = build_view_pack(rc5_raw, fit, targets, device)
        classes = pack_b["classes"]
        results[mouse] = {}

        for tname, key, huber in (("S2", "val_s2", True), ("S3", "val_s3", False)):
            items = [it for it in proto[key] if it["mouse"] == mouse]
            assert len(items) == EXPECTED[tname]
            yt = np.array([int(it["target"]) for it in items], np.int64)
            log(f"  eval {tname} n={len(items)}…")
            Zi_b = prepare_Zi(logits_for(pack_b, items, device, huber=huber))
            Zi_r = prepare_Zi(logits_for(pack_r, items, device, huber=huber))
            ocf_b = ocf_vec(Zi_b, classes, yt, S, bin_pics, memo)
            m_b = float(ocf_b.mean())
            log(f"    base={m_b:.3f}")
            slot = {"base": m_b}
            for a in ALPHAS:
                name = f"fuse_rc5_a{a}"
                Zi_f = (1.0 - a) * Zi_b + a * Zi_r
                ocf_f = ocf_vec(Zi_f, classes, yt, S, bin_pics, memo)
                m = float(ocf_f.mean())
                boot = paired_sample_bootstrap_z(ocf_f, ocf_b)
                d = m - m_b
                slot[name] = {
                    "ocf": m,
                    "delta": d,
                    "z": float(boot["z"]),
                    "ci_lo": float(boot.get("ci_lo", boot.get("delta_ci_lo", np.nan))),
                    "ci_hi": float(boot.get("ci_hi", boot.get("delta_ci_hi", np.nan))),
                }
                log(
                    f"    {name}={m:.3f} Δ={d:+.3f} z={slot[name]['z']:+.2f}"
                )
            results[mouse][tname] = slot
        memo.save()

    # aggregate KEEP
    f0 = json.loads(F0_SUMMARY.read_text()) if F0_SUMMARY.exists() else None
    summary_rows = []
    keep = {}
    for tname in ("S2", "S3"):
        for a in ALPHAS:
            name = f"fuse_rc5_a{a}"
            deltas_f1 = []
            zs_f1 = []
            for mouse in ("mice1", "mice2"):
                sc = results[mouse][tname][name]
                deltas_f1.append(sc["delta"])
                zs_f1.append(sc["z"])
                summary_rows.append(
                    {
                        "fold": FOLD,
                        "slot": f"{tname}/{mouse}",
                        "arm": name,
                        "base": results[mouse][tname]["base"],
                        "ocf": sc["ocf"],
                        "delta": sc["delta"],
                        "z": sc["z"],
                    }
                )
            # F0 shared-arm deltas from summary arms dict
            deltas_f0 = []
            if f0:
                for mouse in ("mice1", "mice2"):
                    row = next(r for r in f0["rows"] if r["slot"] == f"{tname}/{mouse}")
                    arms = row["arms"]
                    if name in arms:
                        deltas_f0.append(arms[name] - row["base"])
                    elif name == row["best_arm"]:
                        deltas_f0.append(row["delta"])
            ok_f1 = all(d >= 0.30 for d in deltas_f1) and all(z >= 2.5 for z in zs_f1)
            ok_f0 = (len(deltas_f0) == 2 and all(d >= 0.30 for d in deltas_f0)) if deltas_f0 else None
            both_folds_pos = (
                all(d > 0 for d in deltas_f1) and (all(d > 0 for d in deltas_f0) if deltas_f0 else True)
            )
            keep[f"{tname}/{name}"] = {
                "f1_deltas": deltas_f1,
                "f1_zs": zs_f1,
                "f0_deltas": deltas_f0,
                "f1_pass": ok_f1,
                "f0_pass": ok_f0,
                "both_folds_pos": both_folds_pos,
                "KEEP": bool(ok_f1 and ok_f0 and both_folds_pos),
            }
            log(
                f"GATE {tname}/{name}: f1Δ={deltas_f1} z={zs_f1} f0Δ={deltas_f0} "
                f"KEEP={keep[f'{tname}/{name}']['KEEP']}"
            )

    summary = {
        "exp": "exp16_temporal_rc5_f1",
        "fold": FOLD,
        "allow_kaggle_submit": False,
        "champion": "exp10_mt_s2_sinkhorn",
        "rows": summary_rows,
        "keep": keep,
        "elapsed_s": time.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n=== exp16 R6 Fold-1 ===")
    for r in summary_rows:
        print(
            f"{r['slot']:12s} {r['arm']:16s} base={r['base']:.2f} "
            f"ocf={r['ocf']:.2f} Δ={r['delta']:+.3f} z={r['z']:+.2f}"
        )
    for k, v in keep.items():
        print(f"KEEP[{k}]={v['KEEP']} f1_pass={v['f1_pass']} f0_pass={v['f0_pass']}")
    print("ALLOW_KAGGLE_SUBMIT=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
