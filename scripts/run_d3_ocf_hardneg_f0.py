#!/usr/bin/env python3
"""D3: OCF hard-negative soft-CE adapter (Fold-0 Val-S2 + Val-S3).

Uses train_residual_adapter_ocf_soft (ExactPair S sparse soft targets) vs hard-CE
baseline. Materially new vs prior soft-CE twin-gate: full-fold PNG-parity soft-MBR
gate with Δ≥+0.50 both mice on S2 OR S3 (multi-point bar), no Sinkhorn.

ALLOW_KAGGLE_SUBMIT=False. No lock overwrite.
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

from siclink.autoresearch.closed_set_cv import CACHE, blend, explode, load_raw, pool, soft_mbr
from siclink.exp03_model import (
    adapter_logits,
    soft_clip_np,
    train_residual_adapter,
    train_residual_adapter_ocf_soft,
)
from siclink.features import load_pictures
from siclink.ocf_bank import ExactPairOCFMemo, csls_debias, eval_ocf_closed_bank, row_zscore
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

OUT = ROOT / "runs" / "d3_ocf_hardneg_f0"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
W_3VIEW = (0.45, 0.35, 0.20)
BETA, TAU, TOP_M, EPOCHS, SEED = 0.25, 0.75, 32, 12, 0
EXPECTED = {"S2": 2408, "S3": 7224}
PROMOTE_DELTA = 0.50


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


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


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    device = pick_device()
    log(f"D3 OCF hardneg Fold-0 device={device}")

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    Gfeat, _ = contour_pca_targets(bin_pics, d=384, device=torch.device("cpu"))
    Gfeat = np.asarray(Gfeat, np.float32)
    proto = build_fold_protocol(root, fold=0)

    rows = []
    task_promote = {"S2": False, "S3": False}
    for mouse in ("mice1", "mice2"):
        log(f"=== {mouse} ===")
        fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
        rg, cz = {}, {}
        for key, block in proto["blocks"].items():
            if not key.startswith(mouse + "/"):
                continue
            raw = load_raw(key, block)
            rg[key] = rank_gauss_block(raw)
            mu, sd = raw.mean(0), raw.std(0)
            sd = np.where(sd < 1e-6, 1.0, sd)
            cz[key] = soft_clip_np((raw - mu) / sd)

        Xrg, y, _ = explode(rg, fit)
        Xcz, _, _ = explode(cz, fit)
        st = fit_whitened_centroids(Xrg, y, pca_dim=256)
        st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)
        Zw = embed_whitened(st, Xrg)
        Zw_cz = embed_whitened(st_cz, Xcz)

        # hard-CE baseline
        m_rg, classes, p_rg = train_residual_adapter(
            Zw, y, Gfeat, device=device, epochs=EPOCHS, seed=SEED
        )
        m_cz, _, p_cz = train_residual_adapter(
            Zw_cz, y, Gfeat, device=device, epochs=max(6, EPOCHS // 2), seed=SEED
        )
        # OCF soft
        m_rg_o, classes_o, p_rg_o, meta = train_residual_adapter_ocf_soft(
            Zw, y, Gfeat, S, device=device, epochs=EPOCHS, seed=SEED, K=32, T_soft=5.0
        )
        assert np.array_equal(classes, classes_o)
        m_cz_o, _, p_cz_o, _ = train_residual_adapter_ocf_soft(
            Zw_cz, y, Gfeat, S, device=device, epochs=max(6, EPOCHS // 2), seed=SEED, K=32, T_soft=5.0
        )
        log(f"  softQ meta T_eff={meta.get('T_soft_eff')} self_mass={meta.get('mean_self_mass')}")

        for tname, key, huber, n_exp in (
            ("S2", "val_s2", True, EXPECTED["S2"]),
            ("S3", "val_s3", False, EXPECTED["S3"]),
        ):
            items = [it for it in proto[key] if it["mouse"] == mouse]
            assert len(items) == n_exp
            yt = np.array([int(it["target"]) for it in items], np.int64)
            Xr = np.stack([pool(rg, it, huber=huber) for it in items]).astype(np.float32)
            Xc = np.stack([pool(cz, it, huber=huber) for it in items]).astype(np.float32)
            Zq = embed_whitened(st, Xr)
            Zqc = embed_whitened(st_cz, Xc)

            def run(m1, m2, p1, p2):
                L = blend(
                    [adapter_logits(m1, Zq, p1, device), adapter_logits(m2, Zqc, p2, device), Zq @ st["centroids_n"].T],
                    W_3VIEW,
                )
                Zi = prepare_Zi(L)
                pred = soft_mbr(Zi, classes, S, tau=TAU, top_m=TOP_M, K=64)
                return float(eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=1).mean())

            m_b = run(m_rg, m_cz, p_rg, p_cz)
            m_o = run(m_rg_o, m_cz_o, p_rg_o, p_cz_o)
            # also RG-only soft
            m_or = run(m_rg_o, m_cz, p_rg_o, p_cz)
            best = max([("soft_both", m_o), ("soft_rg", m_or)], key=lambda t: t[1])
            row = {
                "slot": f"{tname}/{mouse}",
                "base": m_b,
                "soft_both": m_o,
                "soft_rg": m_or,
                "best_arm": best[0],
                "best_ocf": best[1],
                "delta": best[1] - m_b,
            }
            rows.append(row)
            log(
                f"  {tname}/{mouse} base={m_b:.3f} soft={m_o:.3f}/{m_or:.3f} "
                f"best={best[0]} Δ={row['delta']:+.3f}"
            )
        memo.save()

    for tname in ("S2", "S3"):
        ds = [r["delta"] for r in rows if r["slot"].startswith(tname)]
        task_promote[tname] = bool(all(d >= PROMOTE_DELTA for d in ds))
        log(f"TASK {tname} promote={task_promote[tname]} deltas={ds}")

    summary = {
        "exp": "d3_ocf_hardneg_f0",
        "fold": 0,
        "allow_kaggle_submit": False,
        "locked_untouched": True,
        "promote_delta": PROMOTE_DELTA,
        "rows": rows,
        "promote": task_promote,
        "elapsed_s": time.perf_counter() - t0,
        "note": "LOCAL CV only; not LB",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n=== D3 OCF hardneg Fold-0 (LOCAL) ===")
    for r in rows:
        print(f"{r['slot']:12s} base={r['base']:.2f} best={r['best_ocf']:.2f} Δ={r['delta']:+.3f}")
    print(f"promote={task_promote} ALLOW_KAGGLE_SUBMIT=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
