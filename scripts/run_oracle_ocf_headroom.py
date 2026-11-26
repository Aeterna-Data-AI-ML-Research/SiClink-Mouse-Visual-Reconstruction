#!/usr/bin/env python3
"""Day-1 diagnostic: OCF oracle headroom on full-fold Val-S1/S2/S3.

Uses Exact-OCF matrix S (hybrid_exact_ocf_2748) for closed-set candidate oracles.
Reports champion-like soft_mbr OCF vs top-5/20/100 / support-max oracles.
ALLOW_KAGGLE_SUBMIT=False. Does not write submissions/.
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
    PYTHONUNBUFFERED="1",
    PYTORCH_MPS_HIGH_WATERMARK_RATIO="0.0",
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from siclink.autoresearch.closed_set_cv import (
    CACHE,
    blend,
    explode,
    load_raw,
    pick_device,
    pool,
    soft_mbr,
)
from siclink.exp03_model import adapter_logits, soft_clip_np, train_residual_adapter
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

OUT = ROOT / "runs" / "oracle_ocf_headroom"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
W_3VIEW = (0.45, 0.35, 0.20)
TAU, BETA, TOP_M, EPOCHS, SEED = 0.75, 0.25, 32, 8, 0
KS = (5, 20, 100)
EXPECTED = {"S1": 340, "S2": 2408, "S3": 7224}


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_S(memo, G: int = 2748) -> np.ndarray:
    z = np.load(HYBRID)
    S = z["S" if "S" in z.files else z.files[0]].astype(np.float32)
    for (i, j), v in list(memo._dict.items()):
        if i < G and j < G:
            S[i, j] = max(S[i, j], float(v))
    np.fill_diagonal(S, 100.0)
    return S


def prepare_Zi(L: np.ndarray) -> np.ndarray:
    Zi0 = row_zscore(L)
    return csls_debias(Zi0, beta=BETA, hub_means=Zi0.mean(0))


def build_pack(proto, mouse, targets, device):
    rg, cz = {}, {}
    for key, block in proto["blocks"].items():
        if not key.startswith(mouse + "/"):
            continue
        raw = load_raw(key, block)
        rg[key] = rank_gauss_block(raw)
        mu, sd = raw.mean(0), raw.std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        cz[key] = soft_clip_np((raw - mu) / sd)
    fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
    Xrg, y, _ = explode(rg, fit)
    Xcz, _, _ = explode(cz, fit)
    st = fit_whitened_centroids(Xrg, y, pca_dim=256)
    st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)
    model_rg, classes, p_rg = train_residual_adapter(
        embed_whitened(st, Xrg), y, targets, device=device, epochs=EPOCHS, seed=SEED
    )
    model_cz, _, p_cz = train_residual_adapter(
        embed_whitened(st_cz, Xcz), y, targets, device=device, epochs=max(6, EPOCHS // 2), seed=SEED
    )
    return {
        "rg": rg,
        "cz": cz,
        "st": st,
        "st_cz": st_cz,
        "model_rg": model_rg,
        "model_cz": model_cz,
        "p_rg": p_rg,
        "p_cz": p_cz,
        "classes": classes,
    }


def logits_items(pack, items, device, *, huber: bool):
    Xr = np.stack([pool(pack["rg"], it, huber=huber) for it in items]).astype(np.float32)
    Xc = np.stack([pool(pack["cz"], it, huber=huber) for it in items]).astype(np.float32)
    Zq = embed_whitened(pack["st"], Xr)
    Zqc = embed_whitened(pack["st_cz"], Xc)
    Lrg = adapter_logits(pack["model_rg"], Zq, pack["p_rg"], device)
    Lcz = adapter_logits(pack["model_cz"], Zqc, pack["p_cz"], device)
    Llda = Zq @ pack["st"]["centroids_n"].T
    L = blend([Lrg, Lcz, Llda], W_3VIEW)
    yt = np.array([int(it["target"]) for it in items], np.int64)
    return L, yt


def oracle_row(S: np.ndarray, classes: np.ndarray, Zi: np.ndarray, yt: np.ndarray, pred: np.ndarray):
    """Per-sample champion OCF (via S) + top-k / support oracles."""
    c2i = {int(c): i for i, c in enumerate(classes)}
    N, C = Zi.shape
    # map yt to column if in support
    in_support = np.array([int(t) in c2i for t in yt], dtype=bool)
    champ = np.zeros(N, np.float32)
    oracles = {f"top{k}": np.zeros(N, np.float32) for k in KS}
    support_max = np.zeros(N, np.float32)
    gt_rank = np.full(N, -1, np.int32)  # 0 = best logit among support

    # precompute class glyph ids
    class_ids = classes.astype(np.int64)
    for i in range(N):
        t = int(yt[i])
        p = int(pred[i])
        champ[i] = float(S[p, t])
        # scores of all support classes vs GT
        sc = S[class_ids, t]  # (C,)
        support_max[i] = float(sc.max())
        order = np.argsort(-Zi[i])  # column indices by logit
        if t in c2i:
            col = c2i[t]
            gt_rank[i] = int(np.where(order == col)[0][0])
        for k in KS:
            top = order[: min(k, C)]
            oracles[f"top{k}"][i] = float(sc[top].max())
    return champ, oracles, support_max, in_support, gt_rank


def summarize(name: str, champ, oracles, support_max, in_support, gt_rank, png_ocf=None) -> dict:
    out = {
        "slot": name,
        "n": int(len(champ)),
        "frac_gt_in_support": float(in_support.mean()),
        "champ_S_mean": float(champ.mean()),
        "support_max_mean": float(support_max.mean()),
        "gap_support_max": float(support_max.mean() - champ.mean()),
    }
    if png_ocf is not None:
        out["champ_png_ocf_mean"] = float(np.mean(png_ocf))
    for k in KS:
        m = float(oracles[f"top{k}"].mean())
        out[f"oracle_top{k}_mean"] = m
        out[f"gap_top{k}"] = m - out["champ_S_mean"]
    # ranks only where GT in support
    if in_support.any():
        r = gt_rank[in_support]
        out["gt_logit_rank_median"] = float(np.median(r))
        out["gt_logit_rank_mean"] = float(np.mean(r))
        out["gt_in_top5"] = float((r < 5).mean())
        out["gt_in_top20"] = float((r < 20).mean())
        out["gt_in_top100"] = float((r < 100).mean())
    # bottleneck label
    g20 = out.get("gap_top20", 0.0)
    gsup = out["gap_support_max"]
    if g20 >= 3.0:
        out["bottleneck"] = "POSTERIOR_CALIBRATION_OR_MBR"  # R5 / R2
    elif gsup >= 5.0 and g20 < 3.0:
        out["bottleneck"] = "RETRIEVAL_SUPPORT_MISS"  # need better ranking into top-k
    elif gsup < 2.0:
        out["bottleneck"] = "REPRESENTATION_OR_CANDIDATE_GEN"  # R1/R3/R4/R8
    else:
        out["bottleneck"] = "MIXED"
    return out


def main() -> int:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    log("Oracle OCF headroom start ALLOW_KAGGLE_SUBMIT=False")
    log("Champion reference: exp10_mt_s2_sinkhorn LB=24.32489 (immutable)")

    device = pick_device()
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)

    rows = []
    # Fold-0 both mice, all three tasks — full fold sizes
    for fold in (0,):
        proto = build_fold_protocol(root, fold=fold)
        log(f"=== FOLD {fold} heldout={proto['heldout_session']} ===")
        for mouse in ("mice1", "mice2"):
            log(f"  TRAIN {mouse}…")
            pack = build_pack(proto, mouse, targets, device)
            classes = pack["classes"]
            for tname, key, huber in (
                ("S1", "val_s1", True),
                ("S2", "val_s2", True),
                ("S3", "val_s3", False),
            ):
                items = [it for it in proto[key] if it["mouse"] == mouse]
                assert len(items) == EXPECTED[tname], (tname, mouse, len(items))
                L, yt = logits_items(pack, items, device, huber=huber)
                Zi = prepare_Zi(L)
                pred = soft_mbr(Zi, classes, S, tau=TAU, top_m=TOP_M, K=64)
                # PNG-parity spot for champ (exact host path)
                png_ocf = eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=4)
                champ, oracles, support_max, in_sup, gt_rank = oracle_row(S, classes, Zi, yt, pred)
                slot = f"F{fold}/{mouse}/{tname}"
                summ = summarize(slot, champ, oracles, support_max, in_sup, gt_rank, png_ocf=png_ocf)
                rows.append(summ)
                log(
                    f"    {slot}: champ_png={summ['champ_png_ocf_mean']:.2f} champ_S={summ['champ_S_mean']:.2f} "
                    f"top5={summ['oracle_top5_mean']:.2f} top20={summ['oracle_top20_mean']:.2f} "
                    f"top100={summ['oracle_top100_mean']:.2f} support_max={summ['support_max_mean']:.2f} "
                    f"gap20={summ['gap_top20']:+.2f} → {summ['bottleneck']}"
                )
            memo.save()

    # Aggregate recommendation
    by_task = {"S1": [], "S2": [], "S3": []}
    for r in rows:
        t = r["slot"].split("/")[-1]
        by_task[t].append(r)

    recs = {}
    for t, lst in by_task.items():
        gap20 = float(np.mean([r["gap_top20"] for r in lst]))
        gap_sup = float(np.mean([r["gap_support_max"] for r in lst]))
        champ = float(np.mean([r["champ_png_ocf_mean"] for r in lst]))
        if gap20 >= 3.0:
            priority = "R5_adaptive_MBR_then_R2" if t == "S2" else "R5_adaptive_MBR"
        elif t == "S1":
            priority = "R1_neuro_ocf_contour"
        elif t == "S3":
            priority = "R4_distill_and_or_R3_encoding"
        else:
            priority = "MIXED_R5_R2"
        recs[t] = {
            "mean_champ_png": champ,
            "mean_gap_top20": gap20,
            "mean_gap_support_max": gap_sup,
            "priority_stream": priority,
        }

    summary = {
        "allow_kaggle_submit": False,
        "champion_lb": 24.32489,
        "champion_pkg": "exp10_mt_s2_sinkhorn",
        "note": "Oracle uses Exact-OCF S[candidate, gt]; champ_png is PNG-parity src.ocf path",
        "rows": rows,
        "by_task": recs,
        "elapsed_s": time.perf_counter() - t0,
        "next": [
            "If S2 gap_top20 large → exp15 adaptive MBR + exp12 Sinkhorn ablations vs sinkhorn_only",
            "If S1 support/top-k weak → exp11 Neuro-OCF contour (R1)",
            "If S3 gap_top20 moderate but champ low → exp14 distillation (R4)",
        ],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    print("\n=== ORACLE HEADROOM (Fold-0, full fold) ===")
    print(f"{'slot':22s} | champ_png | top5 | top20 | top100 | support_max | gap20 | bottleneck")
    for r in rows:
        print(
            f"{r['slot']:22s} | {r['champ_png_ocf_mean']:8.2f} | {r['oracle_top5_mean']:5.2f} | "
            f"{r['oracle_top20_mean']:5.2f} | {r['oracle_top100_mean']:6.2f} | {r['support_max_mean']:11.2f} | "
            f"{r['gap_top20']:+5.2f} | {r['bottleneck']}"
        )
    print("\n=== BY TASK PRIORITY ===")
    for t, v in recs.items():
        print(
            f"{t}: champ={v['mean_champ_png']:.2f} gap20={v['mean_gap_top20']:+.2f} "
            f"gap_support={v['mean_gap_support_max']:+.2f} → {v['priority_stream']}"
        )
    print(f"\nwrote {OUT / 'summary.json'} ALLOW_KAGGLE_SUBMIT=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
