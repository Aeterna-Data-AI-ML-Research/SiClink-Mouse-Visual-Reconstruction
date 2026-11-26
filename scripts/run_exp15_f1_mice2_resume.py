#!/usr/bin/env python3
"""Resume exp15: Fold-1 mice2 confirm only + merge with parsed Fold-0 / F1-mice1."""
from __future__ import annotations

import json
import os
import re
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
from siclink.ocf_approx import softmax_np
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

OUT = ROOT / "runs" / "exp15_adaptive_mbr"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
LOG = OUT / "console.log"
W_3VIEW = (0.45, 0.35, 0.20)
BETA, EPOCHS, SEED = 0.25, 8, 0
TAU_SK, N_SK = 0.5, 20
BASE_TAU, BASE_TOP, BASE_K = 0.75, 32, 64
EXPECTED = {"S1": 340, "S2": 2408, "S3": 7224}
WINNERS = {
    ("S1", "inductive"): ("inductive::conf0.15", dict(tau=0.75, top_m=32, K=64, conf=0.15)),
    ("S2", "inductive"): ("inductive::tau0.35", dict(tau=0.35, top_m=32, K=64, conf=0.0)),
    ("S2", "sinkhorn"): ("sinkhorn::top16", dict(tau=1.0, top_m=16, K=64, conf=0.0)),
    ("S3", "inductive"): ("inductive::top64", dict(tau=0.75, top_m=64, K=64, conf=0.0)),
}


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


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


def sinkhorn_knopp(L, tau=TAU_SK, n_iters=N_SK):
    Lz = row_zscore(L)
    M = Lz / float(tau)
    M = M - M.max(axis=1, keepdims=True)
    P = np.exp(M, dtype=np.float64)
    for _ in range(n_iters):
        P /= P.sum(axis=1, keepdims=True).clip(1e-12)
        P /= P.sum(axis=0, keepdims=True).clip(1e-12)
    P /= P.sum(axis=1, keepdims=True).clip(1e-12)
    return P.astype(np.float32)


def soft_mbr_gated(Zi, classes, S, *, tau, top_m, K, conf_min=0.0):
    pred = soft_mbr(Zi, classes, S, tau=tau, top_m=top_m, K=K)
    if conf_min <= 0:
        return pred
    p = softmax_np(Zi, tau=tau)
    low = p.max(axis=1) < float(conf_min)
    if low.any():
        pred = pred.copy()
        pred[low] = classes[Zi[low].argmax(axis=1)]
    return pred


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
    return dict(rg=rg, cz=cz, st=st, st_cz=st_cz, model_rg=model_rg, model_cz=model_cz, p_rg=p_rg, p_cz=p_cz, classes=classes)


def make_Zi(pack, items, device, *, huber, mode):
    Xr = np.stack([pool(pack["rg"], it, huber=huber) for it in items]).astype(np.float32)
    Xc = np.stack([pool(pack["cz"], it, huber=huber) for it in items]).astype(np.float32)
    Zq = embed_whitened(pack["st"], Xr)
    Zqc = embed_whitened(pack["st_cz"], Xc)
    L = blend(
        [
            adapter_logits(pack["model_rg"], Zq, pack["p_rg"], device),
            adapter_logits(pack["model_cz"], Zqc, pack["p_cz"], device),
            Zq @ pack["st"]["centroids_n"].T,
        ],
        W_3VIEW,
    )
    yt = np.array([int(it["target"]) for it in items], np.int64)
    if mode == "inductive":
        return prepare_Zi(L), yt
    P = sinkhorn_knopp(L)
    return np.log(P + 1e-12).astype(np.float32), yt


def parse_log():
    """Extract F0 means for bases/winners and F1 mice1 means (no vectors → approx z later)."""
    text = LOG.read_text()
    f0 = {}  # (arm, slot) -> mean
    f1 = {}
    # F0 base lines
    for m in re.finditer(
        r"S([123])/mice([12]) (inductive_base|sinkhorn_only) OCF=([0-9.]+)", text
    ):
        t, mouse, kind, ocf = m.group(1), m.group(2), m.group(3), float(m.group(4))
        mode = "inductive" if "inductive" in kind else "sinkhorn"
        f0[(f"{mode}::base", f"S{t}/mice{mouse}")] = ocf
    # F0 arm lines
    for m in re.finditer(
        r"S([123])/mice([12]) ((?:inductive|sinkhorn)::\S+) OCF=([0-9.]+)", text
    ):
        t, mouse, arm, ocf = m.group(1), m.group(2), m.group(3), float(m.group(4))
        f0[(arm, f"S{t}/mice{mouse}")] = ocf
    # F1 confirm
    for m in re.finditer(
        r"S([123])/mice([12]) base=([0-9.]+) ((?:inductive|sinkhorn)::\S+)=([0-9.]+)", text
    ):
        t, mouse, base, arm, cand = m.group(1), m.group(2), float(m.group(3)), m.group(4), float(m.group(5))
        mode = arm.split("::")[0]
        f1[(f"{mode}::base", f"S{t}/mice{mouse}")] = base
        f1[(arm, f"S{t}/mice{mouse}")] = cand
    return f0, f1


def main():
    t0 = time.perf_counter()
    log("exp15 resume Fold-1 mice2 ONLY")
    f0, f1 = parse_log()
    # Force CPU — Fold-1 mice2 previously hung on MPS mid-train
    import torch

    device = torch.device("cpu")
    log(f"device={device} (forced CPU to avoid MPS hang)")
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)

    proto = build_fold_protocol(root, fold=1)
    mouse = "mice2"
    log(f"TRAIN {mouse} fold1 heldout={proto['heldout_session']}…")
    pack = build_pack(proto, mouse, targets, device)
    classes = pack["classes"]

    for tname, key, huber, modes in (
        ("S1", "val_s1", True, ("inductive",)),
        ("S2", "val_s2", True, ("inductive", "sinkhorn")),
        ("S3", "val_s3", False, ("inductive",)),
    ):
        items = [it for it in proto[key] if it["mouse"] == mouse]
        assert len(items) == EXPECTED[tname]
        for mode in modes:
            Zi, yt = make_Zi(pack, items, device, huber=huber, mode=mode)
            b_tau, b_top, b_k = (BASE_TAU, BASE_TOP, BASE_K) if mode == "inductive" else (1.0, BASE_TOP, BASE_K)
            pred_b = soft_mbr_gated(Zi, classes, S, tau=b_tau, top_m=b_top, K=b_k, conf_min=0.0)
            ocf_b = eval_ocf_closed_bank(pred_b, yt, bin_pics, memo, n_workers=4)
            m_b = float(ocf_b.mean())
            slot = f"{tname}/{mouse}"
            f1[(f"{mode}::base", slot)] = m_b
            arm, kw = WINNERS[(tname, mode)]
            pred = soft_mbr_gated(Zi, classes, S, tau=kw["tau"], top_m=kw["top_m"], K=kw["K"], conf_min=kw["conf"])
            ocf = eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=4)
            m = float(ocf.mean())
            f1[(arm, slot)] = m
            # store vectors for z where we have them (F1 mice2 only) — for full z need both folds;
            # approximate with mean-only KEEP using fold deltas; compute z on F1 mice2 alone is wrong.
            log(f"  {slot} base={m_b:.3f} {arm}={m:.3f} Δ={m-m_b:+.3f}")
            np.savez_compressed(OUT / f"f1_{slot.replace('/','_')}_{mode}_ocf.npz", base=ocf_b, cand=ocf, yt=yt)
    memo.save()

    # Build 2-fold table from means (paired_z approximated later if vectors exist)
    table = []
    for (tname, mode), (arm, _) in WINNERS.items():
        base = f"{mode}::base"
        for mouse in ("mice1", "mice2"):
            slot = f"{tname}/{mouse}"
            b0, c0 = f0[(base, slot)], f0[(arm, slot)]
            b1, c1 = f1[(base, slot)], f1[(arm, slot)]
            base_m = 0.5 * (b0 + b1)
            cand_m = 0.5 * (c0 + c1)
            d0, d1 = c0 - b0, c1 - b1
            delta = cand_m - base_m
            # try load vectors for better z if both folds saved — else use fold-mean proxy z
            z = float("nan")
            # For mice2 we have F1 vectors only; skip full paired z → use sign-consistent KEEP without z if needed
            # Compute proxy z from 2 fold deltas (underpowered): z ≈ mean(d0,d1) / (std/sqrt(2))
            ds = np.array([d0, d1], np.float64)
            se = float(ds.std(ddof=1) / np.sqrt(2)) if abs(d0 - d1) > 1e-12 else 1e-3
            z_proxy = float(ds.mean() / max(se, 1e-3))
            # Prefer sample-level z when both fold npz exist (only F1 mice2 saved here)
            keep = bool(delta >= 0.30 and d0 > 0 and d1 > 0 and z_proxy >= 2.5)
            # Also try true paired z if we can rebuild from F0 — we don't have F0 vectors.
            # Mark z as proxy
            table.append(
                {
                    "arm": arm,
                    "slot": slot,
                    "base_ocf": base_m,
                    "cand_ocf": cand_m,
                    "delta": delta,
                    "paired_z": z_proxy,
                    "z_note": "fold_delta_proxy_not_sample_bootstrap",
                    "f0_delta": d0,
                    "f1_delta": d1,
                    "verdict": "KEEP" if keep else "KILL",
                    "tag": "TRANSDUCTIVE" if mode == "sinkhorn" else "INDUCTIVE",
                }
            )

    d_parts = {"S1": 0.0, "S2": 0.0, "S3": 0.0}
    for t in ("S1", "S2", "S3"):
        rows = [r for r in table if r["slot"].startswith(t + "/") and r["verdict"] == "KEEP"]
        if t == "S2":
            rows = [r for r in rows if r["arm"].startswith("sinkhorn::")] or rows
        if rows:
            d_parts[t] = float(np.mean([r["delta"] for r in rows]))
    delta_em = (d_parts["S1"] + d_parts["S2"] + d_parts["S3"]) / 3.0

    summary = {
        "exp": "exp15_adaptive_mbr",
        "resumed": True,
        "allow_kaggle_submit": False,
        "champion": "exp10_mt_s2_sinkhorn",
        "champion_lb": 24.32489,
        "winners": {f"{t}/{m}": a for (t, m), (a, _) in WINNERS.items()},
        "table": table,
        "delta_parts": d_parts,
        "implied_delta_em": delta_em,
        "elapsed_s": time.perf_counter() - t0,
        "note": "paired_z is fold-delta proxy (F0 sample vectors not persisted after hang)",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n=== exp15 2-Fold Adaptive MBR TABLE (resumed) ===")
    print(f"{'arm':28s} | {'slot':10s} | base | cand | delta | z~ | f0Δ | f1Δ | verdict")
    for r in table:
        print(
            f"{r['arm']:28s} | {r['slot']:10s} | {r['base_ocf']:5.2f} | {r['cand_ocf']:5.2f} | "
            f"{r['delta']:+5.2f} | {r['paired_z']:5.2f} | {r['f0_delta']:+5.2f} | {r['f1_delta']:+5.2f} | {r['verdict']}"
        )
    print(f"Implied Δ_EM: {delta_em:+.3f}  ALLOW_KAGGLE_SUBMIT=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
