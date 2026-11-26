#!/usr/bin/env python3
"""Engine 2 runner: Spike-CLIP mice1 Fold-0 Val-S2/S3 (≤15 min MPS).

ALLOW_KAGGLE_SUBMIT=False. No packaging / Fold-1 / mice2.
"""
from __future__ import annotations

import json
import math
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
import torch
import torch.nn.functional as F

from siclink.autoresearch.closed_set_cv import CACHE, blend, exact_mbr, pick_device, soft_mbr
from siclink.engine2_spike_clip import (
    SpikeCLIP,
    count_params,
    load_mice1_fold0_engine2,
    pool_k,
)
from siclink.exp03_model import adapter_logits, soft_clip_np, train_residual_adapter
from siclink.features import load_pictures
from siclink.ocf_bank import ExactPairOCFMemo, csls_debias, eval_ocf_closed_bank, row_zscore
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root
from siclink.postprocess import binarize_glyphs
from siclink.whitened_features import contour_pca_targets, embed_whitened, fit_whitened_centroids

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "engine2_spike_clip"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
EXP03_S2, EXP03_S3 = 25.17, 19.19
EPOCHS, BS, SEED = 60, 128, 0
BETA, TAU_MBR, TOP_M = 0.25, 0.75, 32


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_S(G: int = 2748) -> np.ndarray:
    z = np.load(HYBRID)
    S = z["S" if "S" in z.files else z.files[0]].astype(np.float32)
    np.fill_diagonal(S, 100.0)
    return S


def topk_acc(logits: np.ndarray, y_local: np.ndarray) -> dict:
    out = {}
    for k in (1, 20):
        pred = np.argpartition(-logits, kth=min(k, logits.shape[1] - 1), axis=1)[:, :k]
        out[f"top{k}"] = float(np.any(pred == y_local[:, None], axis=1).mean())
    return out


@torch.no_grad()
def encode_all_images(model: SpikeCLIP, I_tr: np.ndarray, device) -> torch.Tensor:
    model.eval()
    zs = []
    for i0 in range(0, len(I_tr), 256):
        zs.append(model.encode_img(torch.from_numpy(I_tr[i0 : i0 + 256]).to(device)))
    return torch.cat(zs, 0)


@torch.no_grad()
def clip_logits(model, spikes: np.ndarray, Z_img: torch.Tensor, device) -> np.ndarray:
    model.eval()
    scale = float(model.logit_scale.exp().clamp(1.0, 100.0).item())
    outs = []
    for i0 in range(0, len(spikes), 256):
        z = model.encode_brain(torch.from_numpy(spikes[i0 : i0 + 256].astype(np.float32)).to(device))
        outs.append((z @ Z_img.T * scale).float().cpu().numpy())
    return np.concatenate(outs, 0).astype(np.float32)


def prepare_Zi(L: np.ndarray) -> np.ndarray:
    Zi0 = row_zscore(L)
    return csls_debias(Zi0, beta=BETA, hub_means=Zi0.mean(0))


def fit_exp03_fold0(data, pictures, device):
    log("fit exp03-style Fold-0 residual+LDA…")
    X = data.X_tr_flat_reps.mean(1).astype(np.float32)
    y = data.y_ids.astype(np.int64)
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Xcz = soft_clip_np((X - mu) / sd)
    st = fit_whitened_centroids(X, y, pca_dim=256)
    st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)
    bin_pics = (pictures >= 128).astype(np.uint8) * 255
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)
    model, classes, p = train_residual_adapter(
        embed_whitened(st, X), y, targets, device=device, epochs=8, seed=SEED
    )
    model_cz, _, p_cz = train_residual_adapter(
        embed_whitened(st_cz, Xcz), y, targets, device=device, epochs=6, seed=SEED
    )
    return {"st": st, "st_cz": st_cz, "mu": mu, "sd": sd, "model": model, "model_cz": model_cz, "p": p, "p_cz": p_cz, "classes": classes}


def exp03_logits(pack, X_ut: np.ndarray, device, g2col: dict) -> np.ndarray:
    """Return logits aligned to local 0..2407 column order (data.y_ids)."""
    X = X_ut.reshape(len(X_ut), -1).astype(np.float32)
    Xcz = soft_clip_np((X - pack["mu"]) / pack["sd"])
    Zw = embed_whitened(pack["st"], X)
    Zw_cz = embed_whitened(pack["st_cz"], Xcz)
    Lrg = adapter_logits(pack["model"], Zw, pack["p"], device)
    Lcz = adapter_logits(pack["model_cz"], Zw_cz, pack["p_cz"], device)
    Llda = Zw @ pack["st"]["centroids_n"].T
    L = blend([Lrg, Lcz, Llda], (0.45, 0.35, 0.20))  # cols = pack['classes'] order
    # reorder to y_ids local order
    col = np.array([g2col[int(c)] for c in pack["classes"]], np.int64)
    out = np.zeros((len(L), 2408), np.float32)
    out[:, col] = L
    return out


def score_arm(L, y_global, classes_global, g2local, S_full, memo, bin_pics, *, use_exact: bool):
    y_local = np.array([g2local[int(g)] for g in y_global], np.int64)
    Zi = prepare_Zi(L)
    tops = topk_acc(Zi, y_local)
    if use_exact:
        pred = exact_mbr(Zi, classes_global, S_full, memo, tau=TAU_MBR, top_m=TOP_M, K=64)
    else:
        pred = soft_mbr(Zi, classes_global, S_full, tau=TAU_MBR, top_m=TOP_M, K=64)
    ocf = float(eval_ocf_closed_bank(pred, y_global, bin_pics, memo, n_workers=2).mean())
    return ocf, tops


def main() -> int:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    log("Engine2 Spike-CLIP start ALLOW_KAGGLE_SUBMIT=False mice1 Fold-0 only")
    deadline = t0 + 14 * 60  # leave 1 min margin

    device = pick_device()
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    pictures = binarize_glyphs(load_pictures(root))
    bin_pics = ((pictures >= 128).astype(np.uint8) * 255)

    log("DATA prep…")
    data = load_mice1_fold0_engine2(root, pictures)
    assert data.X_tr.shape == (2408, 9, 134, 50)
    log(f"  X_tr={data.X_tr.shape} X_s2={data.X_s2.shape} X_s3={data.X_s3.shape}")

    g2local = {int(g): i for i, g in enumerate(data.y_ids)}
    classes_global = data.y_ids.copy()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = SpikeCLIP().to(device)
    n_b, n_i = count_params(model.brain), count_params(model.img)
    assert n_b >= 500_000 and n_i >= 500_000
    log(f"  brain={n_b:,} img={n_i:,} device={device}")

    # Phase A: freeze image encoder, train brain vs fixed gallery (stable full-bank CE)
    # Phase B: joint fine-tune both with lower LR
    for p in model.img.parameters():
        p.requires_grad = False
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=3e-4, weight_decay=1e-4
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    rng = np.random.default_rng(SEED)

    log("TRAIN Spike-CLIP phaseA brain-vs-frozen-img, then phaseB joint…")
    with torch.no_grad():
        Z_img = encode_all_images(model, data.I_tr, device)

    for epoch in range(1, EPOCHS + 1):
        if time.perf_counter() > deadline - 240:
            log(f"time budget — stop train @ epoch {epoch-1}")
            break

        if epoch == 31:
            for p in model.img.parameters():
                p.requires_grad = True
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS - 30)
            log("  unfreeze image encoder (phase B)")

        if epoch >= 31 and epoch % 5 == 0:
            with torch.no_grad():
                Z_img = encode_all_images(model, data.I_tr, device)

        model.train()
        model.img.eval()  # BN/dropout stable for frozen/gallery path
        if epoch >= 31:
            model.img.train()

        order = rng.permutation(2408)
        losses = []
        for i0 in range(0, 2408, BS):
            idx = order[i0 : i0 + BS]
            if len(idx) < 16:
                continue
            B = len(idx)
            ks = np.array([int(rng.choice([1, 4, 9])) for _ in range(B)], np.int32)
            spikes = np.stack([pool_k(data.X_tr[i], int(k), rng) for i, k in zip(idx, ks)])
            spikes_k1 = np.stack([pool_k(data.X_tr[i], 1, rng) for i in idx])
            spikes_k9 = data.X_tr[idx].astype(np.float32).mean(1)

            xb = torch.from_numpy(spikes.astype(np.float32)).to(device)
            x1 = torch.from_numpy(spikes_k1.astype(np.float32)).to(device)
            x9 = torch.from_numpy(spikes_k9.astype(np.float32)).to(device)
            labels = torch.from_numpy(idx.astype(np.int64)).to(device)

            zb = model.encode_brain(xb)
            scale = model.logit_scale.exp().clamp(1.0, 40.0)
            logits_b = zb @ Z_img.detach().T * scale
            loss_b = F.cross_entropy(logits_b, labels)

            z1 = model.encode_brain(x1)
            z9 = model.encode_brain(x9)
            loss_mv = 1.0 - (z1 * z9.detach()).sum(-1).mean()
            loss = loss_b + 0.2 * loss_mv

            if epoch >= 31:
                imgs = torch.from_numpy(data.I_tr[idx]).to(device)
                zi = model.encode_img(imgs)
                loss = loss + 0.5 * (
                    F.cross_entropy(zb @ zi.T * scale, torch.arange(B, device=device))
                    + F.cross_entropy(zi @ zb.detach().T * scale, torch.arange(B, device=device))
                )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))

        sched.step()
        mean_loss = float(np.mean(losses)) if losses else float("nan")

        if epoch % 10 == 0 or epoch == 1:
            with torch.no_grad():
                Z_eval = encode_all_images(model, data.I_tr, device)
            sp2 = np.stack(
                [pool_k(data.X_s2[i, : int(data.n_s2[i])], int(data.n_s2[i]), rng) for i in range(2408)]
            )
            L2 = clip_logits(model, sp2, Z_eval, device)
            y2l = np.array([g2local[int(g)] for g in data.y_s2], np.int64)
            tops = topk_acc(L2, y2l)
            # train top1 diagnostic
            with torch.no_grad():
                sp_tr = data.X_tr[:512].astype(np.float32).mean(1)
                Lt = clip_logits(model, sp_tr, Z_eval, device)
                tr1 = topk_acc(Lt, np.arange(512))["top1"]
            log(
                f"epoch {epoch}/{EPOCHS} loss={mean_loss:.4f} "
                f"train512_top1={tr1*100:.1f}% Val-S2 top1={tops['top1']*100:.1f}% top20={tops['top20']*100:.1f}%"
            )
        elif epoch % 5 == 0:
            log(f"epoch {epoch}/{EPOCHS} loss={mean_loss:.4f}")

    with torch.no_grad():
        Z_img = encode_all_images(model, data.I_tr, device)
    torch.save({"model": model.state_dict(), "y_ids": data.y_ids}, OUT / "spike_clip.pt")

    pack = fit_exp03_fold0(data, pictures, device)
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S_full = load_S()
    # stamp memo pairs
    for (i, j), v in list(memo._dict.items()):
        if i < 2748 and j < 2748:
            S_full[i, j] = max(S_full[i, j], float(v))
    np.fill_diagonal(S_full, 100.0)

    log("EVAL…")
    rng = np.random.default_rng(1)
    sp2 = np.stack([pool_k(data.X_s2[i, : int(data.n_s2[i])], int(data.n_s2[i]), rng) for i in range(2408)])
    sp3 = data.X_s3.astype(np.float32)

    L_clip_s2 = clip_logits(model, sp2, Z_img, device)
    L_clip_s3 = clip_logits(model, sp3, Z_img, device)
    L_e03_s2 = exp03_logits(pack, sp2, device, g2local)
    L_e03_s3 = exp03_logits(pack, sp3, device, g2local)

    def fuse(a, b):
        return 0.5 * row_zscore(a) + 0.5 * row_zscore(b)

    rows = []
    # Exact-OCF MBR on S2; soft_mbr (hybrid Exact-OCF S) on S3 for wall-clock
    for arm, Ls2, Ls3 in (
        ("spike_clip", L_clip_s2, L_clip_s3),
        ("fuse_0.5_exp03", fuse(L_e03_s2, L_clip_s2), fuse(L_e03_s3, L_clip_s3)),
        ("exp03_solo", L_e03_s2, L_e03_s3),
    ):
        for slot, L, y, floor, exact in (
            ("S2/m1", Ls2, data.y_s2, EXP03_S2, True),
            ("S3/m1", Ls3, data.y_s3, EXP03_S3, False),
        ):
            ocf, tops = score_arm(
                L, y, classes_global, g2local, S_full, memo, bin_pics, use_exact=exact
            )
            rows.append(
                {
                    "arm": arm,
                    "slot": slot,
                    "top1": tops["top1"],
                    "top20": tops["top20"],
                    "ocf": ocf,
                    "delta_vs_exp03": ocf - floor,
                    "decode": "exact_mbr" if exact else "soft_mbr_hybridS",
                }
            )
            log(
                f"{arm:16s} | {slot} | Top-1={tops['top1']*100:5.1f}% Top-20={tops['top20']*100:5.1f}% "
                f"OCF={ocf:.2f} Δ={ocf-floor:+.2f}"
            )

    memo.save()
    s2_scores = [r for r in rows if r["slot"] == "S2/m1" and r["arm"] in ("spike_clip", "fuse_0.5_exp03")]
    best = max(s2_scores, key=lambda r: (r["ocf"], r["top1"]))
    ocf_s2, top1_s2 = best["ocf"], best["top1"]
    if ocf_s2 >= 29.0 or top1_s2 >= 0.18:
        verdict = "PASS_ENGINE2"
    elif ocf_s2 >= 27.5:
        verdict = "PARTIAL"
    else:
        verdict = "KILL"

    summary = {
        "verdict": verdict,
        "allow_kaggle_submit": False,
        "best_s2": best,
        "rows": rows,
        "brain_params": n_b,
        "img_params": n_i,
        "elapsed_s": time.perf_counter() - t0,
        "ref_exp03": {"S2/m1": EXP03_S2, "S3/m1": EXP03_S3},
        "ref_exp10_mt_s2": 27.45,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    print("\n=== ENGINE2 RESULT ===")
    print(f"{'arm':16s} | {'slot':6s} | {'Top-1':>6s} | {'Top-20':>6s} | {'OCF':>7s} | delta_vs_exp03")
    for r in rows:
        print(
            f"{r['arm']:16s} | {r['slot']:6s} | {r['top1']*100:5.1f}% | {r['top20']*100:5.1f}% | "
            f"{r['ocf']:7.2f} | {r['delta_vs_exp03']:+.2f}"
        )
    print(f"Verdict: {verdict} (best S2/m1 OCF={ocf_s2:.2f} Top-1={top1_s2*100:.1f}%) ALLOW_KAGGLE_SUBMIT=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
