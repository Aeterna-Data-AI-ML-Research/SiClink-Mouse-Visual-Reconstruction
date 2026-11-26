#!/usr/bin/env python3
"""Engine 1 runner: mice1 Fold-0 Val-S1 flow-matching U-Net (isolated).

ALLOW_KAGGLE_SUBMIT=False. No packaging / no other mice/tasks/folds.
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
from PIL import Image

from siclink.autoresearch.closed_set_cv import pick_device
from siclink.engine1_s1_flow import (
    EMA,
    FlowUNet,
    apply_crop_binary,
    binarize_float,
    count_params,
    euler_sample,
    exact_ocf_medoid,
    load_mice1_fold0_engine1,
    pool_spikes,
    tune_theta,
)
from siclink.features import load_pictures
from siclink.metrics import eval_ocf_uint8
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root
from siclink.postprocess import binarize_glyphs

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "engine1_s1_flow"
EXP03_S1_FLOOR = 19.87
EPOCHS = 150
BS = 16
LR = 2e-4
SEED = 0


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def sample_batch(data, rng: np.random.Generator, device):
    idx = rng.choice(len(data.y_ids), size=BS, replace=False)
    ks = np.array([rng.choice([4, 8, 9]) for _ in range(BS)], np.int32)
    spikes = []
    for i, k in zip(idx, ks):
        spikes.append(pool_spikes(data.X_tr[i], 9, int(k), rng))
    x = torch.from_numpy(np.stack(spikes).astype(np.float32)).to(device)
    y = torch.from_numpy(data.Y_tr[idx]).to(device)
    log_k = torch.from_numpy(np.log(ks.astype(np.float32))).to(device)
    return x, y, log_k


@torch.no_grad()
def eval_val_subset(model, data, device, theta: float, n: int = 32, k_medoid: int = 1):
    rng = np.random.default_rng(2)
    idx = rng.choice(340, size=min(n, 340), replace=False)
    preds, gts = [], []
    for i in idx:
        r = int(data.n_rep_va[i])
        k_pool = min(8, r)
        sp = pool_spikes(data.X_va[i], r, k_pool, rng)
        spikes = torch.from_numpy(sp[None].astype(np.float32)).to(device)
        log_k = torch.tensor([math.log(float(k_pool))], device=device)
        samp = euler_sample(model, spikes, log_k, steps=20, n_samples=k_medoid)
        u8s = np.stack([binarize_float(samp[j, 0].cpu().numpy(), theta) for j in range(k_medoid)])
        pred = exact_ocf_medoid(u8s) if k_medoid > 1 else u8s[0]
        gt = apply_crop_binary((data.Y_va[i, 0] * 255).astype(np.uint8))
        preds.append(pred)
        gts.append(gt)
    sc = eval_ocf_uint8(np.stack(preds), np.stack(gts), device="cpu")
    ink = float(np.mean([(p >= 128).mean() for p in preds]))
    return float(sc.mean()), ink


@torch.no_grad()
def predict_all_val(model, data, device, theta: float, k_medoid: int):
    rng = np.random.default_rng(3)
    preds = []
    for i in range(340):
        r = int(data.n_rep_va[i])
        k_pool = min(8, r)
        sp = pool_spikes(data.X_va[i], r, k_pool, rng)
        spikes = torch.from_numpy(sp[None].astype(np.float32)).to(device)
        log_k = torch.tensor([math.log(float(k_pool))], device=device)
        samp = euler_sample(model, spikes, log_k, steps=20, n_samples=k_medoid)
        u8s = np.stack([binarize_float(samp[j, 0].cpu().numpy(), theta) for j in range(k_medoid)])
        pred = exact_ocf_medoid(u8s) if k_medoid > 1 else u8s[0]
        preds.append(pred)
        if (i + 1) % 40 == 0:
            log(f"  infer {i+1}/340 K={k_medoid}")
    return np.stack(preds)


def save_grid(preds: np.ndarray, gts: np.ndarray, path: Path, n: int = 16):
    rng = np.random.default_rng(0)
    idx = rng.choice(len(preds), size=n, replace=False)
    rows = []
    for i in idx:
        gt = gts[i]
        pr = preds[i]
        pair = np.concatenate([gt, pr], axis=1)
        rows.append(pair)
    grid = np.concatenate(rows, axis=0)
    Image.fromarray(grid).save(path)


def main() -> int:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    log("Engine1 S1 flow start ALLOW_KAGGLE_SUBMIT=False mice1 Fold-0 Val-S1 only")

    device = pick_device()
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    pictures = binarize_glyphs(load_pictures(root))

    log("DATA prep…")
    data = load_mice1_fold0_engine1(root, pictures)
    assert data.X_tr.shape == (2408, 9, 134, 50), data.X_tr.shape
    assert data.Y_tr.shape == (2408, 1, 64, 64)
    assert len(data.va_ids) == 340
    log(f"  X_tr={data.X_tr.shape} X_va={data.X_va.shape} sta={data.sta.shape}")

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = FlowUNet(n_units=134, width=64).to(device)
    model.set_sta(data.sta)
    n_params = count_params(model)
    assert n_params >= 100_000, n_params
    log(f"  model params={n_params:,} device={device}")
    ema = EMA(model, decay=0.999)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    rng = np.random.default_rng(SEED)

    loss_hist = []
    best_loss = float("inf")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        losses = []
        steps = max(1, 2408 // BS)
        for _ in range(steps):
            spikes, y, log_k = sample_batch(data, rng, device)
            noise = torch.randn_like(y)
            t = torch.rand(BS, device=device)
            # x_t = (1-t)*noise + t*y ; v = y - noise
            t_b = t.view(BS, 1, 1, 1)
            x_t = (1.0 - t_b) * noise + t_b * y
            v_tgt = y - noise
            v_pred = model(x_t, t, spikes, log_k)
            loss = F_mse(v_pred, v_tgt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model)
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses))
        loss_hist.append(mean_loss)
        best_loss = min(best_loss, mean_loss)

        if not math.isfinite(mean_loss):
            log(f"epoch {epoch} NaN loss — ABORT")
            break
        if epoch == 25:
            window = loss_hist[:25]
            if max(window) - min(window) < 1e-4:
                log(f"epoch 25 flat loss — ABORT")
                break

        if epoch % 25 == 0 or epoch == 1:
            # EMA weights for val peek
            backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
            ema.copy_to(model)
            ocf32, ink32 = eval_val_subset(model, data, device, theta=0.5, n=32, k_medoid=1)
            model.load_state_dict(backup)
            log(f"epoch {epoch}/{EPOCHS} loss={mean_loss:.4f} val32_ocf≈{ocf32:.2f} ink={ink32:.3f}")
        elif epoch % 5 == 0:
            log(f"epoch {epoch}/{EPOCHS} loss={mean_loss:.4f}")

    # Final EMA
    ema.copy_to(model)
    model.eval()
    torch.save({"model": model.state_dict(), "sta": data.sta, "params": n_params}, OUT / "ema.pt")

    log("tune theta on 100 train calib…")
    theta = tune_theta(model, data, device)
    log(f"  theta*={theta}")

    log("infer Val-S1 K=1…")
    pred_k1 = predict_all_val(model, data, device, theta, k_medoid=1)
    log("infer Val-S1 K=8 medoid…")
    pred_k8 = predict_all_val(model, data, device, theta, k_medoid=8)

    gt = np.stack([apply_crop_binary((data.Y_va[i, 0] * 255).astype(np.uint8)) for i in range(340)])
    ocf_k1 = eval_ocf_uint8(pred_k1, gt, device="cpu")
    ocf_k8 = eval_ocf_uint8(pred_k8, gt, device="cpu")
    mean_k1 = float(ocf_k1.mean())
    mean_k8 = float(ocf_k8.mean())
    ink = float(np.mean([(p >= 128).mean() for p in pred_k8]))
    save_grid(pred_k8, gt, OUT / "val_s1_grid.png", n=16)

    if mean_k8 >= 26.0:
        verdict = "PASS_ENGINE1"
    elif mean_k8 >= 22.0:
        verdict = "PARTIAL"
    else:
        verdict = "KILL"

    summary = {
        "verdict": verdict,
        "allow_kaggle_submit": False,
        "scope": "mice1 Fold-0 Val-S1 n=340",
        "mean_ocf_k1": mean_k1,
        "mean_ocf_k8_medoid": mean_k8,
        "exp03_floor": EXP03_S1_FLOOR,
        "delta_vs_floor": mean_k8 - EXP03_S1_FLOOR,
        "mean_ink_k8": ink,
        "theta": theta,
        "n_params": n_params,
        "epochs_ran": len(loss_hist),
        "loss_hist_tail": loss_hist[-5:],
        "elapsed_s": time.perf_counter() - t0,
        "grid": str(OUT / "val_s1_grid.png"),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(OUT / "val_preds.npz", pred_k1=pred_k1, pred_k8=pred_k8, gt=gt, ocf_k1=ocf_k1, ocf_k8=ocf_k8)

    print("\n=== ENGINE1 RESULT ===")
    print(f"Val-S1 Mean OCF K=1={mean_k1:.2f}  K=8_medoid={mean_k8:.2f}  vs exp03 floor {EXP03_S1_FLOOR}")
    print(f"Mean ink K=8={ink:.4f} (need 0.14–0.25)  grid={OUT / 'val_s1_grid.png'}")
    print(f"Verdict: {verdict}  ALLOW_KAGGLE_SUBMIT=False")
    return 0


def F_mse(a, b):
    return torch.mean((a - b) ** 2)


if __name__ == "__main__":
    raise SystemExit(main())
