#!/usr/bin/env python3
"""Time-boxed Official example/ DDPM Fold-0 audit with K=1 vs K=8 OCF-medoid.

Trains per-mouse session models on Fold-0 train sessions only (leak-free).
ALLOW_KAGGLE_SUBMIT=False.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sources" / "participant_package_en"))

from example.model import build_model, diffusion_scheduler, sample_images, training_loss  # noqa: E402
from src.dataloader import load_blocks  # noqa: E402
from src.spike_counts import count_spikes  # noqa: E402
from siclink.features import load_pictures  # noqa: E402
from siclink.metrics import equal_mean  # noqa: E402
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths  # noqa: E402
from siclink.postprocess import binarize_glyphs  # noqa: E402
from siclink.validation import build_fold_protocol  # noqa: E402

assert ALLOW_KAGGLE_SUBMIT is False
EMA_DECAY = 0.999


def ocf_cuda(pred_u8, gt_u8, batch_size=64):
    from src.ocf.score import score

    return np.asarray(
        score(pred_u8.astype(np.float32) / 255.0, (gt_u8 >= 128).astype(np.float32), device="cuda", batch_size=batch_size),
        dtype=np.float32,
    )


def train_group(counts, labels, images, device, epochs, bs):
    ds = TensorDataset(torch.from_numpy(counts.astype(np.float32)), torch.from_numpy(labels.astype(np.int64)))
    loader = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=len(ds) > bs)
    model = build_model(counts.shape[1]).to(device, memory_format=torch.channels_last)
    ema = deepcopy(model).eval().requires_grad_(False)
    sched = diffusion_scheduler()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
    img_bank = torch.from_numpy(images.astype(np.float32))[:, None].to(device)
    for ep in range(1, epochs + 1):
        model.train()
        total = 0.0
        for sp, yi in loader:
            sp = sp.to(device)
            imgs = img_bank[yi].div(127.5).sub_(1)
            opt.zero_grad(set_to_none=True)
            loss = training_loss(model, sched, imgs, sp)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for a, p in zip(ema.parameters(), model.parameters()):
                    a.lerp_(p, 1 - EMA_DECAY)
            total += float(loss.detach()) * len(sp)
        print(f"    ep{ep} loss={total/len(ds):.4f}", flush=True)
    return ema, sched


@torch.inference_mode()
def sample_k(model, sched, spikes, device, k=1, seed=0):
    # spikes: (N, F) numpy; sample_images already returns float images in [0, 1]
    outs = []
    for ki in range(k):
        g = torch.Generator(device=device).manual_seed(seed + 17 * ki)
        x = sample_images(model, sched, torch.from_numpy(spikes).to(device), g)
        u8 = (x[:, 0].float().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        outs.append(u8)
    return np.stack(outs, 0)  # (K, N, 64, 64)


def medoid_select(samples_k: np.ndarray) -> np.ndarray:
    """Pick per-item sample maximizing mean OCF to other K-1 samples."""
    k, n, _, _ = samples_k.shape
    if k == 1:
        return samples_k[0]
    chosen = np.empty((n, 64, 64), np.uint8)
    for i in range(n):
        sims = []
        for a in range(k):
            pred = np.repeat(samples_k[a, i][None], k, 0)
            gt = samples_k[:, i]
            sims.append(float(ocf_cuda(pred, gt).mean()))
        chosen[i] = samples_k[int(np.argmax(sims)), i]
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", action="store_true", default=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--max-s2", type=int, default=800)
    ap.add_argument("--max-s3", type=int, default=800)
    ap.add_argument("--k", type=int, default=8)
    args = ap.parse_args()
    assert ALLOW_KAGGLE_SUBMIT is False

    paths = load_paths(ROOT)
    root = paths.official if (paths.official / "catalog.json").exists() else Path("data/official_dataset")
    out = paths.runs / "example_ddpm_fold0"
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    proto = build_fold_protocol(root, fold=0, seed=0)
    pics = load_pictures(root)
    bin_pics = binarize_glyphs(pics)
    print(f"device={device} held={proto['heldout_session']}", flush=True)

    # Official SpikeBlock train loaders (has sample_rate_hz); Fold-0 session holdout
    official_train = list(load_blocks(root, split="train"))
    held = proto["heldout_session"]
    models = {}
    t0 = time.perf_counter()
    for mouse in ("mice1", "mice2"):
        rows_c, rows_y = [], []
        fit_targets = {int(it["target"]) for it in proto["train_fit"] if it["mouse"] == mouse}
        for block in official_train:
            if block.mouse != mouse or block.session == held:
                continue
            counts = count_spikes(block, bin_ms=50)
            mask = np.array([int(t) in fit_targets for t in block.targets], dtype=bool)
            rows_c.append(counts[mask])
            rows_y.append(np.asarray(block.targets)[mask].astype(np.int64))
        C = np.concatenate(rows_c)
        Y = np.concatenate(rows_y)
        print(f"train {mouse} n={len(C)} F={C.shape[1]}", flush=True)
        ema, sched = train_group(C, Y, pics, device, args.epochs, args.bs)
        models[mouse] = (ema, sched, C.shape[1])

    # Map (mouse, session) -> official SpikeBlock for val spike vectors
    official_by_ms = {(b.mouse, b.session): b for b in official_train}

    results = {"allow_kaggle_submit": False, "epochs": args.epochs, "modes": {}}
    for mode, k in (("k1", 1), ("k8_medoid", args.k)):
        scores = {"S1": [], "S2": [], "S3": []}
        for tname, items_all, nmax in (
            ("S1", proto["val_s1"], 680),
            ("S2", proto["val_s2"], args.max_s2),
            ("S3", proto["val_s3"], args.max_s3),
        ):
            for mouse in ("mice1", "mice2"):
                items = [it for it in items_all if it["mouse"] == mouse]
                rng = np.random.default_rng(0 if mouse == "mice1" else 1)
                take = min(len(items), nmax // 2)
                if len(items) > take:
                    items = [items[i] for i in rng.choice(len(items), take, replace=False)]
                spikes = []
                y = []
                # precompute counts per official block once
                count_cache = {}
                for it in items:
                    vecs = []
                    for m in it["members"]:
                        key = (m.mouse, m.session) if hasattr(m, "mouse") else tuple(m.block_key.split("/"))
                        # SampleRef has block_key like mice1/session4
                        if isinstance(m.block_key, str):
                            mouse_s, sess = m.block_key.split("/")
                            key = (mouse_s, sess)
                        if key not in count_cache:
                            count_cache[key] = count_spikes(official_by_ms[key], bin_ms=50)
                        # heldout session may not be in train loaders — load from proto via official all
                        vecs.append(count_cache[key][m.sample_index])
                    spikes.append(np.mean(np.stack(vecs), 0))
                    y.append(int(it["target"]))
                spikes = np.stack(spikes).astype(np.float32)
                y = np.asarray(y)
                ema, sched, fdim = models[mouse]
                assert spikes.shape[1] == fdim
                samples = sample_k(ema, sched, spikes, device, k=k, seed=123)
                pred = medoid_select(samples) if k > 1 else samples[0]
                sc = ocf_cuda(pred, bin_pics[y])
                scores[tname].extend(sc.tolist())
                print(f"  {mode} {mouse} {tname} OCF={sc.mean():.2f} n={len(sc)}", flush=True)
        em = equal_mean(float(np.mean(scores["S1"])), float(np.mean(scores["S2"])), float(np.mean(scores["S3"])))
        results["modes"][mode] = {
            "S1": float(np.mean(scores["S1"])),
            "S2": float(np.mean(scores["S2"])),
            "S3": float(np.mean(scores["S3"])),
            "equal_mean": em,
            "n": {t: len(scores[t]) for t in scores},
        }
        print(f"{mode} EM={em:.3f}", flush=True)

    results["elapsed_sec"] = time.perf_counter() - t0
    (out / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
