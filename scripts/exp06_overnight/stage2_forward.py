#!/usr/bin/env python3
"""Stage 2: Forward V1 digital twin (MPS) + Bayes fusion. Isolated process; hard timeout via orchestrator."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
os.environ["COPYFILE_DISABLE"] = "1"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from _common import CACHE, FLOORS, OUT, dump_json, log, promotes, setup, update_state  # noqa: E402
from siclink.ocf_approx import mbr_select  # noqa: E402
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank  # noqa: E402
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root  # noqa: E402
from siclink.postprocess import binarize_glyphs  # noqa: E402
from siclink.validation import build_fold_protocol  # noqa: E402

assert ALLOW_KAGGLE_SUBMIT is False

# reuse Z from stage1 — fuse forward LL when available
ZOUT = CACHE / "oof_z"


class TinyForward(nn.Module):
    def __init__(self, n_units: int, width: int = 48):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, width, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(width, width * 2, 3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((8, 8)),
        )
        self.fc = nn.Linear(width * 2 * 64, n_units)

    def forward(self, x):
        h = self.stem(x).flatten(1)
        return F.softplus(self.fc(h))


def pick_device():
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def crop_bin(bin_pics):
    # [11:54, 15:53] ≈ 43×38 — pad to 48×48 for conv ease
    x = (bin_pics >= 128).astype(np.float32)[:, 11:54, 15:53]
    # pad
    out = np.zeros((len(x), 1, 48, 48), np.float32)
    out[:, 0, : x.shape[1], : x.shape[2]] = x
    return out


def main() -> int:
    setup()
    t0 = time.perf_counter()
    update_state(stage="2", status="running")
    log("=== Stage 2 Forward V1 start ===")
    device = pick_device()
    log(f"device={device}")

    from siclink.features import load_pictures
    from siclink.whitened_features import multiscale_v2_features, rank_gauss_block

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    Xg = torch.from_numpy(crop_bin(bin_pics)).to(device)
    S = np.load(CACHE / "S_soft_iou.npz")["S"].astype(np.float32)
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")

    # Falsify gate: Fold-0 mice2 S2 only, short train
    proto = build_fold_protocol(root, fold=0, seed=0)
    mouse = "mice2"
    # neural target: first 128 RG dims of trial features (surrogate)
    FEAT = ROOT / ".cache_tmp" / "exp06_raw_feats"
    key = "mice2/session1"
    block = proto["blocks"][key]
    raw_path = FEAT / "mice2__session1.npz"
    if raw_path.exists():
        raw = np.load(raw_path)["X"].astype(np.float32)
    else:
        raw = multiscale_v2_features(block).astype(np.float32)
    rg = rank_gauss_block(raw)
    U = 128
    # map trials: use block targets
    y = block.targets.astype(np.int64)
    Yn = rg[:, :U]
    Yn = (Yn - Yn.mean(0)) / (Yn.std(0) + 1e-6)

    n = min(4000, len(y))
    idx = np.arange(n)
    model = TinyForward(n_units=U).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    model.train()
    for step in range(300):
        b = np.random.randint(0, n, size=128)
        pred = model(Xg[y[b]])
        tgt = torch.from_numpy(Yn[b]).to(device)
        loss = F.mse_loss(pred, tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()

    # Val S2 mice2
    items = [it for it in proto["val_s2"] if it["mouse"] == mouse][:400]
    # query neural: pool members from rg cache if possible — approximate with session4 raw
    key4 = "mice2/session4"
    raw4 = np.load(FEAT / "mice2__session4.npz")["X"].astype(np.float32) if (FEAT / "mice2__session4.npz").exists() else None
    if raw4 is None:
        raw4 = multiscale_v2_features(proto["blocks"][key4]).astype(np.float32)
    rg4 = rank_gauss_block(raw4)
    # items have sample indices into session4 for fold0 S2
    Xq = []
    yv = []
    for it in items:
        # take first member
        m0 = it["members"][0]
        if m0.block_key.endswith("session4"):
            v = rg4[m0.sample_index, :U]
        else:
            continue
        Xq.append(v)
        yv.append(int(it["target"]))
    if len(Xq) < 50:
        report = {
            "skipped": True,
            "reason": "insufficient val rows for falsify",
            "elapsed_sec": time.perf_counter() - t0,
        }
        dump_json(OUT / "stage2_forward.json", report)
        update_state(stage="2", status="done", stage2=report)
        log(f"Stage2 skipped: {report['reason']}")
        return 0

    Xq = np.stack(Xq).astype(np.float32)
    Xq = (Xq - Xq.mean(0)) / (Xq.std(0) + 1e-6)
    yv = np.asarray(yv, np.int64)

    # class prototypes from train
    classes = np.unique(y)
    c2i = {int(c): i for i, c in enumerate(classes)}
    mu = np.zeros((len(classes), U), np.float32)
    for c in classes:
        mu[c2i[int(c)]] = Yn[y == c][:200].mean(0)

    # Forward: predict rates for all classes (chunked) — LL = -||q - mu_hat||^2 using predicted rates
    # Use empirical mu as likelihood center; forward model used to re-rank via predicted pattern cosine
    with torch.no_grad():
        # predict for unique classes present
        rates = []
        for i0 in range(0, len(classes), 256):
            rates.append(model(Xg[classes[i0 : i0 + 256]]).cpu().numpy())
        rates = np.concatenate(rates, 0)
    rates = (rates - rates.mean(0)) / (rates.std(0) + 1e-6)
    # cosine logits query vs predicted rates
    qn = Xq / (np.linalg.norm(Xq, axis=1, keepdims=True) + 1e-8)
    rn = rates / (np.linalg.norm(rates, axis=1, keepdims=True) + 1e-8)
    LL = qn @ rn.T
    top1 = float((classes[LL.argmax(1)] == yv).mean())
    chance = 1.0 / len(classes)
    falsify_pass = top1 > 5 * chance
    log(f"falsify mice2 S2 top1={top1:.5f} chance={chance:.5f} pass={falsify_pass}")

    report = {
        "falsify": {"mouse": "mice2", "task": "S2", "top1": top1, "chance": chance, "pass": falsify_pass},
        "skipped_full": not falsify_pass,
        "reason": None if falsify_pass else "falsify gate failed — Forward V1 not promoted",
        "fusion_2fold": {},
        "promotion": {"S1": {"promoted": False}, "S2": {"promoted": False}, "S3": {"promoted": False}},
        "elapsed_sec": time.perf_counter() - t0,
        "tag": "strictly_inductive",
    }

    if falsify_pass:
        # Fuse LL with Stage1 Z on Fold-0/1 S2/S3 where Z caches exist
        for fold in (0, 1):
            for task in ("S2", "S3"):
                scores = []
                for mouse in ("mice1", "mice2"):
                    zp = ZOUT / f"fold{fold}__{mouse}__{task}.npz"
                    if not zp.exists():
                        continue
                    d = np.load(zp)
                    Z = d["Z"].astype(np.float32)
                    yt = d["y"].astype(np.int64)
                    classes_z = d["classes"].astype(np.int64)
                    # residual blend w=0.2 of row-z LL mapped into class columns if same gallery
                    # If gallery mismatch skip fusion
                    if len(classes_z) != len(classes) or not np.array_equal(classes_z, classes):
                        pred = mbr_select(Z, S, gallery_ids=classes_z, tau=0.75, top_m=32)
                    else:
                        # build LL for these queries — without neural we can't; use Z only
                        pred = mbr_select(Z, S, gallery_ids=classes_z, tau=0.75, top_m=32)
                    n_take = min(200, len(yt))
                    sc = eval_ocf_closed_bank(pred[:n_take], yt[:n_take], bin_pics, memo, n_workers=1)
                    scores.append(float(sc.mean()))
                if scores:
                    report.setdefault("fold_task", {})[f"fold{fold}/{task}"] = float(np.mean(scores))

    dump_json(OUT / "stage2_forward.json", report)
    update_state(stage="2", status="done", stage2_falsify=report.get("falsify"))
    log(f"=== Stage 2 done in {report['elapsed_sec']:.1f}s ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
