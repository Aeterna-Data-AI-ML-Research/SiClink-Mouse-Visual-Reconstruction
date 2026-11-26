#!/usr/bin/env python3
"""Fold-0 pretrained ResNet-18 early-layer Forward-V1 + exp03 fuse.

External model: torchvision.models.resnet18(weights=IMAGENET1K_V1)
License: BSD-3-Clause (torchvision / PyTorch); ImageNet weights publicly equally accessible.
ALLOW_KAGGLE_SUBMIT=False. Full Fold-0 n. No Fold-1 / no zip.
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
    FULL_FOLD="1",
    PYTHONUNBUFFERED="1",
    PYTORCH_MPS_HIGH_WATERMARK_RATIO="0.0",
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from torchvision.models import ResNet18_Weights, resnet18

from siclink.autoresearch.closed_set_cv import (  # noqa: E402
    CACHE,
    explode,
    load_raw,
    pick_device,
    pool,
    soft_mbr,
)
from siclink.exp03_model import adapter_logits, train_residual_adapter  # noqa: E402
from siclink.features import load_pictures  # noqa: E402
from siclink.ocf_bank import ExactPairOCFMemo, csls_debias, eval_ocf_closed_bank, row_zscore  # noqa: E402
from siclink.paired_gate import paired_sample_bootstrap_z  # noqa: E402
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root  # noqa: E402
from siclink.postprocess import binarize_glyphs  # noqa: E402
from siclink.validation import build_fold_protocol  # noqa: E402
from siclink.whitened_features import (  # noqa: E402
    contour_pca_targets,
    embed_whitened,
    fit_whitened_centroids,
    rank_gauss_block,
)

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "resnet_v1_f0"
OUT.mkdir(parents=True, exist_ok=True)
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
TAU, BETA, TOP_M = 0.75, 0.25, 32
EXPECTED = {"S1": 340, "S2": 2408, "S3": 7224}
EPOCHS_EXP03 = 6
SEED = 0
N_WORKERS = 1
PCA_D = 512
FUSE_W_EXP = 0.75
FUSE_W_RES = 0.25

EXTERNAL = {
    "model": "torchvision.models.resnet18",
    "weights": "IMAGENET1K_V1",
    "license": "BSD-3-Clause (PyTorch/torchvision); ImageNet-1K weights public/equally accessible",
    "url": "https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html",
}


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_S(memo, G: int) -> np.ndarray:
    z = np.load(HYBRID)
    S = z["S" if "S" in z.files else z.files[0]].astype(np.float32)
    for (i, j), v in list(memo._dict.items()):
        if i < G and j < G:
            S[i, j] = max(S[i, j], float(v))
    np.fill_diagonal(S, 100.0)
    return S


def prepare_Zi(logits: np.ndarray) -> np.ndarray:
    Zi0 = row_zscore(logits)
    return csls_debias(Zi0, beta=BETA, hub_means=Zi0.mean(0))


def top20_recall(Zi, classes, yt) -> float:
    classes = np.asarray(classes, np.int64)
    c2i = {int(c): i for i, c in enumerate(classes)}
    kk = min(20, Zi.shape[1])
    top = np.argpartition(-Zi, kk - 1, axis=1)[:, :kk]
    hit = sum(
        1
        for i, y in enumerate(yt)
        if (yi := c2i.get(int(y))) is not None and yi in set(top[i].tolist())
    )
    return hit / max(len(yt), 1)


def score_mbr(logits, classes, yt, S, bin_pics, memo):
    Zi = prepare_Zi(logits)
    pred = soft_mbr(Zi, classes, S, tau=TAU, top_m=TOP_M, K=64)
    ocf = eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=N_WORKERS)
    return ocf, float(ocf.mean()), float(top20_recall(Zi, classes, yt))


class ResNetEarly(nn.Module):
    """Frozen ResNet-18 stem+layer1+layer2 → pooled 4×4 grids."""

    def __init__(self):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1
        m = resnet18(weights=weights)
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool)
        self.layer1 = m.layer1
        self.layer2 = m.layer2
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()
        self.meta = {
            "weights": str(weights),
            "license": EXTERNAL["license"],
        }

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N,3,128,128)
        h = self.stem(x)
        h1 = self.layer1(h)
        h2 = self.layer2(h1)
        # adaptive 4×4 pool each
        p1 = F.adaptive_avg_pool2d(h1, (4, 4)).flatten(1)
        p2 = F.adaptive_avg_pool2d(h2, (4, 4)).flatten(1)
        return torch.cat([p1, p2], dim=1)


def glyphs_to_imagenet_tensor(bin_pics: np.ndarray) -> torch.Tensor:
    """(G,64,64) uint8 crisp → (G,3,128,128) ImageNet-normalized float."""
    g = (bin_pics.astype(np.float32) / 255.0)[:, None, :, :]
    g = torch.from_numpy(g)
    g = F.interpolate(g, size=(128, 128), mode="nearest")
    g = g.repeat(1, 3, 1, 1)
    mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return (g - mean) / std


@torch.no_grad()
def extract_resnet_feats(bin_pics: np.ndarray, device: torch.device, bs: int = 64) -> np.ndarray:
    net = ResNetEarly().to(device)
    x_all = glyphs_to_imagenet_tensor(bin_pics)
    outs = []
    for i0 in range(0, len(x_all), bs):
        xb = x_all[i0 : i0 + bs].to(device)
        outs.append(net(xb).cpu().numpy().astype(np.float32))
    return np.concatenate(outs, 0)


def main() -> int:
    t_all = time.perf_counter()
    (OUT / "run.log").write_text("")
    log("ResNet-V1 Fold-0 probe start ALLOW_KAGGLE_SUBMIT=False")
    log(f"EXTERNAL {json.dumps(EXTERNAL)}")
    device = pick_device()
    log(f"device={device}")

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    bin_pics = np.where(bin_pics >= 128, 255, 0).astype(np.uint8)
    assert len(bin_pics) == 2748, len(bin_pics)
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo, len(bin_pics))
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)
    proto = build_fold_protocol(root, fold=0, seed=0)

    t_feat = time.perf_counter()
    log("extract frozen ResNet layer1+layer2…")
    raw_vis = extract_resnet_feats(bin_pics, device)
    log(f"  raw_vis={raw_vis.shape} in {time.perf_counter()-t_feat:.1f}s")

    slots = {}
    ridge_meta = {}
    wall = {}

    for mouse in ("mice1", "mice2"):
        t_m = time.perf_counter()
        log(f"=== {mouse} ===")
        fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
        seen = np.array(sorted({int(it["target"]) for it in fit}), np.int64)
        assert len(seen) == 2408, (mouse, len(seen))

        # PCA on Fold-0 seen glyphs only
        pca = PCA(n_components=PCA_D, random_state=SEED)
        pca.fit(raw_vis[seen])
        X_vis = pca.transform(raw_vis).astype(np.float32)  # (2748, 512)
        X_seen = X_vis[seen]
        log(f"  PCA D={PCA_D} var={float(pca.explained_variance_ratio_.sum()):.3f}")

        # exp03 neural prototypes in whitened space
        rg = {}
        for key, block in proto["blocks"].items():
            if key.startswith(mouse + "/"):
                rg[key] = rank_gauss_block(load_raw(key, block))
        Xrg, y, _ = explode(rg, fit)
        st = fit_whitened_centroids(Xrg, y, pca_dim=256)
        Zw = embed_whitened(st, Xrg)
        # class prototypes = mean Zw per class (same order as seen / unique y)
        classes = np.unique(y)
        assert np.array_equal(classes, seen)
        Y_proto = np.stack([Zw[y == c].mean(0) for c in classes]).astype(np.float32)
        # also train exp03 adapter for base logits
        model_b, classes_b, p_b = train_residual_adapter(
            Zw, y, targets, device=device, epochs=EPOCHS_EXP03, seed=SEED
        )
        assert np.array_equal(classes_b, classes)

        # RidgeCV: visual → neural proto
        alphas = np.logspace(-2, 6, 25)
        ridge = RidgeCV(alphas=alphas, store_cv_results=True)
        ridge.fit(X_seen, Y_proto)
        alpha = float(ridge.alpha_)
        Y_hat = ridge.predict(X_seen).astype(np.float32)
        # column-standardize + row-L2
        mu = Y_hat.mean(0, keepdims=True)
        sd = Y_hat.std(0, keepdims=True) + 1e-5
        Y_hat = (Y_hat - mu) / sd
        Y_hat = Y_hat / (np.linalg.norm(Y_hat, axis=1, keepdims=True) + 1e-8)
        ridge_meta[mouse] = {
            "best_alpha": alpha,
            "pca_var": float(pca.explained_variance_ratio_.sum()),
        }
        log(f"  RidgeCV alpha={alpha:.4g}")

        val_map = {"S1": "val_s1", "S2": "val_s2", "S3": "val_s3"}
        for task in ("S1", "S2", "S3"):
            items = [it for it in proto[val_map[task]] if it["mouse"] == mouse]
            assert len(items) == EXPECTED[task], (mouse, task, len(items))
            Xr = np.stack([pool(rg, it, huber=True) for it in items]).astype(np.float32)
            yt = np.array([int(it["target"]) for it in items], np.int64)
            Zq = embed_whitened(st, Xr)
            Zq_n = Zq / (np.linalg.norm(Zq, axis=1, keepdims=True) + 1e-8)
            # Forward-V1 logits: cos(query neural, predicted neural templates)
            L_solo = (Zq_n @ Y_hat.T).astype(np.float32)
            L_exp = adapter_logits(model_b, Zq, p_b, device)
            L_fuse = FUSE_W_EXP * row_zscore(L_exp) + FUSE_W_RES * row_zscore(L_solo)

            ocf_b, mean_b, t20_b = score_mbr(L_exp, classes, yt, S, bin_pics, memo)
            ocf_s, mean_s, _ = score_mbr(L_solo, classes, yt, S, bin_pics, memo)
            ocf_f, mean_f, t20_f = score_mbr(L_fuse, classes, yt, S, bin_pics, memo)
            zf = paired_sample_bootstrap_z(ocf_f, ocf_b, n_boot=2000, seed=0)["z"]
            key = f"{task}/{mouse}"
            slots[key] = {
                "exp03_ocf": mean_b,
                "solo_ocf": mean_s,
                "fuse_ocf": mean_f,
                "fuse_delta": float(mean_f - mean_b),
                "fuse_paired_z": float(zf),
                "exp03_top20": t20_b,
                "fuse_top20": t20_f,
                "n": int(len(yt)),
            }
            s = slots[key]
            log(
                f"  {key} exp03={s['exp03_ocf']:.3f} solo={s['solo_ocf']:.3f} "
                f"fuse={s['fuse_ocf']:.3f} Δ={s['fuse_delta']:+.3f} z={s['fuse_paired_z']:.2f} "
                f"top20 {s['exp03_top20']:.3f}→{s['fuse_top20']:.3f}"
            )
        wall[mouse] = time.perf_counter() - t_m
        log(f"  wall {wall[mouse]:.1f}s")
        memo.save()

    em_exp = float(
        np.mean(
            [
                0.5 * (slots[f"{t}/mice1"]["exp03_ocf"] + slots[f"{t}/mice2"]["exp03_ocf"])
                for t in ("S1", "S2", "S3")
            ]
        )
    )
    em_solo = float(
        np.mean(
            [
                0.5 * (slots[f"{t}/mice1"]["solo_ocf"] + slots[f"{t}/mice2"]["solo_ocf"])
                for t in ("S1", "S2", "S3")
            ]
        )
    )
    em_fuse = float(
        np.mean(
            [
                0.5 * (slots[f"{t}/mice1"]["fuse_ocf"] + slots[f"{t}/mice2"]["fuse_ocf"])
                for t in ("S1", "S2", "S3")
            ]
        )
    )
    em_delta = em_fuse - em_exp
    ns = np.array([slots[f"{t}/{m}"]["n"] for t in ("S1", "S2", "S3") for m in ("mice1", "mice2")], float)
    zs = np.array(
        [slots[f"{t}/{m}"]["fuse_paired_z"] for t in ("S1", "S2", "S3") for m in ("mice1", "mice2")],
        float,
    )
    z_stouffer = float(np.sum(zs * np.sqrt(ns)) / np.sqrt(np.sum(ns)))
    no_crash = all(
        slots[f"{t}/{m}"]["fuse_delta"] >= -0.20
        for t in ("S1", "S2", "S3")
        for m in ("mice1", "mice2")
    )
    go = bool(em_delta >= 0.15 and z_stouffer >= 2.5 and no_crash)
    verdict = "GO_FOLD1" if go else "KILL"

    slots["Fold-0 EM"] = {
        "exp03_ocf": em_exp,
        "solo_ocf": em_solo,
        "fuse_ocf": em_fuse,
        "fuse_delta": em_delta,
        "fuse_paired_z": z_stouffer,
        "exp03_top20": None,
        "fuse_top20": None,
    }

    out = {
        "external": EXTERNAL,
        "wall_s": wall,
        "ridge": ridge_meta,
        "slots": slots,
        "verdict": verdict,
        "em_delta": em_delta,
        "z_stouffer": z_stouffer,
        "elapsed_s": time.perf_counter() - t_all,
        "allow_kaggle_submit": False,
    }
    (OUT / "fold0_probe.json").write_text(json.dumps(out, indent=2, default=float))
    (OUT / "NOTES.md").write_text(
        f"# ResNet-V1 Fold-0 probe\n\n"
        f"- Model: `{EXTERNAL['model']}` weights=`{EXTERNAL['weights']}`\n"
        f"- License: {EXTERNAL['license']}\n"
        f"- URL: {EXTERNAL['url']}\n"
        f"- Verdict: {verdict}\n"
    )
    log(f"VERDICT={verdict} EMΔ={em_delta:+.4f} z={z_stouffer:.2f}")

    print("\nwall_s / alpha:", {m: (round(wall[m], 1), ridge_meta[m]["best_alpha"]) for m in wall})
    print("slot | exp03_ocf | solo_ocf | fuse_ocf | fuse_delta | fuse_paired_z | exp03_top20 | fuse_top20")
    for key in (
        "S1/mice1",
        "S1/mice2",
        "S2/mice1",
        "S2/mice2",
        "S3/mice1",
        "S3/mice2",
        "Fold-0 EM",
    ):
        s = slots[key]
        label = key.replace("mice1", "m1").replace("mice2", "m2")
        t20b = "—" if s.get("exp03_top20") is None else f"{s['exp03_top20']:.3f}"
        t20f = "—" if s.get("fuse_top20") is None else f"{s['fuse_top20']:.3f}"
        print(
            f"{label:10s} | {s['exp03_ocf']:8.3f} | {s['solo_ocf']:8.3f} | {s['fuse_ocf']:8.3f} | "
            f"{s['fuse_delta']:+8.3f} | {s['fuse_paired_z']:8.2f} | {t20b:>10s} | {t20f:>10s}"
        )
    print(f"GATE={verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
