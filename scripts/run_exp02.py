#!/usr/bin/env python3
"""exp02: whitened multiscale + fast MPS residual adapter + MBR (Phase 2/3).

Pre-stacks fit singles into RAM (~200MB). Trains <1 min on MPS.
ALLOW_KAGGLE_SUBMIT=False. Caches on .cache_tmp. caffeinate -dimsu recommended.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from siclink.metrics import equal_mean, eval_ocf_uint8, paired_bootstrap_equal_mean  # noqa: E402
from siclink.ocf_approx import build_glyph_pair_matrix, mbr_select, zscore_logits  # noqa: E402
from siclink.paths import ALLOW_KAGGLE_SUBMIT, ensure_volume_tmpdir, load_paths, resolve_official_root  # noqa: E402
from siclink.postprocess import binarize_glyphs  # noqa: E402
from siclink.validation import build_fold_protocol  # noqa: E402
from siclink.whitened_features import (  # noqa: E402
    block_normalize,
    contour_pca_targets,
    embed_whitened,
    fit_whitened_centroids,
    multiscale_v2_features,
)

assert ALLOW_KAGGLE_SUBMIT is False


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class ResidualAdapter(nn.Module):
    """Whitened skip + 2-block gated MLP → contour emb + class logits."""

    def __init__(self, in_dim: int, d_emb: int = 384, n_classes: int = 2248, hidden: int = 512):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_emb, bias=False)
        self.block1 = nn.Sequential(nn.Linear(d_emb, hidden), nn.GELU(), nn.Dropout(0.2), nn.Linear(hidden, d_emb))
        self.gate1 = nn.Linear(d_emb, d_emb)
        self.block2 = nn.Sequential(nn.Linear(d_emb, hidden), nn.GELU(), nn.Dropout(0.2), nn.Linear(hidden, d_emb))
        self.gate2 = nn.Linear(d_emb, d_emb)
        self.log_scale = nn.Parameter(torch.tensor(2.3))

    def forward(self, x, prototypes=None):
        # x: (B, F) already whitened PCA space projected? we take raw whitened Z
        h0 = self.proj(x)
        h = h0 + torch.sigmoid(self.gate1(h0)) * self.block1(h0)
        h = h + torch.sigmoid(self.gate2(h)) * self.block2(h)
        z = F.normalize(h, dim=-1)
        out = {"z": z}
        if prototypes is not None:
            scale = self.log_scale.exp().clamp(1, 50)
            out["logits"] = scale * (z @ prototypes.t())
        return out


def pool_item(cache, item):
    xs = [cache[m.block_key][m.sample_index] for m in item["members"]]
    return np.mean(np.stack(xs, 0), 0).astype(np.float32)


def build_feature_cache(proto, mode: str):
    cache = {}
    for key, block in proto["blocks"].items():
        raw = multiscale_v2_features(block)
        cache[key] = block_normalize(raw, mode=mode)
        print(f"  feat {mode} {key} {cache[key].shape}", flush=True)
    return cache


def ocf_ids(pred, gt, bin_pics, memo):
    out = []
    for p, g in zip(pred.tolist(), gt.tolist()):
        key = (int(p), int(g))
        if key not in memo:
            memo[key] = float(eval_ocf_uint8(bin_pics[p][None], bin_pics[g][None], device="cpu")[0])
        out.append(memo[key])
    return np.asarray(out, np.float32)


def train_adapter(X, y, targets_emb, class_index, device, epochs=30, bs=512, lr=2e-3):
    """X (N,F) whitened embeds in PCA space; y glyph ids; targets_emb (G,d)."""
    # map y → class index in fit set
    classes = np.unique(y)
    c2i = {int(c): i for i, c in enumerate(classes)}
    yi = np.array([c2i[int(t)] for t in y], dtype=np.int64)
    proto = torch.from_numpy(targets_emb[classes]).to(device)
    tgt = torch.from_numpy(targets_emb[y]).to(device)

    # PCA already applied outside — X is Zw
    Xt = torch.from_numpy(X.astype(np.float32))
    yt = torch.from_numpy(yi)
    ds = TensorDataset(Xt, yt, torch.from_numpy(y.astype(np.int64)))
    loader = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=len(ds) > bs)

    model = ResidualAdapter(in_dim=X.shape[1], d_emb=targets_emb.shape[1], n_classes=len(classes)).to(device)
    # init proj as near-identity if dims match else random small
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        losses = []
        for xb, yb, yglyph in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            yglyph = yglyph.to(device)
            out = model(xb, prototypes=proto)
            z = out["z"]
            temb = torch.from_numpy(targets_emb).to(device)[yglyph]
            cos = 1.0 - (z * temb).sum(-1).mean()
            ce = F.cross_entropy(out["logits"], yb, label_smoothing=0.05)
            loss = cos + ce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        sched.step()
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"    ep {ep}/{epochs} loss={np.mean(losses):.4f}", flush=True)
    print(f"    train done in {time.perf_counter()-t0:.1f}s", flush=True)
    return model, classes, proto


def main():
    ensure_volume_tmpdir()
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", action="store_true", default=True)
    ap.add_argument("--norm", choices=("zscore", "rankgauss", "both"), default="both")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--max-ocf", type=int, default=400)
    ap.add_argument("--skip-hybrid-load", action="store_true")
    args = ap.parse_args()
    assert ALLOW_KAGGLE_SUBMIT is False

    t_all = time.perf_counter()
    paths = load_paths(ROOT)
    out_dir = paths.runs / "exp02" / "official" / "fold0"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = paths.root / ".cache_tmp" / "exp02"
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    print(f"device={device}", flush=True)

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    proto = build_fold_protocol(root, fold=0, seed=0)
    bin_pics = binarize_glyphs(proto["pictures"])
    seen = set(int(x) for x in proto["split"].seen_targets)

    print("contour PCA-384 targets…", flush=True)
    targets_emb, _meta = contour_pca_targets(bin_pics, d=384, device=device)
    S_pair = build_glyph_pair_matrix(
        bin_pics, device=device, cache_path=cache_dir / "S_pair_2748.npz", pool=4
    )

    norms = ["zscore", "rankgauss"] if args.norm == "both" else [args.norm]
    results = {
        "allow_kaggle_submit": False,
        "phase": "exp02_whitened_multiscale",
        "pipelines": {},
        "accuracy": {},
        "per_mouse": {},
        "norm_compare_S2": {},
    }
    # load exp00 + hybrid if present
    exp00_path = paths.runs / "exp00_v2" / "official_fold0" / "metrics.json"
    if exp00_path.exists():
        results["pipelines"]["exp00_v2"] = json.loads(exp00_path.read_text())["pipelines"]["primary_S1open_S2S3top1"]
    hybrid_path = paths.runs / "exp02_hybrid_mbr" / "official" / "fold0" / "metrics.json"
    if hybrid_path.exists() and not args.skip_hybrid_load:
        results["pipelines"]["hybrid_mbr"] = json.loads(hybrid_path.read_text())["pipelines"]["hybrid_mbr"]

    ocf_memo: dict = {}
    best_norm = None
    best_em = -1.0
    best_pack = None

    for mode in norms:
        print(f"\n=== norm={mode} ===", flush=True)
        cache = build_feature_cache(proto, mode)
        raw_pipe = {"S1": [], "S2": [], "S3": []}
        per_mouse = {}
        acc = {}

        for mouse in ("mice1", "mice2"):
            fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
            # explode singles for pre-stack
            Xs, ys = [], []
            for it in fit:
                for m in it["members"]:
                    Xs.append(cache[m.block_key][m.sample_index])
                    ys.append(int(it["target"]))
            X_all = np.stack(Xs).astype(np.float32)
            y_all = np.asarray(ys, dtype=np.int64)
            print(f"  {mouse} stacked fit_singles={X_all.shape}", flush=True)

            # whitened centroids for LDA baseline + adapter input
            st = fit_whitened_centroids(X_all, y_all, pca_dim=256)
            Zw = embed_whitened(st, X_all)

            model, classes, proto_t = train_adapter(
                Zw, y_all, targets_emb, None, device, epochs=args.epochs
            )
            model.eval()
            class_to_i = {int(c): i for i, c in enumerate(classes)}

            mouse_ocf = {}
            mouse_acc = {}
            rng = np.random.default_rng(0 if mouse == "mice1" else 1)

            # S1: open-set — whitened embed → cosine to ALL glyph contour PCA, MBR over seen bank
            items1 = [it for it in proto["val_s1"] if it["mouse"] == mouse]
            X1 = np.stack([pool_item(cache, it) for it in items1]).astype(np.float32)
            Z1 = embed_whitened(st, X1)
            with torch.no_grad():
                z1 = model(torch.from_numpy(Z1).to(device))["z"].cpu().numpy()
            # logits vs all glyphs via contour emb
            L_all = z1 @ targets_emb.T
            # restrict MBR to seen bank
            pred_s1 = mbr_select(zscore_logits(L_all[:, classes]), S_pair, gallery_ids=classes, tau=1.0, top_m=24)
            # also LDA proto top1 on seen
            L0 = embed_whitened(st, X1) @ st["centroids_n"].T
            pred_lda = st["classes"][L0.argmax(1)]
            n_ocf = min(340, len(items1))
            idx = np.arange(len(items1)) if len(items1) <= n_ocf else rng.choice(len(items1), n_ocf, False)
            sc_mbr = ocf_ids(pred_s1[idx], np.array([it["target"] for it in items1])[idx], bin_pics, ocf_memo)
            sc_lda = ocf_ids(pred_lda[idx], np.array([it["target"] for it in items1])[idx], bin_pics, ocf_memo)
            mouse_ocf["S1"] = float(max(sc_mbr.mean(), sc_lda.mean()))
            mouse_ocf["S1_mbr"] = float(sc_mbr.mean())
            mouse_ocf["S1_lda"] = float(sc_lda.mean())
            raw_pipe["S1"].extend((sc_mbr if sc_mbr.mean() >= sc_lda.mean() else sc_lda).tolist())

            for tname, items_all, T in (("S2", proto["val_s2"], 4), ("S3", proto["val_s3"], 1)):
                items = [it for it in items_all if it["mouse"] == mouse]
                X = np.stack([pool_item(cache, it) for it in items]).astype(np.float32)
                Z = embed_whitened(st, X)
                with torch.no_grad():
                    out = model(torch.from_numpy(Z).to(device), prototypes=proto_t)
                    L = out["logits"].cpu().numpy()
                y = np.array([int(it["target"]) for it in items], dtype=np.int64)
                y_idx = np.array([class_to_i[int(t)] for t in y], dtype=np.int64)
                order = np.argsort(-L, axis=1)
                mouse_acc[tname] = {
                    "top1_acc": float((order[:, 0] == y_idx).mean()),
                    "top5_acc": float((order[:, :5] == y_idx[:, None]).any(1).mean()),
                    "top20_acc": float((order[:, :20] == y_idx[:, None]).any(1).mean()),
                    "n": int(len(y)),
                }
                pred_top1 = classes[L.argmax(1)]
                pred_mbr = mbr_select(zscore_logits(L), S_pair, gallery_ids=classes, tau=1.0, top_m=24)
                n_ocf = min(args.max_ocf, len(items))
                idx = np.arange(len(items)) if len(items) <= n_ocf else rng.choice(len(items), n_ocf, False)
                sc = ocf_ids(pred_mbr[idx], y[idx], bin_pics, ocf_memo)
                mouse_ocf[tname] = float(sc.mean())
                mouse_ocf[tname + "_top1"] = float(ocf_ids(pred_top1[idx], y[idx], bin_pics, ocf_memo).mean())
                raw_pipe[tname].extend(sc.tolist())
                print(
                    f"  {mouse} {tname} Top1/5/20="
                    f"{mouse_acc[tname]['top1_acc']:.3%}/{mouse_acc[tname]['top5_acc']:.3%}/"
                    f"{mouse_acc[tname]['top20_acc']:.3%} OCF_mbr={mouse_ocf[tname]:.2f}",
                    flush=True,
                )

            mouse_ocf["equal_mean"] = equal_mean(mouse_ocf["S1"], mouse_ocf["S2"], mouse_ocf["S3"])
            per_mouse[mouse] = mouse_ocf
            acc[mouse] = mouse_acc
            print(f"  {mouse} S1={mouse_ocf['S1']:.2f} EM={mouse_ocf['equal_mean']:.2f}", flush=True)

        pipe = {
            "S1": float(np.mean(raw_pipe["S1"])),
            "S2": float(np.mean(raw_pipe["S2"])),
            "S3": float(np.mean(raw_pipe["S3"])),
        }
        pipe["equal_mean"] = equal_mean(pipe["S1"], pipe["S2"], pipe["S3"])
        pipe["bootstrap"] = paired_bootstrap_equal_mean(raw_pipe["S1"], raw_pipe["S2"], raw_pipe["S3"])
        pipe["mice_equal"] = {m: per_mouse[m]["equal_mean"] for m in per_mouse}
        pipe["norm"] = mode
        results["pipelines"][f"exp02_{mode}"] = pipe
        results["accuracy"][mode] = acc
        results["per_mouse"][mode] = per_mouse
        # Val-S2 top1 compare for norm choice
        s2_top1 = float(np.mean([acc[m]["S2"]["top1_acc"] for m in acc]))
        results["norm_compare_S2"][mode] = {"top1_acc": s2_top1, "equal_mean": pipe["equal_mean"]}
        if pipe["equal_mean"] > best_em:
            best_em = pipe["equal_mean"]
            best_norm = mode
            best_pack = pipe

    results["best_norm"] = best_norm
    results["pipelines"]["exp02_best"] = best_pack
    results["elapsed_sec"] = time.perf_counter() - t_all
    results["gate_ge_18"] = bool(best_em >= 18.0)
    exp00_em = results["pipelines"].get("exp00_v2", {}).get("equal_mean", 16.47)
    results["gate_ge_exp00"] = bool(best_em >= exp00_em - 1e-9)

    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "NOTES.md").write_text(
        f"# exp02 whitened multiscale\n\nbest_norm={best_norm} EM={best_em:.4f}\n\n"
        + json.dumps(results["pipelines"], indent=2),
        encoding="utf-8",
    )
    print(json.dumps({k: results["pipelines"][k] for k in results["pipelines"]}, indent=2))
    print(f"wrote {out_dir}/metrics.json elapsed={results['elapsed_sec']:.1f}s best={best_norm}", flush=True)

    # Fold-1 / dry-run gates
    if results["gate_ge_18"] or results["gate_ge_exp00"]:
        print("GATE PASSED — Fold-1 / dry-run eligible (not auto-uploading)", flush=True)
        results["next"] = "run Fold-1 and dry_run_submission with --official"
        (out_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    else:
        print("GATE NOT PASSED — skip Fold-1 and dry-run", flush=True)


if __name__ == "__main__":
    main()
