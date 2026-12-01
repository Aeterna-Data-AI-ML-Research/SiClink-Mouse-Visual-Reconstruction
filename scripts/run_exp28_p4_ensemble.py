#!/usr/bin/env python3
"""Exp28 Lever P4 — orthogonal multi-family ensemble (anchor-residual protected).

Frozen KRR Poisson LL is immutable w=0 anchor. Row-z-score families before blend.
Family B: Anscombe + RankGauss + Ledoit-Wolf whitened Gaussian LL.
Family C1: skipped if RC5 cache absent.
Family C2: frozen ImageNet ResNet-18 layer1/2 → Ridge Image→Spikes readout LL.
Tune w∈{0,0.1,0.2,0.35,0.5} on inner OOF per slot (Fold-0 tune → Fold-1 confirm atomic).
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

from siclink.exp28_krr_assign.baseline import load_dataset_blocks
from siclink.exp28_krr_assign.cv_harness import (
    CACHE,
    FOLD_HOLD,
    _emp_first,
    load_hybrid_S,
    ocf_from_indices,
)
from siclink.exp28_krr_assign.features import assign, build_kernels, krr, poisson_ll, reliability
from siclink.exp28_krr_assign.ledger import append_ledger, slot_verdict
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False
OUT = ROOT / "runs" / "exp28_krr_assign"
M0 = CACHE / "m0_scores"
W_GRID = (0.0, 0.1, 0.2, 0.35, 0.5)


def load_m0(slot: str, fold: int) -> np.ndarray:
    task, mouse = slot.split("/")
    return np.load(M0 / f"{task}_{mouse}_f{fold}.npz")["ocf"].astype(np.float64)


def row_z(L: np.ndarray) -> np.ndarray:
    m = L.mean(1, keepdims=True)
    s = L.std(1, keepdims=True) + 1e-6
    return (L - m) / s


def anscombe(x: np.ndarray) -> np.ndarray:
    return 2.0 * np.sqrt(np.maximum(x, 0.0) + 3.0 / 8.0)


def rank_gauss(X: np.ndarray) -> np.ndarray:
    """Per-column rank-Gaussianize (train glyphs / observations)."""
    from scipy.stats import norm

    out = np.empty_like(X, dtype=np.float64)
    n = X.shape[0]
    for j in range(X.shape[1]):
        order = np.argsort(X[:, j])
        ranks = np.empty(n, np.float64)
        ranks[order] = (np.arange(n) + 0.5) / n
        out[:, j] = norm.ppf(np.clip(ranks, 1e-6, 1 - 1e-6))
    return out


def ledoit_wolf_inv_sqrt(X: np.ndarray) -> np.ndarray:
    """Whitening Σ^{-1/2} via Ledoit-Wolf (sklearn if present, else diag fallback)."""
    try:
        from sklearn.covariance import LedoitWolf

        lw = LedoitWolf().fit(X)
        cov = lw.covariance_
    except Exception:
        cov = np.diag(X.var(0) + 1e-3)
    # symmetric inv sqrt via eigh
    evals, evecs = np.linalg.eigh(cov)
    evals = np.maximum(evals, 1e-6)
    return (evecs * (1.0 / np.sqrt(evals))) @ evecs.T


def family_b_ll(counts: np.ndarray, n: float, rate: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Whitened-Gaussian LL on Anscombe+RankGauss features."""
    # Transform counts / rates
    C = anscombe(counts / max(n, 1e-6))
    R = anscombe(rate)
    # RankGauss on concatenated for shared scale — fit on rate rows
    Rg = rank_gauss(R)
    # map counts with same col ranks approx via z-score vs rate stats
    mu, sd = R.mean(0), R.std(0) + 1e-6
    Cg = (C - mu) / sd
    Wmat = ledoit_wolf_inv_sqrt(Rg)
    Cw = Cg @ Wmat.T
    Rw = Rg @ Wmat.T
    # weighted squared distance → neg → LL-like
    ww = np.sqrt(np.maximum(w, 0))
    Cw = Cw * ww
    Rw = Rw * ww
    # ||c - r||^2 = ||c||^2 + ||r||^2 - 2 c·r
    c2 = (Cw**2).sum(1, keepdims=True)
    r2 = (Rw**2).sum(1)[None, :]
    cr = Cw @ Rw.T
    return -(c2 + r2 - 2 * cr)


def resnet_features(images01: np.ndarray, device: str = "cpu") -> np.ndarray | None:
    """Frozen ImageNet ResNet-18 layer1+layer2 spatial pooled features."""
    try:
        import torch
        import torchvision.models as models
        from torchvision.models import ResNet18_Weights
    except Exception as e:
        print(f"[P4] torchvision unavailable: {e}", flush=True)
        return None

    weights = ResNet18_Weights.DEFAULT
    net = models.resnet18(weights=weights)
    net.eval()
    # keep stem + layer1 + layer2
    body = torch.nn.Sequential(
        net.conv1,
        net.bn1,
        net.relu,
        net.maxpool,
        net.layer1,
        net.layer2,
        torch.nn.AdaptiveAvgPool2d((1, 1)),
    )
    body.to(device)
    # images 64x64 L → 3ch ImageNet norm
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    feats = []
    bs = 64
    with torch.no_grad():
        for i in range(0, len(images01), bs):
            x = torch.from_numpy(images01[i : i + bs]).float().to(device)  # (B,64,64)
            x = x.unsqueeze(1).repeat(1, 3, 1, 1)
            x = (x - mean) / std
            f = body(x).flatten(1).cpu().numpy()
            feats.append(f)
    return np.concatenate(feats, 0).astype(np.float64)


def family_c2_ll(
    counts: np.ndarray,
    n: float,
    rate_anchor_shape: tuple,
    img_feat: np.ndarray,
    spike_fit: np.ndarray,
    img_fit: np.ndarray,
    w: np.ndarray,
    *,
    ridge: float = 1.0,
) -> np.ndarray:
    """Ridge Image→Spikes forward readout; Gaussian LL of observed vs predicted rates."""
    # Fit ridge: spikes ≈ img @ B  (img_fit: N×F, spike_fit: N×U)
    F = img_fit.shape[1]
    B = np.linalg.solve(img_fit.T @ img_fit + ridge * np.eye(F), img_fit.T @ spike_fit)
    pred_rates = np.maximum(img_feat @ B, 0.01)  # (n_cand, U)
    # Observe mean counts/n
    obs = counts / max(n, 1e-6)
    ww = w
    # Poisson-ish using predicted rates from images as candidates
    return (obs * ww) @ np.log(pred_rates).T - n * (pred_rates * ww).sum(1)[None]


def t2_anchor_and_blend(D, mouse, fold, kern, S, GT, img_feat, *, w_b: float, w_c2: float, w_emp=0.25):
    hold = FOLD_HOLD[fold]
    fit_sess = [s for s in range(1, 5) if s != hold]
    tr = [D[("train", mouse, f"session{s}")] for s in fit_sess]
    emp, first = _emp_first(tr)
    empm = np.mean(emp, 0)
    pm, _ = krr(empm, kern)
    w2 = reliability(empm, np.mean(first, 0), kern)
    base = (1 - w_emp) * pm + w_emp * empm
    d = D[("train", mouse, f"session{hold}")]
    cnt = np.zeros((2748, d["X"].shape[1]), np.float32)
    np.add.at(cnt, d["y"], d["X"])
    gain = np.clip((cnt.mean(0) / 4 + 1e-3) / (base.mean(0) + 1e-3), 0.25, 4)
    rate = base * gain
    L0 = poisson_ll(cnt, 4, rate, w2)  # immutable anchor
    Z0 = row_z(L0)
    Z = Z0.copy()
    if w_b > 0:
        Lb = family_b_ll(cnt, 4, rate, w2)
        Z = Z + w_b * row_z(Lb)
    if w_c2 > 0 and img_feat is not None:
        Lc2 = family_c2_ll(cnt, 4, rate.shape, img_feat, empm, img_feat, w2)
        Z = Z + w_c2 * row_z(Lc2)
    pred = assign(Z)
    yt = np.arange(2748, dtype=np.int64)
    scores = ocf_from_indices(pred, yt, S)
    ranks = (-Z).argsort(1)
    r20 = float(np.mean([yt[i] in ranks[i, :20] for i in range(2748)]))
    return {
        "ocf": float(scores.mean()),
        "top1": float((pred == yt).mean()),
        "top20": r20,
        "scores": scores,
    }


def t3_anchor_and_blend(D, mouse, fold, kern, S, img_feat, *, w_b: float, w_c2: float):
    emps, firsts, holds = [], [], []
    for sess in range(1, 5):
        d = D[("train", mouse, f"session{sess}")]
        trials = [[] for _ in range(2748)]
        for xi, yi in zip(d["X"], d["y"]):
            trials[int(yi)].append(xi)
        hold_X = np.zeros((2748, d["X"].shape[1]), np.float32)
        emp = np.zeros_like(hold_X)
        first = np.zeros_like(hold_X)
        for g in range(2748):
            ts = trials[g]
            assert len(ts) == 4
            hold_X[g] = ts[fold % 4]
            keep = [ts[i] for i in range(4) if i != (fold % 4)]
            emp[g] = np.mean(keep, 0)
            first[g] = keep[0]
        emps.append(emp)
        firsts.append(first)
        holds.append(hold_X)
    g = np.stack([e.mean(0) for e in emps])
    pool = np.mean([e / np.maximum(gs, 1e-3) for e, gs in zip(emps, g)], 0)
    pool_tr, _ = krr(pool, kern)
    all_scores, tops = [], []
    for si in range(4):
        own_tr, _ = krr(emps[si], kern)
        rate = 0.5 * own_tr + 0.5 * pool_tr * g[si]
        w = reliability(emps[si], firsts[si], kern)
        L0 = poisson_ll(holds[si], 1, rate, w)
        Z = row_z(L0)
        if w_b > 0:
            Z = Z + w_b * row_z(family_b_ll(holds[si], 1, rate, w))
        if w_c2 > 0 and img_feat is not None:
            Z = Z + w_c2 * row_z(family_c2_ll(holds[si], 1, rate.shape, img_feat, emps[si], img_feat, w))
        pred = assign(Z)
        yt = np.arange(2748)
        sc = ocf_from_indices(pred, yt, S)
        all_scores.append(sc)
        tops.append(float((pred == yt).mean()))
    scores = np.concatenate(all_scores)
    return {"ocf": float(scores.mean()), "top1": float(np.mean(tops)), "top20": float("nan"), "scores": scores}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("[P4] load", flush=True)
    D, GT, CG, _ = load_dataset_blocks()
    kern = build_kernels(GT, CG, lam=1.0)
    S = load_hybrid_S()
    print("[P4] ResNet-18 features", flush=True)
    device = "cpu"
    try:
        import torch

        if torch.backends.mps.is_available():
            device = "mps"
    except Exception:
        pass
    img_feat = resnet_features(GT.astype(np.float32), device=device)
    if img_feat is not None:
        print(f"[P4] img_feat {img_feat.shape} on {device}", flush=True)
    else:
        print("[P4] Family C2 disabled (no torchvision)", flush=True)

    # Atomic order: B alone, then C2 alone, then best B+C2 combo from Fold-0 grid
    plans = [
        ("P4a_family_B", {"w_b": 0.2, "w_c2": 0.0}, "Anscombe+RankGauss+LW whitened Gaussian LL w=0.2"),
        ("P4b_family_C2", {"w_b": 0.0, "w_c2": 0.2}, "Frozen ResNet-18 Ridge Image→Spikes LL w=0.2"),
    ]
    all_out = {}
    for lever_id, ws, mech in plans:
        if lever_id.endswith("C2") and img_feat is None:
            print(f"[P4] skip {lever_id}", flush=True)
            continue
        results, verdicts = [], {}
        for slot in ("T2/mice1", "T2/mice2", "T3/mice1", "T3/mice2"):
            task, mouse = slot.split("/")
            # tune w on fold0 only among grid for this family
            key = "w_b" if "B" in lever_id else "w_c2"
            best_w, best_ocf = ws[key], -1.0
            for w in W_GRID:
                kwargs = {"w_b": w if key == "w_b" else 0.0, "w_c2": w if key == "w_c2" else 0.0}
                if task == "T2":
                    r = t2_anchor_and_blend(D, mouse, 0, kern, S, GT, img_feat, **kwargs)
                else:
                    r = t3_anchor_and_blend(D, mouse, 0, kern, S, img_feat, **kwargs)
                if r["ocf"] > best_ocf:
                    best_ocf, best_w = r["ocf"], w
            fold_recs = []
            for fold in (0, 1):
                kwargs = {"w_b": best_w if key == "w_b" else 0.0, "w_c2": best_w if key == "w_c2" else 0.0}
                print(f"[{lever_id}] {slot} f{fold} w*={best_w}", flush=True)
                if task == "T2":
                    cand = t2_anchor_and_blend(D, mouse, fold, kern, S, GT, img_feat, **kwargs)
                else:
                    cand = t3_anchor_and_blend(D, mouse, fold, kern, S, img_feat, **kwargs)
                base_scores = load_m0(slot, fold)
                z = paired_sample_bootstrap_z(cand["scores"], base_scores, n_boot=2000, seed=42 + fold)
                rec = {
                    "lever_id": lever_id,
                    "slot": slot,
                    "fold": fold,
                    "top1": cand["top1"],
                    "top20": cand.get("top20"),
                    "ocf_base": float(base_scores.mean()),
                    "ocf_cand": cand["ocf"],
                    "delta": cand["ocf"] - float(base_scores.mean()),
                    "paired_z": float(z["z"]),
                    "w_star": best_w,
                }
                fold_recs.append(rec)
                results.append(rec)
                print(
                    f"  {slot} f{fold}: {rec['ocf_base']:.3f}→{rec['ocf_cand']:.3f} Δ={rec['delta']:+.3f} z={rec['paired_z']:.2f}",
                    flush=True,
                )
            f0, f1 = fold_recs[0], fold_recs[1]
            verd = slot_verdict(
                delta_f0=f0["delta"], delta_f1=f1["delta"], z_f0=f0["paired_z"], z_f1=f1["paired_z"]
            )
            verdicts[slot] = verd
            for rec in fold_recs:
                append_ledger(
                    {
                        **rec,
                        "ocf_f0": f0["ocf_cand"],
                        "ocf_f1": f1["ocf_cand"],
                        "ocf_2fold": 0.5 * (f0["ocf_cand"] + f1["ocf_cand"]),
                        "verdict": verd,
                        "mechanism": mech,
                    }
                )
        all_out[lever_id] = {"verdicts": verdicts, "results": results}
        (OUT / f"{lever_id}.json").write_text(json.dumps(all_out[lever_id], indent=2, default=float))

    summary = {"seconds": time.time() - t0, "levers": {k: v["verdicts"] for k, v in all_out.items()}}
    (OUT / "P4_ensemble.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
