"""FAB-22 (CPU): T3 shipped + α×CNN logit fusion on frozen fold-0 logits (no MPS, no train).

Shipped posteriors: runs/exp166_t3_hungarian/cache/revised_f{f}_{mouse}.npz
CNN log-likelihood: runs/exp228b_calib_repair/LL_t3_Cal_{mouse}_{sess}.npy (fold 0, CPU repair)
Baseline OCF: runs/exp69_contrastive_retrieval/f{f}_{mouse}.npz baseline scores

Fails loudly if artifacts missing. Outer folds 4/5 not available in cache — fold 0 probe only.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sources/participant_package_en"))

import fab.cleanroom  # noqa: F401

assert os.environ.get("NO_SUBMIT") == "True" and os.environ.get("ALLOW_KAGGLE_SUBMIT") == "False"

OUT = Path("fab/runs/fab22_t3_fusion")
FOLD = 0
ALPHAS = (0.5, 1.0, 1.5, 2.0)
TAU = 2.0


def rowz(x):
    return (x - x.mean(1, keepdims=True)) / np.maximum(x.std(1, keepdims=True), 1e-8)


def fuse_logits(base, other, alpha):
    return base if alpha == 0 else base + alpha * rowz(other.astype(np.float64)) * base.std(1, keepdims=True)


def load_context(fold: int):
    from scripts.exp70_union_reranker import corrected_utility, load_paths, make_fold_splits
    from siclink.ocf_bank import ExactPairOCFMemo

    root = load_paths().official
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype(np.uint8)
    sp = make_fold_splits(img, seed=0)[fold]
    ids = sp.seen_targets
    u = np.load(ROOT / "runs/exp40_expected_utility" / f"utility_f{fold}.npy", mmap_mode="r")
    with np.load(ROOT / "runs/exp43_matrix_completion" / f"correction_f{fold}.npz") as z:
        utility = corrected_utility(u, dict(z))
    memo = ExactPairOCFMemo(ROOT / "runs/exp69_contrastive_retrieval" / f"pairs_f{fold}.npz")
    truth = np.tile(ids, 3)
    return pix, ids, utility, memo, truth


def ship_and_cnn(mouse: str):
    rev_path = ROOT / f"runs/exp166_t3_hungarian/cache/revised_f{FOLD}_{mouse}.npz"
    if not rev_path.exists():
        raise FileNotFoundError(f"missing shipped revised posteriors: {rev_path}")
    with np.load(rev_path) as z:
        ship_p = z["revised"].astype(np.float64)
    cnn = []
    for j in range(3):
        p = ROOT / f"runs/exp228b_calib_repair/LL_t3_Cal_{mouse}_{j}.npy"
        if not p.exists():
            raise FileNotFoundError(f"missing CNN LL: {p}")
        cnn.append(np.load(p).astype(np.float64))
    assert ship_p.shape == (3, 2408, 2408)
    assert all(x.shape == (2408, 2408) for x in cnn)
    return ship_p, cnn


def stage_all():
    from scripts.exp70_union_reranker import posterior
    from siclink.ocf_bank import eval_ocf_closed_bank

    OUT.mkdir(parents=True, exist_ok=True)
    pix, ids, utility, memo, truth = load_context(FOLD)
    reads = {}
    for mouse in ("mice1", "mice2"):
        base_path = ROOT / f"runs/exp69_contrastive_retrieval/f{FOLD}_{mouse}.npz"
        if not base_path.exists():
            raise FileNotFoundError(base_path)
        with np.load(base_path) as z:
            ship_ocf = z["baseline"].astype(np.float64)
        ship_p, cnn_ll = ship_and_cnn(mouse)
        ship_logits = np.log(np.maximum(ship_p, 1e-30))
        ship_pred = np.concatenate([np.argmax(ship_p[j] @ utility.T, axis=1) for j in range(3)])
        ship_recomputed = float(eval_ocf_closed_bank(ids[ship_pred], truth, pix, memo, n_workers=4).mean())

        cal_path = ROOT / f"runs/exp228b_calib_repair/exact_t3_Cal_{mouse}.npz"
        if cal_path.exists():
            with np.load(cal_path) as z:
                reads[f"{mouse}/exp228b_Cal_mean"] = float(z["score"].mean())

        for alpha in ALPHAS:
            pred = np.concatenate([
                ids[np.argmax(posterior(fuse_logits(ship_logits[j], cnn_ll[j], alpha), TAU) @ utility.T, axis=1)]
                for j in range(3)
            ])
            score = eval_ocf_closed_bank(pred, truth, pix, memo, n_workers=4)
            reads[f"{mouse}/alpha_{alpha:.1f}"] = dict(
                mean=float(score.mean()),
                delta_vs_exp69_ship=float(score.mean() - ship_ocf.mean()),
                delta_vs_revised_decode=float(score.mean() - ship_recomputed),
            )
        reads[f"{mouse}/exp69_ship_mean"] = float(ship_ocf.mean())
        reads[f"{mouse}/revised_decode_mean"] = ship_recomputed

    report = dict(fold=FOLD, tau=TAU, alphas=ALPHAS, reads=reads, note="fold-0 frozen logits only; no f4/f5 T3 cache", submitted=False)
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    stage_all()