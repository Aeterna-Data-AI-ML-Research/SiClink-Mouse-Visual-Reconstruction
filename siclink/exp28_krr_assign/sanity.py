"""5-second Task-1 bitmap sanity checks vs official train pictures."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from siclink.exp28_krr_assign.assets import load_CG
from siclink.exp28_krr_assign.baseline import BaselineConfig, load_dataset_blocks
from siclink.exp28_krr_assign.features import build_kernels, krr, poisson_ll
from siclink.paths import ALLOW_KAGGLE_SUBMIT, TMP_CACHE_ROOT, resolve_official_root

assert ALLOW_KAGGLE_SUBMIT is False


def median_ocf_noto_vs_train(n_pairs: int = 16, seed: int = 0) -> dict:
    """Spot-check official OCF: crisp self≈100, random glyph≈12 (notebook ~93 for Noto↔pics)."""
    import sys

    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "sources" / "participant_package_en"))
    from src.ocf.score import score as ocf_score  # noqa: E402

    from siclink.metrics import eval_ocf_uint8

    official = resolve_official_root()
    pics = np.load(official / "train" / "pictures.npz")["images"]
    crisp = np.where(pics >= 128, 255, 0).astype(np.uint8)
    idx = np.random.default_rng(seed).choice(len(crisp), size=min(n_pairs, len(crisp)), replace=False)
    self_scores = eval_ocf_uint8(crisp[idx], crisp[idx], device="cpu", batch_size=n_pairs)
    j = (idx + 137) % len(crisp)
    cross = eval_ocf_uint8(crisp[idx], crisp[j], device="cpu", batch_size=n_pairs)
    a = crisp[idx[0]].astype(np.float32) / 255.0
    b = (crisp[idx[0]] >= 128).astype(np.float32)
    spot = float(np.asarray(ocf_score(a[None], b[None], device="cpu", batch_size=1)).reshape(-1)[0])
    return {
        "self_median_ocf": float(np.median(self_scores)),
        "self_mean_ocf": float(np.mean(self_scores)),
        "cross_median_ocf": float(np.median(cross)),
        "src_ocf_self_spot": spot,
        "n_pairs": int(len(idx)),
        "note": "Train pics are already Noto-matched; crisp self≈100, random≈12. Notebook claims Noto renders vs pics ~93.",
    }


def task1_ll_vs_random_subset(mouse: str = "mice1", session: str = "session1", seed: int = 0) -> dict:
    """Embedded 340 CGs should beat a random 340-subset of train pics on KRR Poisson LL."""
    t0 = time.time()
    D, GT, CG, _ = load_dataset_blocks()
    kern = build_kernels(GT, CG, lam=1.0)
    # Fit pooled rates on all 4 train sessions for this mouse
    emp = []
    for s in range(1, 5):
        d = D[("train", mouse, f"session{s}")]
        e = np.zeros((2748, d["X"].shape[1]), np.float32)
        np.add.at(e, d["y"], d["X"])
        emp.append(e / 4)
    g = np.stack([e.mean(0) for e in emp])
    pool = np.mean([e / np.maximum(gs, 1e-3) for e, gs in zip(emp, g)], 0)
    _, rate_c = krr(pool, kern)
    # Also rates for random 340 train glyphs (use their GT features via full krr train rates)
    rate_tr, _ = krr(pool, kern)
    rng = np.random.default_rng(seed)
    rand_idx = rng.choice(2748, size=340, replace=False)
    rate_rand = rate_tr[rand_idx]

    d = D[("task1", mouse, session)]
    counts = np.add.reduceat(d["X"], d["gp"][:-1], axis=0)  # (340, F)
    # Total LL of best assignment is expensive; use row-wise max mean LL as quick proxy + full assign sum
    from siclink.exp28_krr_assign.features import assign

    L_cg = poisson_ll(counts, 20, rate_c)
    L_rand = poisson_ll(counts, 20, rate_rand)
    a_cg = assign(L_cg)
    a_rand = assign(L_rand)
    ll_cg = float(L_cg[np.arange(340), a_cg].sum())
    ll_rand = float(L_rand[np.arange(340), a_rand].sum())
    return {
        "mouse": mouse,
        "session": session,
        "ll_cand340": ll_cg,
        "ll_random340": ll_rand,
        "delta_ll": ll_cg - ll_rand,
        "cand_beats_random": bool(ll_cg > ll_rand),
        "seconds": time.time() - t0,
    }


def run_sanity(out_dir: Path | None = None) -> dict:
    out_dir = Path(out_dir or (Path("runs") / "exp28_krr_assign"))
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "compliance_tag": "TRANSDUCTIVE",
        "ocf_noto": median_ocf_noto_vs_train(),
        "ll_mice1_s1": task1_ll_vs_random_subset("mice1", "session1"),
        "ll_mice2_s1": task1_ll_vs_random_subset("mice2", "session1"),
        "cache_root": str(TMP_CACHE_ROOT),
    }
    import json

    (out_dir / "SANITY_340.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
