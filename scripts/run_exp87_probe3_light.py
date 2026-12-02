#!/usr/bin/env python3
"""EXP87 Probe 3 light — noise spectrum + K-factor LL + limited fuse OCF."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("COPYFILE_DISABLE", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "sources/participant_package_en")]

import multiprocessing as mp

try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

import numpy as np
from sklearn.covariance import LedoitWolf

from siclink.paths import ALLOW_KAGGLE_SUBMIT, find_repo_root, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

REPO = find_repo_root()
OUT = REPO / "runs" / "exp87_60plus_audit"
CACHE = REPO / ".cache_tmp" / "exp87_audit"
OUT.mkdir(parents=True, exist_ok=True)
TAG = "TRANSDUCTIVE_AUDIT"
WINDOWS = ((2, 4), (4, 6), (6, 8), (8, 10), (10, 13), (13, 17), (17, 25))


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}|p3] {m}", flush=True)


def window_counts(raw):
    return np.stack([raw[..., a:b].sum(-1) for a, b in WINDOWS], -1).astype(np.float64)


def anscombe(c):
    return 2.0 * np.sqrt(np.maximum(c, 0.0) + 3.0 / 8.0)


def main():
    from scripts.exp69_contrastive_retrieval import (
        make_fold_splits,
        read_recording,
        ExactPairOCFMemo,
        eval_ocf_closed_bank,
        corrected_utility,
    )
    from scripts.exp32_expected_ocf import posterior

    t0 = time.time()
    root = load_paths().official
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype("B")
    sp = make_fold_splits(img, seed=0)[0]
    ids = sp.seen_targets
    blocks = json.loads((root / "catalog.json").read_text())["blocks"]
    RUNS = REPO / "runs"
    u = np.load(RUNS / "exp40_expected_utility" / "utility_f0.npy", mmap_mode="r")
    with np.load(RUNS / "exp43_matrix_completion" / "correction_f0.npz") as z:
        utility = corrected_utility(u, dict(z))
    memo = ExactPairOCFMemo(RUNS / "exp70_union_reranker" / "pairs_f0.npz")

    report = {"tag": TAG, "mice": {}}
    for mouse in ("mice1", "mice2"):
        log(f"spectrum {mouse}")
        raws = []
        for s in sp.train_sessions:
            e = next(x for x in blocks if x["split"] == "train" and x["mouse"] == mouse and x["session"] == s)
            raws.append(read_recording(root, e)[0][ids])
        Z = np.stack([window_counts(r) for r in raws], 0)
        S, G, R, U, W = Z.shape
        A = anscombe(Z)
        mu = A[:, :, :3].mean(2)
        E = A[:, :, :3] - mu[:, :, None]
        Eflat = E.reshape(-1, U * W)
        Eflat = Eflat - Eflat.mean(0)
        rng = np.random.default_rng(87)
        idx = rng.choice(len(Eflat), size=min(8000, len(Eflat)), replace=False)
        _, S_, Vt = np.linalg.svd(Eflat[idx], full_matrices=False)
        eig = (S_ ** 2) / max(len(idx) - 1, 1)
        eig = eig / eig.sum()
        var_k = {str(k): float(eig[:k].sum()) * 100 for k in (1, 5, 10, 20, 40) if k <= len(eig)}
        Sigma_lw = LedoitWolf().fit(Eflat[idx]).covariance_
        F = U * W
        proto = A[:, :, :3].mean(2).mean(0).reshape(G, F)
        q = A[:, :, 3].reshape(S * G, F)
        truth = np.tile(np.arange(G), S)

        def scores_for(K, use_lw=False):
            if use_lw:
                ew, Ev = np.linalg.eigh(Sigma_lw)
                ew = np.maximum(ew, 1e-4)
                Wht = Ev * (1.0 / np.sqrt(ew)) @ Ev.T
                qp = (q - q.mean(0)) @ Wht.T
                pp = (proto - proto.mean(0)) @ Wht.T
            elif K == 0:
                d = np.std(Eflat[idx], 0) + 1e-3
                qp = (q - q.mean(0)) / d
                pp = (proto - proto.mean(0)) / d
            else:
                d = np.var(Eflat[idx], 0) + 1e-3
                Vk = Vt[:K].T
                q0 = q - q.mean(0)
                p0 = proto - proto.mean(0)
                q0 = q0 - (q0 @ Vk) @ Vk.T
                p0 = p0 - (p0 @ Vk) @ Vk.T
                qp = q0 / np.sqrt(d)
                pp = p0 / np.sqrt(d)
            qp = qp / np.maximum(np.linalg.norm(qp, 1, keepdims=True), 1e-8)
            pp = pp / np.maximum(np.linalg.norm(pp, 1, keepdims=True), 1e-8)
            return qp @ pp.T

        standalone = {}
        for key, Kw, lw in [
            ("K0", 0, False),
            ("K1", 1, False),
            ("K5", 5, False),
            ("K10", 10, False),
            ("K20", 20, False),
            ("LW", 0, True),
        ]:
            Smat = scores_for(Kw, lw)
            top1 = float((Smat.argmax(1) == truth).mean()) * 100
            r100 = float((np.argsort(-Smat, 1)[:, :100] == truth[:, None]).any(1).mean()) * 100
            standalone[key] = {"top1": top1, "r100": r100}
            log(f"{mouse} {key} top1={top1:.2f} r100={r100:.2f}")

        z70 = np.load(RUNS / "exp70_union_reranker" / f"f0_{mouse}.npz")
        base_ocf = float(z70["score"].mean())
        cache_p = CACHE / f"exp70_revised0_f0_{mouse}.npz"
        if cache_p.exists() and cache_p.stat().st_size > 1000:
            P70 = np.concatenate([np.load(cache_p)[f"b{i}"] for i in range(3)], 0)
        else:
            S0 = scores_for(0)
            P70 = np.concatenate([posterior(S0[i * G : (i + 1) * G], 0.5) for i in range(S)], 0)

        # Only fuse best standalone (K1) + LW at w∈{0,0.15,0.3}
        fuse_table = {}
        best_fuse = {"w": 0, "ocf": base_ocf, "name": "w0"}
        for name, Smat in [("K1", scores_for(1)), ("LW", scores_for(0, True))]:
            Pn = np.concatenate(
                [posterior(Smat[i * G : (i + 1) * G].astype(np.float64), 0.5) for i in range(S)], 0
            )
            for w in (0.0, 0.15, 0.30):
                Pf = (1 - w) * P70 + w * Pn
                Pf = Pf / Pf.sum(1, keepdims=True)
                pred = ids[(Pf @ utility.T).argmax(1)]
                sc = eval_ocf_closed_bank(pred, np.tile(ids, 3), pix, memo, n_workers=2)
                ocf = float(sc.mean())
                fuse_table[f"{name}_w{w}"] = ocf
                if ocf > best_fuse["ocf"]:
                    best_fuse = {"w": w, "ocf": ocf, "name": name}
                log(f"{mouse} fuse {name} w={w} ocf={ocf:.4f}")

        report["mice"][mouse] = {
            "top20_eig_ratio": eig[:20].tolist(),
            "var_pct_by_K": var_k,
            "standalone": standalone,
            "exp70_base_ocf": base_ocf,
            "fuse_table": fuse_table,
            "best_fuse": best_fuse,
        }

    report["wall_s"] = time.time() - t0
    (OUT / "probe3.json").write_text(json.dumps(report, indent=2, default=float))
    log(f"DONE wall={report['wall_s']:.1f}s")


if __name__ == "__main__":
    main()
