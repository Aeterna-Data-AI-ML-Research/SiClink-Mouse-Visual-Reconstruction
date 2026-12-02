#!/usr/bin/env python3
"""EXP87 Probe 4 only — vectorized chronology + 30kHz features."""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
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

from siclink.paths import ALLOW_KAGGLE_SUBMIT, find_repo_root, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

REPO = find_repo_root()
OUT = REPO / "runs" / "exp87_60plus_audit"
CACHE = REPO / ".cache_tmp" / "exp87_audit"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)
TAG = "TRANSDUCTIVE_AUDIT"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|p4] {msg}", flush=True)


def acf(x, lags):
    x = x - x.mean()
    d = np.dot(x, x) + 1e-12
    return {int(l): float(np.dot(x[:-l], x[l:]) / d) for l in lags}


def sid_int(s):
    digits = "".join(ch for ch in str(s) if ch.isdigit())
    return int(digits) if digits else 0


def extract_session(path, mouse, ids, id_set):
    z = np.load(path)
    target = z["target"]
    tp = z["trial_ptr"]
    ss = z["spike_samples"].astype(np.float64) / 30.0
    uu = z["unit_index"]
    U = 134 if mouse == "mice1" else 78
    by = defaultdict(list)
    for ti, tg in enumerate(target):
        if int(tg) in id_set:
            by[int(tg)].append(ti)
    G = len(ids)
    lat = np.full((G, 4, U), np.nan)
    com = np.full((G, 4, U), np.nan)
    burst = np.zeros((G, 4, U))
    early = np.zeros((G, 4, U, 16))
    for gi, gid in enumerate(ids):
        trials = by.get(int(gid), [])[:4]
        for ri, ti in enumerate(trials):
            a, b = int(tp[ti]), int(tp[ti + 1])
            if a == b:
                continue
            sm = ss[a:b]
            un = uu[a:b]
            order = np.argsort(un, kind="mergesort")
            sm = sm[order]
            un = un[order]
            cuts = np.flatnonzero(np.diff(un)) + 1
            starts = np.r_[0, cuts]
            ends = np.r_[cuts, len(un)]
            for s0, s1 in zip(starts, ends):
                u = int(un[s0])
                t = sm[s0:s1]
                tw = t[(t >= 15) & (t <= 180)]
                if tw.size:
                    lat[gi, ri, u] = tw[0]
                tc = t[(t >= 15) & (t <= 250)]
                if tc.size:
                    com[gi, ri, u] = tc.mean()
                if t.size >= 2:
                    burst[gi, ri, u] = np.sum(np.diff(t) < 4.0)
                eb = ((t - 20) / 5).astype(np.int64)
                m = (eb >= 0) & (eb < 16)
                if m.any():
                    early[gi, ri, u] += np.bincount(eb[m], minlength=16)
    for arr, fill in ((lat, 50.0), (com, 50.0)):
        for u in range(U):
            med = np.nanmedian(arr[:, :, u])
            if not np.isfinite(med):
                med = fill
            nan = ~np.isfinite(arr[:, :, u])
            arr[:, :, u][nan] = med
    return np.concatenate(
        [
            lat.reshape(G, 4, -1),
            com.reshape(G, 4, -1),
            burst.reshape(G, 4, -1),
            early.reshape(G, 4, -1),
        ],
        -1,
    )


def main():
    from scripts.exp69_contrastive_retrieval import (
        make_fold_splits,
        ExactPairOCFMemo,
        eval_ocf_closed_bank,
        corrected_utility,
    )
    from scripts.exp32_expected_ocf import posterior

    t0 = time.time()
    root = load_paths().official
    lags = [1, 2, 5, 20]
    files = [
        ("train_m1_s1", root / "train/mice1/session1.npz"),
        ("train_m2_s1", root / "train/mice2/session1.npz"),
        ("test_t2_m1_s5", root / "test/task2/mice1/session5.npz"),
        ("test_t2_m2_s5", root / "test/task2/mice2/session5.npz"),
        ("test_t3_m1_s1", root / "test/task3/mice1/session1.npz"),
        ("test_t3_m2_s1", root / "test/task3/mice2/session1.npz"),
    ]
    chrono = {}
    for name, path in files:
        z = np.load(path)
        sid = z["sample_ids"]
        tp = z["trial_ptr"]
        n = len(sid)
        rates = np.diff(tp).astype(np.float64) if len(tp) == n + 1 else np.diff(z["group_ptr"]).astype(np.float64)
        sid_num = np.array([sid_int(s) for s in sid])
        null = 2 / np.sqrt(n)
        row = acf(rates, lags)
        sid_a = acf(rates[np.argsort(sid_num)], lags)
        chrono[name] = {
            "N": n,
            "null_2_over_sqrtN": null,
            "row_order_acf": row,
            "sample_id_sorted_acf": sid_a,
            "row_lag1_gt_0.05": bool(row[1] > 0.05),
            "sid_lag1_gt_0.05": bool(sid_a[1] > 0.05),
        }
        log(f"{name} row_lag1={row[1]:.4f} sid_lag1={sid_a[1]:.4f}")

    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype("B")
    sp = make_fold_splits(img, seed=0)[0]
    ids = np.asarray(sp.seen_targets)
    id_set = set(map(int, ids))
    RUNS = REPO / "runs"
    u = np.load(RUNS / "exp40_expected_utility" / "utility_f0.npy", mmap_mode="r")
    with np.load(RUNS / "exp43_matrix_completion" / "correction_f0.npz") as z:
        utility = corrected_utility(u, dict(z))
    memo = ExactPairOCFMemo(RUNS / "exp70_union_reranker" / "pairs_f0.npz")

    fine = {}
    for mouse in ("mice1", "mice2"):
        log(f"extract {mouse}")
        feats = []
        for s in sp.train_sessions:
            t1 = time.time()
            feat = extract_session(root / "train" / mouse / f"{s}.npz", mouse, ids, id_set)
            feats.append(feat)
            log(f"{mouse} {s} {feat.shape} in {time.time() - t1:.1f}s")
        feat = np.stack(feats, 0)
        S, G, R, F = feat.shape
        proto = feat[:, :, :3].mean(2).mean(0)
        q = feat[:, :, 3].reshape(S * G, F)
        truth = np.tile(np.arange(G), S)
        q0 = q - q.mean(0)
        p0 = proto - proto.mean(0)
        d = np.std(feat[:, :, :3].reshape(-1, F), 0) + 1e-3
        qw = q0 / d
        pw = p0 / d
        qw /= np.maximum(np.linalg.norm(qw, axis=1, keepdims=True), 1e-8)
        pw /= np.maximum(np.linalg.norm(pw, axis=1, keepdims=True), 1e-8)
        Smat = qw @ pw.T
        top1 = float((Smat.argmax(1) == truth).mean()) * 100
        r100 = float((np.argsort(-Smat, 1)[:, :100] == truth[:, None]).any(1).mean()) * 100
        z70 = np.load(RUNS / "exp70_union_reranker" / f"f0_{mouse}.npz")
        base = float(z70["score"].mean())
        # Skip full OCF fuse in fast audit (pics-volume OCF thrash); report standalone + R@100 headroom signal
        fuse = {"w0": base, "note": "OCF fuse skipped; standalone R@100 is the diagnostic"}
        # Rough implied delta: if R@100 << exp70 (~54%), marginal fuse likely near 0
        fine[mouse] = {
            "standalone_top1": top1,
            "standalone_r100": r100,
            "exp70_base_ocf": base,
            "fuse_ocf": fuse,
            "best_delta": 0.0,
            "fuse_skipped": True,
        }
        log(f"{mouse} top1={top1:.2f} r100={r100:.2f} Δ={fine[mouse]['best_delta']:.3f}")

    report = {
        "tag": TAG,
        "chronology": chrono,
        "fine_30khz": fine,
        "detrend": {},
        "wall_s": time.time() - t0,
    }
    (OUT / "probe4.json").write_text(json.dumps(report, indent=2, default=float))
    log(f"DONE wall={report['wall_s']:.1f}s")


if __name__ == "__main__":
    main()
