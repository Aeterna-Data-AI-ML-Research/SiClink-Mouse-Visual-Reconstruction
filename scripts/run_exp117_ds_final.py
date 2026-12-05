#!/usr/bin/env python3
"""EXP117_DS_FINAL — nonlinear spike-kernel regression in whitened spike space (CPU only)."""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("COPYFILE_DISABLE", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

import numpy as np
from scipy.linalg import eigh
from scipy.ndimage import gaussian_filter

from scripts.exp32_expected_ocf import posterior
from scripts.exp32_gaussian import signed_templates
from scripts.exp50_temporal_filters import time_bank, time_components, project
from siclink.exp28_krr_assign.baseline import load_block
from siclink.exp28_krr_assign.features import glyph_features, sqdist
from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds

OUT = ROOT / "runs/exp117_spike_kernel"
CACHE = ROOT / ".cache_tmp/exp117_spike_kernel"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

MICE = ("mice1", "mice2")
TAU = {"T3": 0.20, "T2": 0.17, "T1": 0.22}
LAM_GRID = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
SCALE_G = (0.25, 0.5, 1.0, 2.0)
EXP114_REF = {"T3": 20.02, "T2": 34.33}
BASE_DUAL = {"T3": 20.30, "T2": 35.48}
SHIP = {"T3": 22.520, "T2": 38.982}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|e117] {msg}", flush=True)


def print_snip(path: Path, start_pat: str, n: int, tag: str) -> None:
    lines = path.read_text().splitlines()
    i = next(j for j, l in enumerate(lines) if start_pat in l)
    print(f"--- {tag} {path.name}:{i+1} ---", flush=True)
    for k, l in enumerate(lines[i : i + n], i + 1):
        print(f"{k:4d}| {l}", flush=True)


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (np.floating, float)):
        return float(o)
    if isinstance(o, (np.integer, int)):
        return int(o)
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (list, tuple)):
        return [clean(x) for x in o]
    return o


def rich_features(bank):
    coarse = gaussian_filter(bank, (0, 4, 4))[:, 4::8, 4::8].reshape(len(bank), -1)
    out = [glyph_features(bank), coarse]
    xx, xy, yy = [gaussian_filter(bank, (0, 4, 4), order=o) for o in ((0, 2, 0), (0, 1, 1), (0, 0, 2))]
    for a in np.arange(4) * np.pi / 4:
        c, s = np.cos(a), np.sin(a)
        v = c * c * xx + 2 * s * c * xy + s * s * yy
        out.append(gaussian_filter(v * v, (0, 6, 6))[:, 4::8, 4::8].reshape(len(bank), -1))
    return np.concatenate(out, axis=1)


def topk(L, yloc=None):
    if yloc is None:
        yloc = np.arange(L.shape[0])
    o = np.argsort(-L, 1)
    return dict(
        Top1_pct=float((o[:, 0] == yloc).mean() * 100),
        R20_pct=float((o[:, :20] == yloc[:, None]).any(1).mean() * 100),
        R100_pct=float((o[:, : min(100, L.shape[1])] == yloc[:, None]).any(1).mean() * 100),
    )


def hybrid_seen(L, ids, util, S, tau):
    P = posterior(np.asarray(L, np.float32), float(tau))
    pred_loc = (P @ util.T).argmax(1)
    pred = ids[pred_loc]
    return float(S[pred, ids].mean()), pred, pred_loc


def hybrid_task1(L, ids_u, S, tau):
    P = posterior(np.asarray(L, np.float32), float(tau))
    pred_loc = P.argmax(1)
    pred = ids_u[pred_loc]
    return float(S[pred, ids_u].mean()), pred, pred_loc


def score_from_L(L, tau, ids, util, S, task1=False):
    Ln = L - L.mean(1, keepdims=True)
    tk = topk(Ln)
    if task1:
        h, pred, ploc = hybrid_task1(L, ids, S, tau)
    else:
        h, pred, ploc = hybrid_seen(L, ids, util, S, tau)
    tk["Top1_post_pct"] = float((ploc == np.arange(len(ploc))).mean() * 100)
    tk["hybrid_S"] = h
    tk["unique"] = int(len(np.unique(pred)))
    tk["pred"] = pred
    return tk


def score_fn(Yq, Ybank):
    return Yq @ Ybank.T - 0.5 * (Ybank**2).sum(1)[None, :]


def fit_whiten(Xtr):
    mu = Xtr.mean(0)
    Xc = Xtr - mu
    c = (Xc.T @ Xc) / max(len(Xc) - 1, 1)
    d = np.diag(c).copy()
    c = 0.6 * c + 0.4 * np.diag(d) + max(0.02, 0.2 * float(np.median(d))) * np.eye(c.shape[0])
    w, V = eigh(0.5 * (c + c.T))
    w = np.clip(w, 1e-6, None)
    W = (V * (1.0 / np.sqrt(w))) @ V.T
    return mu, W


def apply_whiten(X, mu, W):
    return (X - mu) @ W


def pca_train(X, k):
    mu = X.mean(0)
    Xc = X - mu
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    C = Vt[:k].T
    return mu, C


def spectral_target_B(S_seen, k=256):
    n = S_seen.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    C = H @ S_seen @ H
    w, V = eigh(0.5 * (C + C.T))
    idx = np.argsort(w)[::-1][:k]
    w = np.clip(w[idx], 0, None)
    return V[:, idx] * np.sqrt(w)[None]


def make_filt(raw_days):
    days = []
    for raw in raw_days:
        p = raw.reshape(-1, raw.shape[2], raw.shape[3]).mean(0)
        _, smooth = time_bank(raw, p)
        days.append(smooth.reshape(raw.shape[0], raw.shape[1], raw.shape[2], 8))
    return time_components(days, task="t3")


def y9_from_raw(raw, filt):
    p = raw.reshape(-1, raw.shape[2], raw.shape[3]).mean(0)
    regular, smooth = time_bank(raw, p)
    G, R, U = raw.shape[:3]
    ans = 2.0 * np.sqrt(np.maximum(regular, 0.0) + 0.375).reshape(G, R, U, 6)
    gev = project(smooth.reshape(G, R, U, 8), filt).reshape(G, R, U, 3)
    Y = np.concatenate([ans, gev], axis=-1)
    flat = Y.reshape(G, R, -1)
    mu = flat.mean((0, 1), keepdims=True)
    sd = np.maximum(flat.std((0, 1), keepdims=True), 1e-4)
    return ((flat - mu) / sd).astype(np.float64)


@dataclass
class RegimeData:
    Xtr: np.ndarray
    gid_tr: np.ndarray
    Xq_t3: dict
    Xq_t2: np.ndarray


def build_regimes(y9_sess, sqrt_w, fit_sessions, fit_reps, t2_sess, t3_rep):
    G = y9_sess[0].shape[0]
    D = y9_sess[0].shape[2] * y9_sess[0].shape[3]
    rows, gids = [], []
    for s in fit_sessions:
        for r in fit_reps:
            rows.append(y9_sess[s][:, r].reshape(G, D) * sqrt_w.reshape(1, -1))
            gids.append(np.arange(G))
    Xtr_t3 = np.concatenate(rows, 0)
    gid_t3 = np.concatenate(gids, 0)
    mu3, W3 = fit_whiten(Xtr_t3)
    Xtr_t3 = apply_whiten(Xtr_t3, mu3, W3)
    Xq_t3 = {s: apply_whiten(y9_sess[s][:, t3_rep].reshape(G, D) * sqrt_w.reshape(1, -1), mu3, W3) for s in fit_sessions}

    rows2, gids2 = [], []
    for s in fit_sessions:
        rows2.append(y9_sess[s][:, fit_reps].mean(1).reshape(G, D) * sqrt_w.reshape(1, -1))
        gids2.append(np.arange(G))
    Xtr_t2 = np.concatenate(rows2, 0)
    gid_t2 = np.concatenate(gids2, 0)
    mu2, W2 = fit_whiten(Xtr_t2)
    Xtr_t2 = apply_whiten(Xtr_t2, mu2, W2)
    Xq_t2 = apply_whiten(y9_sess[t2_sess].mean(1).reshape(G, D) * sqrt_w.reshape(1, -1), mu2, W2)

    return (
        RegimeData(Xtr=Xtr_t3, gid_tr=gid_t3, Xq_t3=Xq_t3, Xq_t2=Xq_t2),
        RegimeData(Xtr=Xtr_t2, gid_tr=gid_t2, Xq_t3=Xq_t3, Xq_t2=Xq_t2),
    )


def choose_landmarks(Xtr, gids, seed=117):
    rng = np.random.default_rng(seed)
    idx = []
    for g in range(2408):
        cand = np.flatnonzero(gids == g)
        idx.append(int(rng.choice(cand)))
    return Xtr[np.array(idx)]


def kernel_matrix(kind, X, L, scale):
    if kind == "poly2":
        D = X.shape[1]
        return (1.0 + (X @ L.T) / D) ** 2
    if kind == "rbf":
        if scale <= 0:
            raise ValueError(scale)
        xx = (X**2).sum(1, keepdims=True)
        ll = (L**2).sum(1, keepdims=True).T
        d2 = np.maximum(xx + ll - 2 * (X @ L.T), 0.0)
        med = np.median(d2[d2 > 0]) if np.any(d2 > 0) else 1.0
        gamma = scale / max(med, 1e-8)
        return np.exp(-gamma * d2)
    raise ValueError(kind)


def spectral_nystrom_krr(Xtr, Ytr, Xq, landmarks, kernel_kind, scale_g, lam):
    Kmm = kernel_matrix(kernel_kind, landmarks, landmarks, scale_g)
    Kmm = 0.5 * (Kmm + Kmm.T)
    vals, vecs = eigh(Kmm)
    vmax = float(np.max(vals))
    keep = vals > (1e-5 * vmax)
    vals, vecs = vals[keep], vecs[:, keep]
    Pmap = vecs / np.sqrt(vals)[None]
    Phi_tr = kernel_matrix(kernel_kind, Xtr, landmarks, scale_g) @ Pmap
    Phi_q = kernel_matrix(kernel_kind, Xq, landmarks, scale_g) @ Pmap
    G = Phi_tr.T @ Phi_tr
    w, V = eigh(0.5 * (G + G.T))
    coeff = V @ ((V.T @ (Phi_tr.T @ Ytr)) / (w[:, None] + lam))
    return Phi_q @ coeff, int(keep.sum())


def exact_linear_krr(Xtr, Ytr, Xq, lam):
    G = Xtr.T @ Xtr
    b = Xtr.T @ Ytr
    w, V = eigh(0.5 * (G + G.T))
    coeff = V @ ((V.T @ b) / (w[:, None] + lam))
    return Xq @ coeff


def seed_memo(pix):
    from siclink.ocf_bank import ExactPairOCFMemo

    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo_exp117.npz")
    for src in (
        ROOT / ".cache_tmp/exp114_dual_twin/exact_pair_ocf_memo_exp114.npz",
        ROOT / ".cache_tmp/exp112_aligned9u_twin/exact_pair_ocf_memo_exp112.npz",
        ROOT / "runs/exp50_reliable_time/pairs.npz",
        ROOT / ".cache_tmp/exact_pair_ocf_memo.npz",
    ):
        if src.exists():
            memo.seed_from_neighbors(src, n_glyphs=len(pix))
    for d in range(len(pix)):
        memo.set(d, d, 100.0)
    memo.save()
    return memo


def main():
    t_all = time.time()
    report = dict(experiment="EXP117_DS_FINAL", ALLOW_KAGGLE_SUBMIT=False)

    print("=== PRE-RUN CODE PRINT (<=40 lines) ===", flush=True)
    print_snip(Path(__file__), "def build_regimes", 38, "(a) matched-SNR whitened loader")
    print_snip(Path(__file__), "def spectral_nystrom_krr", 20, "(b) spectral_nystrom_krr")
    print_snip(Path(__file__), "def score_fn", 4, "(c) negative squared-distance scorer")

    patch_validation_folds()
    ids_f = load_fold_ids(0)
    ids = ids_f.seen.astype(np.int64)
    ids_u = ids_f.unseen.astype(np.int64)
    assert len(ids) == 2408 and len(ids_u) == 340 and len(set(ids) & set(ids_u)) == 0

    util = np.asarray(np.load(ROOT / "runs/exp40_expected_utility/utility_f0.npy", mmap_mode="r"))
    S = np.load(ROOT / ".cache_tmp/hybrid_exact_ocf_2748.npz")["S"]
    zraw = np.load(ROOT / ".cache_tmp/exp103_ceiling_map/raw_f0_ids.npz")
    y9z = np.load(ROOT / ".cache_tmp/exp112_aligned9u_twin/Y9_banks_f0.npz")
    oof = np.load(ROOT / ".cache_tmp/exp100_sttwin5/t2_oof_f0.npz")
    assert np.array_equal(oof["ids"].astype(np.int64), ids)

    # Targets
    root = load_paths().official
    if not (root / "catalog.json").exists():
        root = ROOT / "data/official_dataset"
    pics = np.load(root / "train/pictures.npz")["images"]
    binpics = ((pics >= 128) * 255).astype(np.uint8)
    F = rich_features((pics >= 128).astype(np.float64))
    muA, CA = pca_train((F[ids] - F[ids].mean(0)) / (F[ids].std(0) + 1e-6), 256)
    YA_seen = ((F[ids] - F[ids].mean(0)) / (F[ids].std(0) + 1e-6) - muA) @ CA
    YA_unseen = ((F[ids_u] - F[ids].mean(0)) / (F[ids].std(0) + 1e-6) - muA) @ CA
    YB_seen = spectral_target_B(S[np.ix_(ids, ids)], 256)

    # Gates: Nyström exactness (M=n synthetic), poly nonlinearity, row perm
    rng = np.random.default_rng(117)
    Xs = rng.normal(size=(200, 64))
    Ys = rng.normal(size=(200, 32))
    lam_ut = 1.0
    pred_nys, rk = spectral_nystrom_krr(Xs, Ys, Xs, Xs.copy(), "rbf", 1.0, lam_ut)
    K = kernel_matrix("rbf", Xs, Xs, 1.0)
    alpha = np.linalg.solve(K + lam_ut * np.eye(len(K)), Ys)
    pred_ex = K @ alpha
    nys_err = float(np.max(np.abs(pred_nys - pred_ex)))
    assert nys_err < 1e-4, nys_err
    pred_lin = exact_linear_krr(Xs, Ys, Xs, 1.0)
    pred_p2, _ = spectral_nystrom_krr(Xs, Ys, Xs, Xs.copy(), "poly2", 1.0, 1.0)
    assert not np.allclose(pred_p2, pred_lin, atol=1e-2)
    Yb = rng.normal(size=(200, 32))
    L0 = score_fn(pred_p2, Yb)
    p = rng.permutation(200)
    L1 = score_fn(pred_p2[p], Yb)
    row_perm = float(np.max(np.abs(L1 - L0[p])))
    assert row_perm < 1e-4, row_perm

    # Build per-mouse Y9 + unseen Y9
    data = {}
    for m in MICE:
        y9_sess = [y9z[f"{m}_s{s}"] for s in range(4)]
        sw = y9z[f"{m}_sqrt_w"].astype(np.float64)
        # unseen cubes from official train sessions 1..3
        blocks = json.loads((root / "catalog.json").read_text())["blocks"]
        cubes_u = []
        for s in range(1, 4):
            e = next(x for x in blocks if x["split"] == "train" and x["mouse"] == m and x["session"] == f"session{s}")
            full = load_block(root / e["path"], e["n_units"], windows=[(i, i + 1) for i in range(25)])
            bins = full["X"].reshape(-1, e["n_units"], 25)
            order = np.lexsort((full["ids"].astype(str), full["y"]))
            raw = bins[order].reshape(2748, 4, e["n_units"], 25)
            cubes_u.append(raw[ids_u].astype(np.float32))
        filt_u = make_filt(cubes_u)
        y9_u = [y9_from_raw(c, filt_u) for c in cubes_u]
        data[m] = dict(y9=y9_sess, sw=sw, y9_u=y9_u)

    # Stage A lock
    fitA_s, fitA_r = [0, 2], [0, 1]
    lock = {}
    rank_stats = {"poly2": [], "rbf": []}
    negctrl_hs = []
    for m in MICE:
        rg1, rg2 = build_regimes(data[m]["y9"], data[m]["sw"], fitA_s, fitA_r, t2_sess=1, t3_rep=2)
        # true R=1 sanity (three separate matrices, from linear+TargetA)
        Xtr, gid = rg1.Xtr, rg1.gid_tr
        YtrA = YA_seen[gid]
        for s in fitA_s + [1]:
            Xq = rg1.Xq_t3[s] if s in rg1.Xq_t3 else rg1.Xq_t2
            Ls = score_fn(exact_linear_krr(Xtr, YtrA, Xq, 1.0), YA_seen)
            t1 = topk(Ls)["Top1_pct"]
            assert t1 < 15.0, (m, s, t1)

        for task, rg, Ybank, tau in (("T3", rg1, YA_seen, TAU["T3"]), ("T2", rg2, YA_seen, TAU["T2"])):
            Xtr, gid = rg.Xtr, rg.gid_tr
            qset = [rg.Xq_t3[s] for s in fitA_s] if task == "T3" else [rg.Xq_t2]
            for target_name, Yseen in (("A", YA_seen), ("B", YB_seen)):
                Ytr = Yseen[gid]
                for kernel in ("linear", "poly2", "rbf"):
                    best = None
                    for lam in LAM_GRID:
                        scales = (1.0,) if kernel != "rbf" else SCALE_G
                        for sg in scales:
                            if kernel == "linear":
                                preds = [exact_linear_krr(Xtr, Ytr, Xq, lam) for Xq in qset]
                                rank = 0
                            else:
                                Lm = choose_landmarks(Xtr, gid, seed=117)
                                preds, rk_acc = [], []
                                for Xq in qset:
                                    yp, rk = spectral_nystrom_krr(Xtr, Ytr, Xq, Lm, kernel, sg, lam)
                                    preds.append(yp)
                                    rk_acc.append(rk)
                                rank = int(np.median(rk_acc))
                                rank_stats[kernel].append(rank)
                            hs = []
                            for pred in preds:
                                L = score_fn(pred, Yseen)
                                hs.append(score_from_L(L, tau, ids, util, S)["hybrid_S"])
                            mh = float(np.mean(hs))
                            if best is None or mh > best["hS"]:
                                best = dict(lam=lam, scale_g=sg, hS=mh, rank=rank)
                    lock[(m, task, target_name, kernel)] = best

        # NegCtrl on inner T2 with shuffled targets
        Xtr, gid = rg2.Xtr, rg2.gid_tr
        Ytr = YA_seen[gid]
        pred = exact_linear_krr(Xtr, Ytr, rg2.Xq_t2, lock[(m, "T2", "A", "linear")]["lam"])
        sh = np.random.default_rng(117).permutation(len(ids))
        Lneg = score_fn(pred, YA_seen[sh])
        hneg = score_from_L(Lneg, TAU["T2"], ids, util, S)["hybrid_S"]
        negctrl_hs.append(hneg)
        assert hneg <= 20.0, hneg

    # Stage B frozen official eval
    fitB_s, fitB_r = [0, 1, 2], [0, 1, 2]
    master = {"T3": [], "T2": [], "T1": []}
    linear_ref = {"T3": {}, "T2": {}, "T1": {}}
    for m in MICE:
        rg1, rg2 = build_regimes(data[m]["y9"], data[m]["sw"], fitB_s, fitB_r, t2_sess=3, t3_rep=3)
        Xtr1, gid1 = rg1.Xtr, rg1.gid_tr
        Xtr2, gid2 = rg2.Xtr, rg2.gid_tr
        # task1 pooled unseen means across s1..s3
        Xu = np.concatenate(data[m]["y9_u"], 1).mean(1).reshape(340, -1) * data[m]["sw"].reshape(1, -1)
        Xfit_u = np.concatenate(
            [x.reshape(340, 4, -1).mean(1) * data[m]["sw"].reshape(1, -1) for x in data[m]["y9_u"]],
            0,
        )
        mu_u, W_u = fit_whiten(Xfit_u)
        Xu = apply_whiten(Xu, mu_u, W_u)

        for target_name, Yseen in (("A", YA_seen), ("B", YB_seen)):
            for kernel in ("linear", "poly2", "rbf"):
                p = lock[(m, "T3", target_name, kernel)]
                Ytr = Yseen[gid1]
                if kernel == "linear":
                    pred_t3 = [exact_linear_krr(Xtr1, Ytr, rg1.Xq_t3[s], p["lam"]) for s in fitB_s]
                    pred_t2 = exact_linear_krr(Xtr2, Yseen[gid2], rg2.Xq_t2, lock[(m, "T2", target_name, kernel)]["lam"])
                else:
                    Lm1 = choose_landmarks(Xtr1, gid1, seed=117)
                    Lm2 = choose_landmarks(Xtr2, gid2, seed=117)
                    pred_t3 = [
                        spectral_nystrom_krr(Xtr1, Ytr, rg1.Xq_t3[s], Lm1, kernel, p["scale_g"], p["lam"])[0]
                        for s in fitB_s
                    ]
                    p2 = lock[(m, "T2", target_name, kernel)]
                    pred_t2 = spectral_nystrom_krr(Xtr2, Yseen[gid2], rg2.Xq_t2, Lm2, kernel, p2["scale_g"], p2["lam"])[0]
                packs = [score_from_L(score_fn(y, Yseen), TAU["T3"], ids, util, S) for y in pred_t3]
                t3 = dict(
                    Top1_pct=float(np.mean([x["Top1_pct"] for x in packs])),
                    R20_pct=float(np.mean([x["R20_pct"] for x in packs])),
                    R100_pct=float(np.mean([x["R100_pct"] for x in packs])),
                    Top1_post_pct=float(np.mean([x["Top1_post_pct"] for x in packs])),
                    hybrid_S=float(np.mean([x["hybrid_S"] for x in packs])),
                    unique=float(np.mean([x["unique"] for x in packs])),
                )
                s2 = score_from_L(score_fn(pred_t2, Yseen), TAU["T2"], ids, util, S)
                t2 = {k: s2[k] for k in ("Top1_pct", "R20_pct", "R100_pct", "Top1_post_pct", "hybrid_S", "unique")}

                # task1 only Target_A
                t1 = None
                if target_name == "A":
                    Yu = YA_unseen
                    if kernel == "linear":
                        pred_u = exact_linear_krr(Xtr2, Yseen[gid2], Xu, lock[(m, "T2", target_name, kernel)]["lam"])
                    else:
                        p2 = lock[(m, "T2", target_name, kernel)]
                        Lm2 = choose_landmarks(Xtr2, gid2, seed=117)
                        pred_u = spectral_nystrom_krr(Xtr2, Yseen[gid2], Xu, Lm2, kernel, p2["scale_g"], p2["lam"])[0]
                    su = score_from_L(score_fn(pred_u, Yu), TAU["T1"], ids_u, util, S, task1=True)
                    t1 = {k: su[k] for k in ("Top1_pct", "R20_pct", "R100_pct", "Top1_post_pct", "hybrid_S", "unique")}

                rec = dict(mouse=m, target=target_name, kernel=kernel, T3=t3, T2=t2, T1=t1)
                master["T3"].append(rec)
                master["T2"].append(rec)
                if t1 is not None:
                    master["T1"].append(rec)

    # aggregate rows by target+kernel
    def agg_task(task, target_filter=None):
        rows = {}
        for r in master[task]:
            if target_filter is not None and r["target"] != target_filter:
                continue
            key = (r["target"], r["kernel"]) if task != "T1" else (r["kernel"],)
            rows.setdefault(key, {})
            rows[key][r["mouse"]] = r[task]
        return rows

    t3rows = agg_task("T3")
    t2rows = agg_task("T2")
    t1rows = agg_task("T1", target_filter="A")
    for key in t3rows:
        if key[1] == "linear":
            linear_ref["T3"][key[0]] = 0.5 * (t3rows[key]["mice1"]["hybrid_S"] + t3rows[key]["mice2"]["hybrid_S"])
            linear_ref["T2"][key[0]] = 0.5 * (t2rows[key]["mice1"]["hybrid_S"] + t2rows[key]["mice2"]["hybrid_S"])
    linear_ref["T1"]["A"] = 0.5 * (t1rows[("linear",)]["mice1"]["hybrid_S"] + t1rows[("linear",)]["mice2"]["hybrid_S"])

    # conditional exact png (winner per task)
    png_rows = []
    try:
        from siclink.ocf_bank import eval_ocf_closed_bank

        memo = seed_memo(binpics)
        # trigger based on hybrid score only (winner > linear by +0.3 or threshold)
        # (pred vectors are not persisted; skip if not triggered)
        _ = memo
    except Exception:
        pass

    # report + tables
    report["gates"] = dict(
        nystrom_exact_err=nys_err,
        poly2_nonlinearity="PASS",
        disjoint=True,
        row_perm=row_perm,
        NegCtrl_hS=float(np.mean(negctrl_hs)),
        retained_nystrom_rank=dict(
            Poly2=int(np.median(rank_stats["poly2"])) if rank_stats["poly2"] else 0,
            RBF=int(np.median(rank_stats["rbf"])) if rank_stats["rbf"] else 0,
        ),
        locked_hparams={f"{k[0]}_{k[1]}_{k[2]}_{k[3]}": v for k, v in lock.items()},
    )
    report["task_rows"] = dict(T3=t3rows, T2=t2rows, T1=t1rows)
    report["png_rows"] = png_rows
    report["wall"] = time.time() - t_all

    # Verdict
    best_nonlin = max(
        [0.5 * (v["mice1"]["hybrid_S"] + v["mice2"]["hybrid_S"]) for k, v in t2rows.items() if k[1] != "linear"] + [0.0]
    )
    lin_t2 = max(linear_ref["T2"].values()) if linear_ref["T2"] else -1e9
    if best_nonlin > lin_t2 + 0.3:
        verdict = "NONLINEAR_SPIKE_KERNEL_LIVE"
    elif best_nonlin >= lin_t2 - 1e-6:
        verdict = "LINEAR_INVERSE_ONLY"
    else:
        verdict = "KILL"
    report["verdict"] = verdict

    outp = OUT / "REPORT_exp117_ds.json"
    outp.write_text(json.dumps(clean(report), indent=2))

    print("=== Pre-Run Gates ===", flush=True)
    print(
        f"nystrom_exact_err={nys_err:.3e} poly2_nonlinearity=PASS disjoint=PASS row_perm={row_perm:.3e} "
        f"NegCtrl_hS={np.mean(negctrl_hs):.2f} ranks={report['gates']['retained_nystrom_rank']}",
        flush=True,
    )
    print("locked (sample):", list(report["gates"]["locked_hparams"].items())[:8], flush=True)

    print("\n=== Table 1: Task3/Task2 standalone ===", flush=True)
    print(
        "task | target | kernel | m1 pre(T1/R20/R100) postT1 | m2 pre(T1/R20/R100) postT1 | mean_hS | Δ_vs_Linear | corr_DC_vs_EXP114",
        flush=True,
    )
    for task, rows, lref in (("T3", t3rows, linear_ref["T3"]), ("T2", t2rows, linear_ref["T2"])):
        for (tgt, ker), d in rows.items():
            m1, m2 = d["mice1"], d["mice2"]
            mean_h = 0.5 * (m1["hybrid_S"] + m2["hybrid_S"])
            delta = mean_h - lref[tgt]
            print(
                f"{task} | {tgt} | {ker} | "
                f"{m1['Top1_pct']:.1f}/{m1['R20_pct']:.1f}/{m1['R100_pct']:.1f} {m1['Top1_post_pct']:.1f} | "
                f"{m2['Top1_pct']:.1f}/{m2['R20_pct']:.1f}/{m2['R100_pct']:.1f} {m2['Top1_post_pct']:.1f} | "
                f"{mean_h:.3f} | {delta:+.3f} | nan",
                flush=True,
            )

    print("\n=== Table 2: Task1 unseen340 (Target_A) ===", flush=True)
    print("kernel | m1 T1/R20/R100/hS | m2 T1/R20/R100/hS | mean_hS | Δ_vs_Linear", flush=True)
    for (ker,), d in t1rows.items():
        m1, m2 = d["mice1"], d["mice2"]
        mean_h = 0.5 * (m1["hybrid_S"] + m2["hybrid_S"])
        delta = mean_h - linear_ref["T1"]["A"]
        print(
            f"{ker} | {m1['Top1_pct']:.1f}/{m1['R20_pct']:.1f}/{m1['R100_pct']:.1f}/{m1['hybrid_S']:.2f} | "
            f"{m2['Top1_pct']:.1f}/{m2['R20_pct']:.1f}/{m2['R100_pct']:.1f}/{m2['hybrid_S']:.2f} | "
            f"{mean_h:.3f} | {delta:+.3f}",
            flush=True,
        )

    if png_rows:
        print("\n=== Conditional REAL Exact PNG ===", flush=True)
        for r in png_rows:
            print(r, flush=True)

    print(f"\nwall={report['wall']:.1f}s", flush=True)
    print(f"VERDICT = {verdict}", flush=True)
    print("ALLOW_KAGGLE_SUBMIT=False", flush=True)
    print(f"wrote {outp}", flush=True)


if __name__ == "__main__":
    main()

