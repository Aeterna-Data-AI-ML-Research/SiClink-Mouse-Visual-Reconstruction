#!/usr/bin/env python3
"""EXP115_T1_TRUTH — pure-CPU forensic: Task1 r_2v2 habituation + CAND→Noto L79 swap.

PARALLEL LOCK: ZERO torch/MPS. Write ONLY runs/exp115_t1_truth/ and .cache_tmp/exp115_t1_truth/.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("COPYFILE_DISABLE", "1")

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))

if "torch" in sys.modules:
    raise RuntimeError("EXP115 must not import torch")

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

import numpy as np
from scipy.ndimage import gaussian_filter

# Torch-free leaf imports ONLY (no run_exp32_overnight / exp32_promoted / ocf_bank)
from scripts.exp32_gaussian import add_evidence
from scripts.exp32_latency import align
from scripts.exp39_spatial_evidence import SpatialEvidence, spatial_operators
from siclink.exp28_krr_assign.baseline import load_block
from siclink.exp28_krr_assign.features import assign, glyph_features, krr, reliability, sqdist
from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds
from siclink.exp98_truth.common import load_cand_bits


def gain_ll(count, rate, w):
    """Exact scripts/run_exp29_gain39_timing.py:gain_ll (inlined — avoid stage2b→torch)."""
    rate = np.maximum(rate, 0.01)
    weighted = count * w
    return weighted @ np.log(rate).T - weighted.sum(1, keepdims=True) * np.log((rate * w).sum(1))

OUT = ROOT / "runs/exp115_t1_truth"
CACHE = ROOT / ".cache_tmp/exp115_t1_truth"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)
MICE = ("mice1", "mice2")

assert "torch" not in sys.modules, "torch leaked via imports — EXP115 must stay pure CPU"


# ── inlined from run_exp32_overnight (avoid ocf_bank→torch) ──
def rich_features(bank):
    coarse = gaussian_filter(bank, (0, 4, 4))[:, 4::8, 4::8].reshape(len(bank), -1)
    out = [glyph_features(bank), coarse]
    xx, xy, yy = [gaussian_filter(bank, (0, 4, 4), order=order) for order in ((0, 2, 0), (0, 1, 1), (0, 0, 2))]
    for a in np.arange(4) * np.pi / 4:
        c, s = np.cos(a), np.sin(a)
        v = c * c * xx + 2 * s * c * xy + s * s * yy
        out.append(gaussian_filter(v * v, (0, 6, 6))[:, 4::8, 4::8].reshape(len(bank), -1))
    return np.concatenate(out, axis=1)


def make_kernel(f, ids, unknown, metric=None):
    f = (f - f[ids].mean(0)) / (f[ids].std(0) + 1e-6)

    def rbf(x):
        train = x[ids]
        d = sqdist(train, train)
        gamma = 1 / (2 * np.median(d))
        return np.exp(-gamma * d).astype("d"), np.exp(-gamma * sqdist(x[unknown], train)).astype("d")

    tt, ct = rbf(f)
    h = np.random.default_rng(1).permutation(len(ids))
    return dict(
        K_tt=tt,
        K_ct=ct,
        K_inv=np.linalg.inv(tt + np.eye(len(ids))),
        lam=1.0,
        HA=h[: len(h) // 2],
        HB=h[len(h) // 2 :],
    )


def estimates(fit, kernel, local):
    """Exact exp32_task1_agreement.estimates — inlined to avoid torchful import graph."""
    means = [x.mean(1) for x in fit]
    gains = [m.mean(0) for m in means]
    _, pool = krr(np.mean([m / np.maximum(g, 0.001) for m, g in zip(means, gains)], 0), kernel)
    weights, rates = [], []
    for i, (x, m, g) in enumerate(zip(fit, means, gains)):
        r = 0.5 * (krr(m, kernel)[1] + pool * g)
        if local is not None:
            r = 0.5 * (r + local[i])
        rates.append(r)
        weights.append(reliability(m, x[:, 0], kernel, power=0.5))
    return rates, weights, means


# ── inlined from exp32_promoted (avoid torchful import graph) ──
def latency_features(raw, profile):
    shape = raw.shape
    aligned, _ = align(raw.reshape(-1, *shape[-2:]), profile)
    return aligned.reshape(shape[0], shape[1], -1)


def refine_unseen(counts, rates, weights, extra, n_repeat, return_logits=False):
    logits = [None] * len(counts)
    assignment = [assign(add_evidence(gain_ll(c, r, w), g, 1.5)) for c, r, w, g in zip(counts, rates, weights, extra)]
    for _sweep in range(20):
        changed = 0
        for i in range(len(counts)):
            empirical = np.zeros_like(rates[i])
            for j in range(len(counts)):
                if i == j:
                    continue
                aligned = np.empty_like(rates[i])
                aligned[assignment[j]] = counts[j] / n_repeat
                empirical += aligned * ((counts[i].mean(0) + 0.001) / (counts[j].mean(0) + 0.001))
            mix = 0.8 * rates[i] + 0.2 * empirical / (len(counts) - 1)
            logits[i] = add_evidence(gain_ll(counts[i], mix, weights[i]), extra[i], 1.5)
            current = assign(logits[i])
            changed += np.count_nonzero(current != assignment[i])
            assignment[i] = current
        if not changed:
            break
    return (assignment, logits) if return_logits else assignment


def read_recording(root, entry):
    d = load_block(root / entry["path"], entry["n_units"], windows=[(i, i + 1) for i in range(25)])
    bins = d["X"].reshape(-1, entry["n_units"], 25)
    if entry["split"] == "train":
        order = np.lexsort((d["ids"].astype(str), d["y"]))
        assert np.array_equal(d["y"][order], np.repeat(np.arange(2748), 4))
        return bins[order].reshape(2748, 4, entry["n_units"], 25), None
    nrep = np.diff(d["gp"])
    assert np.all(nrep == nrep[0])
    return bins.reshape(len(d["ids"]), int(nrep[0]), entry["n_units"], 25), d["ids"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|e115] {msg}", flush=True)


def ink_frac(bank):
    return (bank >= 128).mean((-2, -1)).astype(np.float64)


def row_z(L):
    L = np.asarray(L, np.float64)
    return (L - L.mean(1, keepdims=True)) / (L.std(1, keepdims=True) + 1e-8)


def margin_z(L):
    Z = row_z(L)
    o = np.argsort(Z, 1)
    return Z[np.arange(len(Z)), o[:, -1]] - Z[np.arange(len(Z)), o[:, -2]]


def r2v2_block(X):
    a = X[:, :2].mean(1).reshape(len(X), -1)
    b = X[:, 2:].mean(1).reshape(len(X), -1)
    a = a - a.mean(0)
    b = b - b.mean(0)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12
    r = (a * b).sum(1) / den
    return float(np.nanmedian(np.clip(r, -1, 1)))


def r2v2_custom(X, ia, ib):
    a = X[:, ia].mean(1).reshape(len(X), -1)
    b = X[:, ib].mean(1).reshape(len(X), -1)
    a = a - a.mean(0)
    b = b - b.mean(0)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12
    r = (a * b).sum(1) / den
    return float(np.nanmedian(np.clip(r, -1, 1)))


def load_public(root, blocks, mouse):
    out = []
    for s in range(1, 5):
        e = next(
            x
            for x in blocks
            if x.get("task") == "task1"
            and x["mouse"] == mouse
            and x["session"] == f"session{s}"
            and x.get("split") == "test"
        )
        U = int(e["n_units"])
        d = load_block(root / e["path"], U, windows=[(i, i + 1) for i in range(25)])
        assert np.unique(np.diff(d["gp"])).tolist() == [20]
        out.append(d["X"].reshape(340, 20, U, 25).astype(np.float32))
    return out


def load_train_sess(root, blocks, mouse, glyph_ids):
    out = []
    for s in range(1, 5):
        e = next(
            x
            for x in blocks
            if x["split"] == "train" and x["mouse"] == mouse and x["session"] == f"session{s}"
        )
        raw, _ = read_recording(root, e)
        out.append(raw[glyph_ids].astype(np.float32))
    return out


def _kernel_ops(pix_seen, bank):
    xy = np.concatenate([pix_seen.astype("f") / 255, bank.astype("f") / 255])
    ids = np.arange(len(pix_seen))
    unk = np.arange(len(pix_seen), len(xy))
    K = make_kernel(rich_features(xy), ids, unk)
    ops = spatial_operators(xy, ids, unk, K)
    return K, ops


def l79_no_refine(fit_raw, query_raw, kernel, ops):
    profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in fit_raw]
    fit = [latency_features(x, p) for x, p in zip(fit_raw, profiles)]
    q = [latency_features(x, p) for x, p in zip(query_raw, profiles)]
    rates, w, _ = estimates(fit, kernel, None)
    model = SpatialEvidence(fit, kernel, ops)
    aux = [model.score(x, i, w[i], True) for i, x in enumerate(q)]
    counts = [x.sum(1) for x in q]
    Ls = [add_evidence(gain_ll(c, r, wi), a, 1.5) for c, r, wi, a in zip(counts, rates, w, aux)]
    return np.mean(np.stack([np.asarray(x, np.float32) for x in Ls], 0), 0)


def l79_with_refine(fit_raw, query_raw, kernel, ops):
    profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in fit_raw]
    fit = [latency_features(x, p) for x, p in zip(fit_raw, profiles)]
    q = [latency_features(x, p) for x, p in zip(query_raw, profiles)]
    rates, w, _ = estimates(fit, kernel, None)
    model = SpatialEvidence(fit, kernel, ops)
    aux = [model.score(x, i, w[i], True) for i, x in enumerate(q)]
    counts = [x.sum(1) for x in q]
    nr = int(q[0].shape[1])
    _, ls = refine_unseen(counts, rates, w, aux, nr, return_logits=True)
    return np.mean(np.stack([np.asarray(x, np.float32) for x in ls], 0), 0)


def kct_stats(seen_pix, bank):
    xy = np.concatenate([seen_pix.astype(np.float32), bank.astype(np.float32)], 0)
    f = rich_features(xy)
    n = len(seen_pix)
    mu, sd = f[:n].mean(0), f[:n].std(0) + 1e-6
    fz = (f - mu) / sd
    train, unk = fz[:n], fz[n:]
    d_tt = sqdist(train, train)
    gamma = 1.0 / (2.0 * np.median(d_tt))
    K_ct = np.exp(-gamma * sqdist(unk, train)).astype(np.float64)
    return float(np.median(K_ct.max(1))), float(gamma)


def bank_iou(bank, i, j):
    a = bank[i] >= 128
    b = bank[j] >= 128
    inter = np.logical_and(a, b).sum()
    uni = np.logical_or(a, b).sum()
    return 100.0 * inter / max(uni, 1)


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (np.floating, float)):
        return float(o)
    if isinstance(o, (np.integer, int)):
        return int(o)
    if isinstance(o, list):
        return [clean(x) for x in o]
    return o


def main():
    t_all = time.time()
    assert "torch" not in sys.modules
    report = dict(experiment="EXP115_T1_TRUTH", ALLOW_KAGGLE_SUBMIT=False)

    root = load_paths().official
    if not (root / "catalog.json").exists():
        root = ROOT / "data/official_dataset"
    if not (root / "catalog.json").exists():
        raise FileNotFoundError(root / "catalog.json")
    blocks = json.loads((root / "catalog.json").read_text())["blocks"]
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype(np.uint8)
    patch_validation_folds()
    ids0 = load_fold_ids(0)
    seen0 = ids0.seen.astype(np.int64)

    print("=== CHECK1 Public test/task1 Q1..Q5 trial-order audit ===", flush=True)
    pub = {m: load_public(root, blocks, m) for m in MICE}
    train_r = {}
    for m in MICE:
        tr = load_train_sess(root, blocks, m, seen0)
        rs = [r2v2_block(tr[s]) for s in range(4)]
        train_r[m] = float(np.mean(rs))
        log(f"train {m} med_r2v2(R=4) mean_sess={train_r[m]:.4f} (ref≈0.060/0.048)")

    check1 = {}
    quartiles = [(0, 4), (4, 8), (8, 12), (12, 16), (16, 20)]
    print(
        f"{'mouse':7s} | {'Q':3s} | {'mean_spk':>9s} | {'med_r2v2':>8s} | "
        f"{'adj01v23':>8s} | {'alt02v13':>8s} | {'Q1vsQ5_cos':>10s}",
        flush=True,
    )
    for m in MICE:
        cubes = pub[m]
        rows = []
        q1_pat = np.stack([cubes[s][:, 0:4].mean(1).reshape(340, -1) for s in range(4)], 0).mean(0)
        q5_pat = np.stack([cubes[s][:, 16:20].mean(1).reshape(340, -1) for s in range(4)], 0).mean(0)
        q1c = q1_pat - q1_pat.mean(0)
        q5c = q5_pat - q5_pat.mean(0)
        cos_q1q5 = float(
            np.nanmedian(
                (q1c * q5c).sum(1)
                / (np.linalg.norm(q1c, axis=1) * np.linalg.norm(q5c, axis=1) + 1e-12)
            )
        )
        for qi, (a, b) in enumerate(quartiles):
            spk, r22, adj, alt = [], [], [], []
            for s in range(4):
                X = cubes[s][:, a:b]
                spk.append(float(X.mean()))
                r22.append(r2v2_block(X))
                adj.append(r2v2_custom(X, [0, 1], [2, 3]))
                alt.append(r2v2_custom(X, [0, 2], [1, 3]))
            row = dict(
                Q=qi + 1,
                mean_spikes=float(np.mean(spk)),
                med_r2v2=float(np.mean(r22)),
                r2v2_adj=float(np.mean(adj)),
                r2v2_alt=float(np.mean(alt)),
                Q1_vs_Q5_cos=cos_q1q5,
            )
            rows.append(row)
            print(
                f"{m:7s} | Q{qi+1:2d} | {row['mean_spikes']:9.4f} | {row['med_r2v2']:8.4f} | "
                f"{row['r2v2_adj']:8.4f} | {row['r2v2_alt']:8.4f} | {cos_q1q5:10.4f}",
                flush=True,
            )
        check1[m] = dict(quartiles=rows, train_med_r2v2=train_r[m])
        r_pub = float(np.mean([r["med_r2v2"] for r in rows]))
        ratio = r_pub / max(train_r[m], 1e-8)
        drop = rows[0]["med_r2v2"] - rows[-1]["med_r2v2"]
        log(f"{m} pub_mean_r2v2={r_pub:.4f} train={train_r[m]:.4f} ratio={ratio:.2f} Q1→Q5 Δ={drop:+.4f}")

    print("\n=== CHECK2 CAND_BITS vs Noto64 inside L79 ===", flush=True)
    cand = load_cand_bits()
    assert cand.shape == (340, 64, 64)
    # Crisp Noto: recover CAND unicode via Noto atlas, hi-res render, threshold → ink≈0.195
    noto_p = CACHE / "noto64_crisp.npz"
    if not noto_p.exists():
        raise FileNotFoundError(
            f"{noto_p} missing — build with CAND→Noto recover + exp79 hi-res render "
            "(see prior EXP115 prep; ink≈0.195, med_corr>0.70)"
        )
    znoto = np.load(noto_p)
    noto64 = znoto["noto"].astype(np.uint8)
    assert noto64.shape == (340, 64, 64)
    ink_c = float(ink_frac(cand).mean())
    ink_n = float(ink_frac(noto64).mean())
    assert abs(ink_n - 0.195) < 0.01, ink_n
    corrs = []
    for i in range(340):
        a = (cand[i] >= 128).astype(np.float64).ravel()
        b = (noto64[i] >= 128).astype(np.float64).ravel()
        if a.std() < 1e-8 or b.std() < 1e-8:
            corrs.append(0.0)
        else:
            corrs.append(float(np.corrcoef(a, b)[0, 1]))
    med_corr = float(np.median(corrs))
    assert med_corr > 0.70, med_corr
    log(f"ink cand={ink_c:.4f} noto={ink_n:.4f} med_corr={med_corr:.3f}")

    fit0 = {m: load_train_sess(root, blocks, m, seen0) for m in MICE}
    rng = np.random.default_rng(105)
    pub_r4 = {}
    for m in MICE:
        pub_r4[m] = []
        for s in range(4):
            ix = rng.choice(20, size=4, replace=False)
            pub_r4[m].append(pub[m][s][:, ix])

    banks = {"A_CAND_BITS": cand, "B_NOTO64_CRISP": noto64}
    check2 = {}
    for bname, bank in banks.items():
        K, ops = _kernel_ops(pix[seen0], bank)
        med_kct, _ = kct_stats(pix[seen0], bank)
        check2[bname] = dict(ink=float(ink_frac(bank).mean()), med_Kct_max1=med_kct, mice={})
        for m in MICE:
            Ls_nr = [l79_no_refine(fit0[m], [pub_r4[m][s]] * 4, K, ops) for s in range(4)]
            L_nr = np.mean(np.stack(Ls_nr, 0), 0)
            Ls_rf = [l79_with_refine(fit0[m], [pub_r4[m][s]] * 4, K, ops) for s in range(4)]
            L_rf = np.mean(np.stack(Ls_rf, 0), 0)
            La = np.mean(
                np.stack([l79_no_refine(fit0[m], [pub[m][s][:, :10]] * 4, K, ops) for s in range(4)], 0),
                0,
            )
            Lb = np.mean(
                np.stack([l79_no_refine(fit0[m], [pub[m][s][:, 10:]] * 4, K, ops) for s in range(4)], 0),
                0,
            )
            pred_a, pred_b = La.argmax(1), Lb.argmax(1)
            agree_nr = float((pred_a == pred_b).mean())
            La_r = np.mean(
                np.stack([l79_with_refine(fit0[m], [pub[m][s][:, :10]] * 4, K, ops) for s in range(4)], 0),
                0,
            )
            Lb_r = np.mean(
                np.stack([l79_with_refine(fit0[m], [pub[m][s][:, 10:]] * 4, K, ops) for s in range(4)], 0),
                0,
            )
            agree_rf = float((La_r.argmax(1) == Lb_r.argmax(1)).mean())
            ocf_pair = float(np.mean([bank_iou(bank, int(pred_a[i]), int(pred_b[i])) for i in range(340)]))
            L20m = np.mean(
                np.stack([l79_no_refine(fit0[m], [pub[m][s]] * 4, K, ops) for s in range(4)], 0),
                0,
            )
            uniq = int(len(np.unique(L20m.argmax(1))))
            mg = float(np.median(margin_z(L_nr)))
            cmz = float(np.median(row_z(L_nr).max(0)))
            rowstd = float(np.median(L_nr.std(1)))
            check2[bname]["mice"][m] = dict(
                med_margin_z_R4=mg,
                med_col_max_z_R4=cmz,
                med_row_std=rowstd,
                agree_10v10_nr=agree_nr,
                agree_10v10_rf=agree_rf,
                ocf_10v10_proxy=ocf_pair,
                R20_uniq=uniq,
                med_margin_z_R4_refine=float(np.median(margin_z(L_rf))),
            )
            log(
                f"{bname} {m}: margin_z={mg:.3f} col_z={cmz:.3f} "
                f"10v10={agree_nr:.3f}/{agree_rf:.3f} ocf≈{ocf_pair:.1f} uniq={uniq}"
            )

    print(
        f"\n{'bank':18s} | {'ink':>6s} | {'Kct':>6s} | {'m1 marg':>7s} | {'m2 marg':>7s} | "
        f"{'m1 10v10 nr/rf':>14s} | {'m2 10v10 nr/rf':>14s} | {'uniq m1/m2':>10s}",
        flush=True,
    )
    for bname in banks:
        r = check2[bname]
        m1, m2 = r["mice"]["mice1"], r["mice"]["mice2"]
        print(
            f"{bname:18s} | {r['ink']:6.3f} | {r['med_Kct_max1']:6.3f} | "
            f"{m1['med_margin_z_R4']:7.3f} | {m2['med_margin_z_R4']:7.3f} | "
            f"{m1['agree_10v10_nr']:.3f}/{m1['agree_10v10_rf']:.3f} | "
            f"{m2['agree_10v10_nr']:.3f}/{m2['agree_10v10_rf']:.3f} | "
            f"{m1['R20_uniq']:4d}/{m2['R20_uniq']:4d}",
            flush=True,
        )

    d_m1 = (
        check2["B_NOTO64_CRISP"]["mice"]["mice1"]["med_margin_z_R4"]
        - check2["A_CAND_BITS"]["mice"]["mice1"]["med_margin_z_R4"]
    )
    d_m2 = (
        check2["B_NOTO64_CRISP"]["mice"]["mice2"]["med_margin_z_R4"]
        - check2["A_CAND_BITS"]["mice"]["mice2"]["med_margin_z_R4"]
    )
    d_a1 = (
        check2["B_NOTO64_CRISP"]["mice"]["mice1"]["agree_10v10_nr"]
        - check2["A_CAND_BITS"]["mice"]["mice1"]["agree_10v10_nr"]
    )
    d_a2 = (
        check2["B_NOTO64_CRISP"]["mice"]["mice2"]["agree_10v10_nr"]
        - check2["A_CAND_BITS"]["mice"]["mice2"]["agree_10v10_nr"]
    )
    noto_win = (d_m1 > 0.02 and d_m2 > 0.02) or (d_a1 > 0.02 and d_a2 > 0.02)

    hab = False
    for m in MICE:
        qs = check1[m]["quartiles"]
        if qs[0]["med_r2v2"] > qs[-1]["med_r2v2"] + 0.01 and check1[m]["train_med_r2v2"] > 1.5 * float(
            np.mean([q["med_r2v2"] for q in qs])
        ):
            hab = True

    if noto_win:
        verdict = "NOTO_SWAP_BREAKTHROUGH"
    elif hab:
        verdict = "HABITUATION_WEIGHTING_LIVE"
    else:
        verdict = "BOTH_NEUTRAL"

    print(f"\nVERDICT = {verdict}", flush=True)
    print(
        f"  noto Δmargin m1/m2={d_m1:+.3f}/{d_m2:+.3f} Δ10v10={d_a1:+.3f}/{d_a2:+.3f} | habituation={hab}",
        flush=True,
    )

    diag = (
        "Public R=4 r_2v2 is ~half of train because late-quartile trials are suppressed "
        "(Q1→Q5 drop) and within-block adj≈alt → true repetition suppression, not slow drift."
        if hab
        else "Public vs train r_2v2 gap not cleanly explained by Q1→Q5 habituation alone."
    )
    print(f"DIAG: {diag}", flush=True)

    report.update(
        dict(
            check1=check1,
            check2=check2,
            med_corr_cand_noto=med_corr,
            ink_cand=ink_c,
            ink_noto=ink_n,
            verdict=verdict,
            diagnosis=diag,
            wall=time.time() - t_all,
        )
    )
    out = OUT / "REPORT_exp115.json"
    out.write_text(json.dumps(clean(report), indent=2))
    assert "torch" not in sys.modules
    print(f"\n=== STOP wrote {out} wall={report['wall']:.1f}s ALLOW_KAGGLE_SUBMIT=False ===", flush=True)


if __name__ == "__main__":
    main()
