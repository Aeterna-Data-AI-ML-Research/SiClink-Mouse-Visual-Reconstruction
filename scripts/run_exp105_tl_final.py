#!/usr/bin/env python3
"""EXP105_TL_FINAL — <=60s CPU forensic: Public T1 paradox (un-balanced L79) + exp74 cores."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("COPYFILE_DISABLE", "1")

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

import numpy as np

from scripts.exp32_gaussian import add_evidence
from scripts.exp32_promoted import latency_features, read_recording, refine_unseen
from scripts.exp32_task1_agreement import estimates
from scripts.exp39_spatial_evidence import SpatialEvidence, spatial_operators
from scripts.run_exp29_gain39_timing import gain_ll
from scripts.run_exp32_overnight import make_kernel, rich_features
from siclink.exp28_krr_assign.baseline import load_block
from siclink.exp84_forward_v1_twin.v3_gallery import unseen_ids
from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds
from siclink.exp98_truth.common import load_cand_bits

OUT = ROOT / "runs/exp105_t1_paradox"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = ROOT / ".cache_tmp/exp105_t1_paradox"
CACHE.mkdir(parents=True, exist_ok=True)
BAG = ROOT / ".cache_tmp/exp85_refit2748_local"
MICE = ("mice1", "mice2")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|e105] {msg}", flush=True)


def wall(t0: float) -> float:
    return time.time() - t0


def print_snip(path: Path, start_pat: str, n: int, tag: str) -> None:
    lines = path.read_text().splitlines()
    i = next(j for j, l in enumerate(lines) if start_pat in l)
    print(f"--- {tag} {path.name}:{i+1} ---", flush=True)
    for k, l in enumerate(lines[i : i + n], i + 1):
        print(f"{k:4d}| {l}", flush=True)


def row_z(L: np.ndarray) -> np.ndarray:
    L = np.asarray(L, np.float64)
    return (L - L.mean(1, keepdims=True)) / (L.std(1, keepdims=True) + 1e-8)


def margin_stats(L: np.ndarray) -> dict:
    Z = row_z(L)
    order = np.argsort(Z, 1)
    top1 = Z[np.arange(len(Z)), order[:, -1]]
    top2 = Z[np.arange(len(Z)), order[:, -2]]
    col_max = Z.max(0)
    return dict(
        med_row_top1_z=float(np.median(top1)),
        p10_row_top1_z=float(np.percentile(top1, 10)),
        med_margin_z=float(np.median(top1 - top2)),
        p10_col_max_z=float(np.percentile(col_max, 10)),
        med_col_max_z=float(np.median(col_max)),
        col_max=col_max.astype(np.float32),
    )


def make_kern(pix_seen: np.ndarray, bank: np.ndarray):
    xy = np.concatenate([pix_seen.astype("f") / 255, bank.astype("f") / 255])
    ids = np.arange(len(pix_seen))
    unk = np.arange(len(pix_seen), len(xy))
    K = make_kernel(rich_features(xy), ids, unk)
    ops = spatial_operators(xy, ids, unk, K)
    return K, ops


def l79_no_refine(fit_raw, query_raw, kernel, ops) -> np.ndarray:
    profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in fit_raw]
    fit = [latency_features(x, p) for x, p in zip(fit_raw, profiles)]
    q = [latency_features(x, p) for x, p in zip(query_raw, profiles)]
    rates, w, _ = estimates(fit, kernel, None)
    model = SpatialEvidence(fit, kernel, ops)
    aux = [model.score(x, i, w[i], True) for i, x in enumerate(q)]
    counts = [x.sum(1) for x in q]
    Ls = [add_evidence(gain_ll(c, r, wi), a, 1.5) for c, r, wi, a in zip(counts, rates, w, aux)]
    return np.mean(np.stack([np.asarray(x, np.float32) for x in Ls], 0), 0)


def l79_with_refine(fit_raw, query_raw, kernel, ops) -> np.ndarray:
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


def load_cubes(root, blocks, mouse, glyph_ids):
    out = []
    for s in range(1, 5):
        e = next(x for x in blocks if x["split"] == "train" and x["mouse"] == mouse and x["session"] == f"session{s}")
        raw, _ = read_recording(root, e)
        out.append(raw[glyph_ids])
    return out


def load_public(root, blocks, mouse):
    out = []
    for s in range(1, 5):
        e = next(
            x
            for x in blocks
            if x.get("task") == "task1" and x["mouse"] == mouse and x["session"] == f"session{s}" and x.get("split") == "test"
        )
        U = int(e["n_units"])
        d = load_block(root / e["path"], U, windows=[(i, i + 1) for i in range(25)])
        assert np.unique(np.diff(d["gp"])).tolist() == [20]
        out.append(d["X"].reshape(340, 20, U, 25).astype(np.float32))
    return out


def main():
    t_all = time.time()
    report = dict(experiment="EXP105_TL_FINAL", ALLOW_KAGGLE_SUBMIT=False, steps={})
    rng = np.random.default_rng(105)

    # ── Step 0 ──
    t0 = time.time()
    print("=== STEP0 Pre-Flight ===", flush=True)
    assert BAG.exists(), BAG
    z79 = np.load(BAG / "public_L79_R20.npz", allow_pickle=True)
    L79_pub = z79["logits"].astype(np.float32)
    assert L79_pub.shape == (8, 340, 340)
    print(f"cached public_L79_R20 logits={L79_pub.shape} min={L79_pub.min():.4g} max={L79_pub.max():.4g}", flush=True)
    print(f"cached public_L79_R10a/b = {(BAG/'public_L79_R10a.npy').exists()}", flush=True)
    cand = load_cand_bits()
    bitmap_note = (
        "Public Task1 L79 bank = CAND_BITS.b64 (340×64×64), as in gem1/exp98 "
        "(_kernel_ops(pix[seen0], cand)). CV f4 bank = pictures.npz unseen fold-4 glyphs. "
        "exp85 g16_pub_noto340.npy is (340,16,48,48) hi-res feature pack for fusion — NOT the L79 KRR bitmap."
    )
    print(f"BITMAP_SOURCE: {bitmap_note}", flush=True)
    report["steps"]["step0"] = dict(bitmap_source=bitmap_note, wall=wall(t0))
    log(f"Step0 wall={wall(t0):.2f}s")

    root = load_paths().official
    if not (root / "catalog.json").exists():
        root = ROOT / "data/official_dataset"
    blocks = json.loads((root / "catalog.json").read_text())["blocks"]
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype(np.uint8)
    patch_validation_folds()
    ids0 = load_fold_ids(0)
    seen0, unseen0 = ids0.seen.astype(np.int64), ids0.unseen.astype(np.int64)
    unseen4 = unseen_ids(img, 4).astype(np.int64)
    unseen5 = unseen_ids(img, 5).astype(np.int64)
    seen4 = np.setdiff1d(np.arange(len(img)), unseen4)
    assert len(unseen4) == 340 and len(set(unseen4) & set(unseen5)) == 0

    bank_cv = pix[unseen4]
    fake_slots = rng.choice(340, size=34, replace=False)
    fake_src = rng.choice(unseen5, size=34, replace=False)
    bank_fake = bank_cv.copy()
    bank_fake[fake_slots] = pix[fake_src]
    real_slots = np.setdiff1d(np.arange(340), fake_slots)
    bank_pub = cand  # CAND_BITS

    # ── Step 1 ──
    t1 = time.time()
    print("\n=== STEP1 SNR-Matched Margin Audit ===", flush=True)
    Lpath = CACHE / "logits_v2.npz"
    if Lpath.exists():
        zl = np.load(Lpath)
        Lstore = {k: zl[k] for k in zl.files}
    else:
        Lstore = {}

    required = []
    for mouse in MICE:
        required += [f"{mouse}_ss", f"{mouse}_fake", f"{mouse}_pub_r4", f"{mouse}_pool", f"{mouse}_pub20_nr", f"{mouse}_pub20_wr"]
        required += [f"{mouse}_blk{s}_nr" for s in range(4)]
        required += [f"{mouse}_r10a_s{s}" for s in range(4)] + [f"{mouse}_r10b_s{s}" for s in range(4)]
    warm = all(k in Lstore for k in required)

    fit4 = q4 = fit0 = pub = None
    K_cv = ops_cv = K_fk = ops_fk = K_pb = ops_pb = None

    def need(key, fn):
        if key not in Lstore:
            t = time.time()
            Lstore[key] = np.asarray(fn(), np.float32)
            log(f"  {key} wall={time.time()-t:.2f}s shape={Lstore[key].shape}")
            np.savez_compressed(Lpath, **Lstore)
        return Lstore[key]

    if warm:
        log(f"logits WARM ({len(Lstore)} keys) — stats-only path")
    else:
        neural_p = CACHE / "neural_v2.npz"
        if neural_p.exists():
            zn = np.load(neural_p)
            fit4 = {m: [zn[f"fit4_{m}_s{s}"] for s in range(4)] for m in MICE}
            q4 = {m: [zn[f"q4_{m}_s{s}"] for s in range(4)] for m in MICE}
            fit0 = {m: [zn[f"fit0_{m}_s{s}"] for s in range(4)] for m in MICE}
            pub = {m: [zn[f"pub_{m}_s{s}"] for s in range(4)] for m in MICE}
            log("neural cache hit")
        else:
            fit4, q4, fit0, pub = {}, {}, {}, {}
            for mouse in MICE:
                fit4[mouse] = load_cubes(root, blocks, mouse, seen4)
                q4[mouse] = load_cubes(root, blocks, mouse, unseen4)
                fit0[mouse] = load_cubes(root, blocks, mouse, seen0)
                pub[mouse] = load_public(root, blocks, mouse)
            np.savez_compressed(
                neural_p,
                **{f"fit4_{m}_s{s}": fit4[m][s] for m in MICE for s in range(4)},
                **{f"q4_{m}_s{s}": q4[m][s] for m in MICE for s in range(4)},
                **{f"fit0_{m}_s{s}": fit0[m][s] for m in MICE for s in range(4)},
                **{f"pub_{m}_s{s}": pub[m][s] for m in MICE for s in range(4)},
            )
            log(f"neural cache built wall={wall(t1):.1f}s")
        t_k = time.time()
        K_cv, ops_cv = make_kern(pix[seen4], bank_cv)
        K_fk, ops_fk = make_kern(pix[seen4], bank_fake)
        K_pb, ops_pb = make_kern(pix[seen0], bank_pub)
        log(f"kernels wall={time.time()-t_k:.1f}s")

    step1 = {m: {} for m in MICE}
    for mouse in MICE:
        def L_ss():
            # True single-session: fit+query same day, R=4; mean over 4 days
            Ls = [l79_no_refine([fit4[mouse][s]], [q4[mouse][s]], K_cv, ops_cv) for s in range(4)]
            return np.mean(np.stack(Ls, 0), 0)

        def L_fake():
            Ls = [l79_no_refine([fit4[mouse][s]], [q4[mouse][s]], K_fk, ops_fk) for s in range(4)]
            return np.mean(np.stack(Ls, 0), 0)

        def L_pool():
            return l79_no_refine(fit4[mouse], q4[mouse], K_cv, ops_cv)

        def L_pub_r4():
            Ls = []
            for s in range(4):
                reps = rng.choice(20, size=4, replace=False)
                q1 = pub[mouse][s][:, reps]
                Ls.append(l79_no_refine(fit0[mouse], [q1] * 4, K_pb, ops_pb))
            return np.mean(np.stack(Ls, 0), 0)

        def L_pub20_nr():
            return np.mean(
                np.stack([l79_no_refine(fit0[mouse], [pub[mouse][s]] * 4, K_pb, ops_pb) for s in range(4)], 0),
                0,
            )

        def L_pub20_wr():
            # bag refined logits mean over mouse's 4 sessions
            mi = 0 if mouse == "mice1" else 1
            return L79_pub[mi * 4 : (mi + 1) * 4].mean(0)

        regimes = {
            "CV_f4_SingleSess_R4": lambda: need(f"{mouse}_ss", L_ss),
            "CV_f4_10pct_Fake_R4": lambda: need(f"{mouse}_fake", L_fake),
            "Public_Subsampled_R4_NO_REFINE": lambda: need(f"{mouse}_pub_r4", L_pub_r4),
            "CV_f4_Pooled_B_R16": lambda: need(f"{mouse}_pool", L_pool),
            "Public_R20_NO_REFINE": lambda: need(f"{mouse}_pub20_nr", L_pub20_nr),
            "Public_R20_WITH_REFINE": lambda: need(f"{mouse}_pub20_wr", L_pub20_wr),
        }
        for name, getter in regimes.items():
            L = getter()
            st = margin_stats(L)
            step1[mouse][name] = {k: st[k] for k in st if k != "col_max"}
            step1[mouse][name]["_col_max"] = st["col_max"]

        L_fk = Lstore[f"{mouse}_fake"]
        col = row_z(L_fk).max(0)
        real_p05 = float(np.percentile(col[real_slots], 5))
        fake_p95 = float(np.percentile(col[fake_slots], 95))
        T_fake = 0.5 * (real_p05 + fake_p95)
        step1[mouse]["fake_calib"] = dict(
            real_306_med_col_z=float(np.median(col[real_slots])),
            fake_34_med_col_z=float(np.median(col[fake_slots])),
            real_p05=real_p05,
            fake_p95=fake_p95,
            T_fake=T_fake,
            fake_slots=fake_slots.tolist(),
        )
        log(f"{mouse} T_fake={T_fake:.3f} real_med={step1[mouse]['fake_calib']['real_306_med_col_z']:.3f} "
            f"fake_med={step1[mouse]['fake_calib']['fake_34_med_col_z']:.3f}")

    print("\n-- Step1 Controlled Margin Table --", flush=True)
    print(
        f"{'mouse':7s} | {'regime':32s} | {'med_top1':>8s} | {'p10_top1':>8s} | "
        f"{'med_marg':>8s} | {'p10_col':>8s} | {'med_col':>8s}",
        flush=True,
    )
    for mouse in MICE:
        for name in (
            "CV_f4_SingleSess_R4",
            "CV_f4_10pct_Fake_R4",
            "Public_Subsampled_R4_NO_REFINE",
            "CV_f4_Pooled_B_R16",
            "Public_R20_NO_REFINE",
            "Public_R20_WITH_REFINE",
        ):
            r = step1[mouse][name]
            print(
                f"{mouse:7s} | {name:32s} | {r['med_row_top1_z']:8.3f} | {r['p10_row_top1_z']:8.3f} | "
                f"{r['med_margin_z']:8.3f} | {r['p10_col_max_z']:8.3f} | {r['med_col_max_z']:8.3f}",
                flush=True,
            )
        fc = step1[mouse]["fake_calib"]
        print(
            f"  FAKE_CALIB {mouse}: real_306_med={fc['real_306_med_col_z']:.3f} "
            f"fake_34_med={fc['fake_34_med_col_z']:.3f} T_fake={fc['T_fake']:.3f}",
            flush=True,
        )
    report["steps"]["step1"] = dict(
        results={
            m: {
                k: ({kk: vv for kk, vv in v.items() if kk != "_col_max"} if isinstance(v, dict) else v)
                for k, v in step1[m].items()
            }
            for m in MICE
        },
        wall=wall(t1),
    )
    log(f"Step1 wall={wall(t1):.2f}s")

    # ── Step 2 ──
    t2 = time.time()
    print("\n=== STEP2 Un-Balanced 8-Block Orphan ===", flush=True)
    cols = []
    for mouse in MICE:
        for s in range(4):
            key = f"{mouse}_blk{s}_nr"
            L = need(key, lambda m=mouse, ss=s: l79_no_refine(fit0[m], [pub[m][ss]] * 4, K_pb, ops_pb))
            cols.append(margin_stats(L)["col_max"])
    cols = np.stack(cols, 0)
    m1_col, m2_col = cols[:4].mean(0), cols[4:].mean(0)
    corr = float(np.corrcoef(m1_col, m2_col)[0, 1])
    T_fake = float(np.mean([step1[m]["fake_calib"]["T_fake"] for m in MICE]))
    below = np.where((m1_col < T_fake) & (m2_col < T_fake))[0]
    qs = [5, 10, 25, 50, 75, 90]
    q_m1 = {f"p{q}": float(np.percentile(m1_col, q)) for q in qs}
    q_m2 = {f"p{q}": float(np.percentile(m2_col, q)) for q in qs}
    bottom = np.argsort(0.5 * (m1_col + m2_col))[:10]

    R10a = np.load(BAG / "public_L79_R10a.npy")
    R10b = np.load(BAG / "public_L79_R10b.npy")
    agree_ref, agree_nr = {}, {}
    for mi, mouse in enumerate(MICE):
        agree_ref[mouse] = float(
            np.mean([(R10a[mi * 4 + s].argmax(1) == R10b[mi * 4 + s].argmax(1)).mean() for s in range(4)])
        )
        acc = []
        for s in range(4):
            La = need(
                f"{mouse}_r10a_s{s}",
                lambda m=mouse, ss=s: l79_no_refine(fit0[m], [pub[m][ss][:, :10]] * 4, K_pb, ops_pb),
            )
            Lb = need(
                f"{mouse}_r10b_s{s}",
                lambda m=mouse, ss=s: l79_no_refine(fit0[m], [pub[m][ss][:, 10:]] * 4, K_pb, ops_pb),
            )
            acc.append(float((La.argmax(1) == Lb.argmax(1)).mean()))
        agree_nr[mouse] = float(np.mean(acc))

    print(f"corr(m1_col_z, m2_col_z) = {corr:.4f}", flush=True)
    print(f"T_fake={T_fake:.4f} n_below_T_fake (both) = {len(below)}", flush=True)
    print(f"m1 quantiles {q_m1}", flush=True)
    print(f"m2 quantiles {q_m2}", flush=True)
    print("bottom-10:", flush=True)
    for g in bottom:
        print(f"  g={int(g):3d}  m1={m1_col[g]:.3f}  m2={m2_col[g]:.3f}", flush=True)
    print(f"10v10 NO_REFINE:  m1={agree_nr['mice1']:.3f} m2={agree_nr['mice2']:.3f}", flush=True)
    print(f"10v10 WITH_REFINE: m1={agree_ref['mice1']:.3f} m2={agree_ref['mice2']:.3f}", flush=True)

    report["steps"]["step2"] = dict(
        corr_m1_m2=corr,
        T_fake=T_fake,
        n_below_T_fake=int(len(below)),
        below_ids=below.tolist(),
        quantiles_m1=q_m1,
        quantiles_m2=q_m2,
        bottom10=[{"g": int(g), "m1": float(m1_col[g]), "m2": float(m2_col[g])} for g in bottom],
        agree_10v10_NO_REFINE=agree_nr,
        agree_10v10_WITH_REFINE=agree_ref,
        wall=wall(t2),
    )
    log(f"Step2 wall={wall(t2):.2f}s")

    # ── Step 3 ──
    t3 = time.time()
    print("\n=== STEP3 exp74 Core Extraction ===", flush=True)
    print("chain: exp74_t2 → exp73_t2 → exp50_reliable_time (view) / exp50_temporal_filters (score_time)", flush=True)
    print_snip(ROOT / "scripts/exp35_residual_metric.py", "def view(", 14, "view")
    print_snip(ROOT / "scripts/exp50_temporal_filters.py", "def score_time(", 14, "score_time")
    print_snip(ROOT / "scripts/exp32_gaussian.py", "def signed_templates(", 6, "signed_templates")
    print_snip(ROOT / "scripts/exp73_t2.py", "def transfer(", 14, "transfer")
    report["steps"]["step3"] = dict(wall=wall(t3))
    log(f"Step3 wall={wall(t3):.2f}s")

    report["wall_total"] = wall(t_all)
    (OUT / "REPORT_exp105_tl.json").write_text(json.dumps(report, indent=2, default=float))
    print(f"\nWALL_TOTAL={report['wall_total']:.2f}s", flush=True)
    print("ALLOW_KAGGLE_SUBMIT=False STOP", flush=True)
    if report["wall_total"] > 60:
        print(f"WARNING: exceeded 60s by {report['wall_total']-60:.1f}s", flush=True)


if __name__ == "__main__":
    main()
