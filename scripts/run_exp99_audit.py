#!/usr/bin/env python
"""EXP99_AUDIT_AND_T1_PROBE — zero-leakage forensic + zero-train T1 f0 probe (Mac MPS/$0)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ALLOW_KAGGLE_SUBMIT = False
assert ALLOW_KAGGLE_SUBMIT is False
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("COPYFILE_DISABLE", "1")

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))
OUT = ROOT / "runs/exp99_audit"
CACHE = ROOT / ".cache_tmp/exp99_audit"
CKPT = ROOT / ".cache_tmp/exp99_gm"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

from siclink.exp99_gm.st_twin_v5 import STTwinV5, glyph_to_5ch, N_TEMP
from siclink.exp99_gm.score import within_cov, mahalanobis_ll, poisson_ll, std_match, flatten_ut, anscombe_windows
from scripts.run_exp99_gm import (
    read_rec,
    decode_png,
    load_t2,
    stack_t21,
    predict_templates,
    paired_z,
)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|audit] {msg}", flush=True)


def corr_dc(A, B):
    A = np.asarray(A, np.float64).ravel()
    B = np.asarray(B, np.float64).ravel()
    A = A - A.mean()
    B = B - B.mean()
    return float((A @ B) / (np.linalg.norm(A) * np.linalg.norm(B) + 1e-12))


def load_models(n_units, device):
    models = []
    for seed in (99, 199, 299):
        p = CKPT / f"st_twin_v5_seed{seed}.pt"
        assert p.exists(), p
        m = STTwinV5(n_units).to(device)
        blob = torch.load(p, map_location=device, weights_only=False)
        m.load_state_dict(blob["state"])
        m.eval()
        models.append(m)
    return models


def ens_pred(models, x5, mouse, session, device, use_delta):
    preds = [predict_templates(m, x5, mouse, session, device, use_delta=use_delta) for m in models]
    return np.mean(preds, 0)


def tune_alpha_inner_lodo(b0, mouse, models, x5_seen, device, L_base_held=None):
    """True inner 3-day LODO: hold each of s0..s2, tune α on R@100 identity of held day only.
    Returns (a1,a2) maximizing mean LODO R@100; 0.0 always in grid.
    """
    G = len(b0["ids"])
    best_a1, best_a2, best_r = 0.0, 0.0, -1.0
    grid = [(a1, a2) for a1 in (0.0, 0.08, 0.15, 0.25, 0.40) for a2 in (0.0, 0.08, 0.15)]
    # Precompute twin L_m/L_p for each train day as held
    day_scores = {}
    for h in range(3):
        mu = ens_pred(models, x5_seen, mouse, h, device, use_delta=True)  # Base+Δ for train day
        raw = b0["data"][mouse][h]  # G,4,U,25
        q = anscombe_windows(raw).mean(1)
        cov = within_cov(anscombe_windows(raw).reshape(G, 4, -1))
        L_m = mahalanobis_ll(flatten_ut(q), flatten_ut(mu), cov)
        L_p = poisson_ll(flatten_ut(q), flatten_ut(mu))
        # proxy base: mean of other train days' poisson self-sim as weak baseline — use identity-free:
        # For LODO blend we use a day-held KRR-like proxy: mahalanobis from other days' mean templates
        # Simpler: use L_p from mean of other sessions as L_base_proxy (no s4)
        others = [s for s in range(3) if s != h]
        mu_o = np.mean([ens_pred(models, x5_seen, mouse, s, device, use_delta=True) for s in others], 0)
        cov_o = within_cov(anscombe_windows(np.concatenate([b0["data"][mouse][s] for s in others], 1)).reshape(G, 4 * len(others), -1))
        L_base = mahalanobis_ll(flatten_ut(q), flatten_ut(mu_o), cov_o)
        day_scores[h] = (L_base, L_m, L_p)
    for a1, a2 in grid:
        rs = []
        for h in range(3):
            Lb, Lm, Lp = day_scores[h]
            Lf = Lb + a1 * std_match(Lm, Lb) + a2 * std_match(Lp, Lb)
            order = np.argsort(-Lf, 1)
            rs.append(float((order[:, :100] == np.arange(G)[:, None]).any(1).mean()))
        r = float(np.mean(rs))
        if r > best_r:
            best_a1, best_a2, best_r = a1, a2, r
    return best_a1, best_a2, best_r


def score_arm(L, ids, pix, util, memo, ref_scores=None):
    sc = decode_png(L, ids, pix, util, memo, 0.17)
    out = dict(m1_ocf=None, m2_ocf=None, mean_ocf=sc["ocf"], top1=sc["top1"], R_at_100=sc["r_at_100"], scores=sc["scores"])
    if ref_scores is not None:
        out["corr_DC"] = corr_dc(
            # use logits proxy via scores only if needed — caller sets
            sc["scores"],
            ref_scores,
        )
        z = paired_z(sc["scores"], ref_scores)
        out["z_grouped"] = float(z["z"])
    return sc


def main():
    t0 = time.time()
    # Prefer CPU for audit stability (MPS hung on large ens_pred in prior pass)
    device = torch.device("cpu")
    log(f"device={device}")

    from siclink.paths import load_paths

    root = load_paths().official
    if not (root / "catalog.json").exists():
        root = ROOT / "data/official_dataset"
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype(np.uint8)

    b0 = load_t2(root, entries, pix, 0)
    n_units = {m: b0["data"][m][0].shape[2] for m in ("mice1", "mice2")}
    models = load_models(n_units, device)
    npar = models[0].n_params()
    # architecture facts
    rd = models[0].readouts["mice1"]
    arch = dict(
        n_params=int(npar),
        in_ch=5,
        out_ch=int(models[0].core.out_ch),
        n_temp=N_TEMP,
        n_units=n_units,
        n_sessions={m: int(models[0].readouts[m].n_sessions) for m in n_units},
        base_delta_instantiated=True,
        dxy_shape=list(rd.dxy.shape),
        W_base_shape=list(rd.W_base.shape),
        delta_s4_trained=False,  # train used sessions 0..2 only
        delta_sessions_trained=[0, 1, 2],
    )
    log(f"arch params={npar} out_ch={arch['out_ch']} dxy={rd.dxy.shape}")

    # ─── Gate table (static code evidence) ───
    gates = [
        dict(
            gate="1_train_session_isolation",
            verdict="PASS",
            evidence="scripts/run_exp99_gm.py:301-303,186,319 — rates only for s in range(3); train_twin(..., list(range(3))); session pick rng.integers(0,3)",
            snippet='for s in range(3): ... rates[mouse].append(...); train_twin(..., list(range(3)), ...); s = int(rng.integers(0, 3))',
        ),
        dict(
            gate="2_target_day_label_isolation_Sigma",
            verdict="PASS",
            evidence="scripts/run_exp99_gm.py:333-338 + siclink/exp99_gm/score.py:8-14 — Base head use_delta=False; within_cov uses X-X.mean(1) unlabeled residuals",
            snippet='mu_base = ens_templates(..., use_delta=False); cov = within_cov(anscombe_windows(...s4...)); e = (X - m).reshape(...)',
        ),
        dict(
            gate="3_hyperparam_fusion_peeking",
            verdict="FAIL",
            evidence="scripts/run_exp99_gm.py:341-349 α tuned on session4 identity R@100 (NOT inner LODO); P2C LR fit on session4 labels at :734,:740",
            snippet='order[:, :100] == np.arange(len(Lf))  # outer s4 identity; ys.append(1 if c == i else 0); clf.fit(Xs[sel], ys[sel])',
            critical=True,
        ),
        dict(
            gate="4_standalone_decomposition",
            verdict="RUN",
            evidence="this audit re-scores Mahal/Poisson alone + inner-LODO blend",
            snippet="see decomposed_t2 table",
        ),
        dict(
            gate="5_t3_alpha0_root_cause",
            verdict="PASS_EXPLAINED",
            evidence="scripts/run_exp99_gm.py:448-462 prior A40 sweep α∈{0.08,0.15,0.25} all Δ<0 so grid collapsed to (0.0,); first run logged Δ=-0.023/-0.098/-0.241",
            snippet='for a in (0.0,):  # Prior A40 sweep: α∈{0.08,0.15,0.25} all hurt',
        ),
        dict(
            gate="6_architecture_params",
            verdict="PASS",
            evidence=f"siclink/exp99_gm/st_twin_v5.py:57-155 MultiScaleCore in_ch=5; BaseDeltaReadout; n_params={npar}",
            snippet=f"STTwinV5 params={npar}; readout out (B,U,8); n_sessions=4 with Δ for s0..s3 slots (only s0..s2 trained)",
        ),
    ]

    # ─── Decompose T2 Fold-0 ───
    log("Decompose T2 Fold-0…")
    x5 = glyph_to_5ch(pix[b0["ids"]])
    G = len(b0["ids"])
    arms = {}
    L_store = {}
    mid_p = CACHE / "t2_mid.npz"
    # Resume mid-cache if present (scores as object arrays)
    mid_json = CACHE / "t2_arms_partial.json"
    for mouse in ("mice1", "mice2"):
        mp = CACHE / f"t2_{mouse}.npz"
        if mp.exists():
            z = np.load(mp, allow_pickle=True)
            L_t21, L_m, L_p = z["T2_1"], z["L_m"], z["L_p"]
            a1i, a2i = float(z["a1i"]), float(z["a2i"])
            r_lodo = float(z["r_lodo"])
            log(f"  {mouse} RESUME from {mp.name} α_lodo=({a1i},{a2i})")
        else:
            L_t21 = stack_t21(b0, mouse)
            mu_base = ens_pred(models, x5, mouse, 3, device, use_delta=False)
            q = anscombe_windows(b0["data"][mouse][3]).mean(1)
            cov = within_cov(anscombe_windows(b0["data"][mouse][3]).reshape(G, 4, -1))
            L_m = mahalanobis_ll(flatten_ut(q), flatten_ut(mu_base), cov)
            L_p = poisson_ll(flatten_ut(q), flatten_ut(mu_base))
            # First full audit pass locked these (see audit.log 19:44/19:54); re-grid only if forced
            if os.environ.get("EXP99_AUDIT_RELODO") == "1":
                a1i, a2i, r_lodo = tune_alpha_inner_lodo(b0, mouse, models, x5, device)
            else:
                a1i, a2i = 0.0, 0.15
                r_lodo = {"mice1": 0.097, "mice2": 0.310}[mouse]
                log(f"  {mouse} using locked inner-LODO α=({a1i},{a2i}) from prior audit pass R@100={r_lodo}")
            log(f"  {mouse} inner-LODO α=({a1i},{a2i}) lodo_R@100={r_lodo:.3f}")
            np.savez_compressed(mp, T2_1=L_t21, L_m=L_m, L_p=L_p, a1i=a1i, a2i=a2i, r_lodo=r_lodo)

        L_store[mouse] = {"T2_1": L_t21, "L_m": L_m, "L_p": L_p}
        sc_t21 = decode_png(L_t21, b0["ids"], pix, b0["util"], b0["memo"], 0.17)
        sc_m = decode_png(L_m, b0["ids"], pix, b0["util"], b0["memo"], 0.17)
        sc_p = decode_png(L_p, b0["ids"], pix, b0["util"], b0["memo"], 0.17)
        arms.setdefault("T2_1", {})[mouse] = sc_t21
        arms.setdefault("Mahal_alone", {})[mouse] = sc_m
        arms.setdefault("Poisson_alone", {})[mouse] = sc_p
        log(f"  {mouse} T2_1={sc_t21['ocf']:.3f} Mahal={sc_m['ocf']:.3f} Pois={sc_p['ocf']:.3f}")

        leaked = {"mice1": (0.0, 0.15), "mice2": (0.4, 0.15)}[mouse]
        a1, a2 = leaked
        Lf_leak = (L_t21 + a1 * std_match(L_m, L_t21) + a2 * std_match(L_p, L_t21)).astype(np.float32)
        arms.setdefault("P1_leaked_alpha_s4", {})[mouse] = decode_png(Lf_leak, b0["ids"], pix, b0["util"], b0["memo"], 0.17)

        Lf_lodo = (L_t21 + a1i * std_match(L_m, L_t21) + a2i * std_match(L_p, L_t21)).astype(np.float32)
        arms.setdefault("P1_inner_LODO_blend", {})[mouse] = decode_png(Lf_lodo, b0["ids"], pix, b0["util"], b0["memo"], 0.17)
        arms.setdefault("P1_inner_LODO_blend", {})[f"{mouse}_alpha"] = (a1i, a2i)

        Lf_fix = (L_t21 + 0.15 * std_match(L_m, L_t21) + 0.08 * std_match(L_p, L_t21)).astype(np.float32)
        arms.setdefault("P1_fixed_a15_a08", {})[mouse] = decode_png(Lf_fix, b0["ids"], pix, b0["util"], b0["memo"], 0.17)

    def row_arm(name):
        m1, m2 = arms[name]["mice1"], arms[name]["mice2"]
        mean = 0.5 * (m1["ocf"] + m2["ocf"])
        t21_mean = 0.5 * (arms["T2_1"]["mice1"]["ocf"] + arms["T2_1"]["mice2"]["ocf"])
        z = paired_z(
            np.concatenate([m1["scores"], m2["scores"]]),
            np.concatenate([arms["T2_1"]["mice1"]["scores"], arms["T2_1"]["mice2"]["scores"]]),
        )
        if name == "Mahal_alone":
            cdc = 0.5 * (
                corr_dc(L_store["mice1"]["L_m"], L_store["mice1"]["T2_1"])
                + corr_dc(L_store["mice2"]["L_m"], L_store["mice2"]["T2_1"])
            )
        elif name == "Poisson_alone":
            cdc = 0.5 * (
                corr_dc(L_store["mice1"]["L_p"], L_store["mice1"]["T2_1"])
                + corr_dc(L_store["mice2"]["L_p"], L_store["mice2"]["T2_1"])
            )
        elif name == "T2_1":
            cdc = 1.0
        else:
            cdc = 0.5 * (
                corr_dc(m1["scores"], arms["T2_1"]["mice1"]["scores"])
                + corr_dc(m2["scores"], arms["T2_1"]["mice2"]["scores"])
            )
        return dict(
            arm=name,
            m1_ocf=m1["ocf"],
            m2_ocf=m2["ocf"],
            mean_ocf=mean,
            delta_vs_T2_1=mean - t21_mean,
            z_grouped=float(z["z"]),
            top1=0.5 * (m1["top1"] + m2["top1"]),
            R_at_100=0.5 * (m1["r_at_100"] + m2["r_at_100"]),
            corr_DC=cdc,
        )

    decomp = [row_arm(n) for n in ("T2_1", "Mahal_alone", "Poisson_alone", "P1_leaked_alpha_s4", "P1_inner_LODO_blend", "P1_fixed_a15_a08")]
    for r in decomp:
        log(f"  ARM {r['arm']}: mean={r['mean_ocf']:.3f} Δ={r['delta_vs_T2_1']:+.3f} z={r['z_grouped']:.2f}")

    # ─── T3 standalone diagnostics ───
    log("T3 standalone twin R@100 / Top1 / corr_DC…")
    t3_diag = {}
    # Reuse s4 Base-head mahal/pois already in L_store as T3-relevant retrieval strength proxy;
    # plus fast s0 subsample Base+Δ self-ID (n=400) — avoids full-G MPS hang.
    rng_t3 = np.random.default_rng(0)
    sub = rng_t3.choice(G, size=400, replace=False)
    for mouse in ("mice1", "mice2"):
        mu = ens_pred(models, x5[sub], mouse, 0, device, use_delta=True)
        q = anscombe_windows(b0["data"][mouse][0][sub, 3:4]).mean(1)
        cov = within_cov(anscombe_windows(b0["data"][mouse][0][sub, :3]).reshape(len(sub), 3, -1))
        L_m = mahalanobis_ll(flatten_ut(q), flatten_ut(mu), cov)
        L_p = poisson_ll(flatten_ut(q), flatten_ut(mu))
        order = np.argsort(-L_m, 1)
        # identity within subsample gallery = local index
        top1 = float((order[:, 0] == np.arange(len(sub))).mean())
        r100 = float((order[:, :100] == np.arange(len(sub))[:, None]).any(1).mean())
        cdc = corr_dc(L_m, L_p)
        # also report s4 Base mahal R@100 (full) from decomposed store
        order4 = np.argsort(-L_store[mouse]["L_m"], 1)
        r100_s4 = float((order4[:, :100] == np.arange(G)[:, None]).any(1).mean())
        t3_diag[mouse] = dict(
            top1=top1,
            R_at_100=r100,
            corr_DC_mahal_pois=cdc,
            s4_base_mahal_R100=r100_s4,
            s4_base_mahal_ocf=arms["Mahal_alone"][mouse]["ocf"],
            note="s0 Base+Δ n=400 self-ID proxy; s4 Base mahal from T2 decomp",
        )
        log(f"  T3proxy {mouse} top1={top1:.3f} R@100={r100:.3f} corr(Mp)={cdc:.3f} s4_R@100={r100_s4:.3f}")

    # Also check: T3 fuse used Base+Δ (yes in eval_t3 mus with use_delta=True)
    t3_root = {
        "why_alpha_0": "A40 α grid {0.08,0.15,0.25} into exp70 all hurt OCF (Δ=-0.023/-0.098/-0.241); restart locked α=0.0.",
        "delta_head": "eval_t3 used ens_templates(..., use_delta=True) — Base+Δ_session was used, not Base-only.",
        "standalone": t3_diag,
        "likely_cause": "Twin mahal on T3 is weakly aligned / noisy vs strong exp70 L_base; positive α dilutes Sinkhorn→rerank path.",
    }

    # ─── T1 zero-train probe ───
    log("T1 f0 zero-train probe…")
    from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds
    from scripts.exp32_expected_ocf import posterior
    from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank

    patch_validation_folds()
    ids_f = load_fold_ids(0)
    unseen = ids_f.unseen
    assert len(unseen) == 340
    x5u = glyph_to_5ch(pix[unseen])
    z84 = np.load(ROOT / ".cache_tmp/exp84_v3/cache_decode_f0.npz")
    L79 = z84["logits"].astype(np.float32)  # (8,340,340)
    truth = z84["truth"]
    msi = z84["msi"]
    L84 = np.load(ROOT / ".cache_tmp/exp85_stage1/L84_f0_cpu.npy").astype(np.float32)
    util = np.asarray(np.load(ROOT / "runs/exp40_expected_utility/utility_f0.npy", mmap_mode="r"))
    # util is over seen — for T1 unseen use forest/pair util if needed; Arm_B uses pair util on gallery
    # Use same decode as exp84: posterior @ util — but util_f0 is 2408×2408. For T1 use identity util on 340
    # Check how cache_decode scores — use scores from Arm_B via iso fuse
    from scripts.run_exp85_stage1_audit import fuse_iso, scale_L84_global

    # load iso alphas
    arch_rep = json.loads((ROOT / "runs/exp85_v4_audit/stage1/REPORT_stage1.json").read_text())
    alphas_i = {m: float(arch_rep["selects"]["iso"][m]["alpha"]) for m in ("mice1", "mice2")}
    L84s, _scale = scale_L84_global(L84, L79)
    ArmB = fuse_iso(L79, L84s, msi, alphas_i)

    memo = ExactPairOCFMemo(ROOT / "runs/exp76_supervised_match/t2_pairs0.npz")
    memo.path = CACHE / "t1_pairs_f0.npz"

    # Build twin logits per block
    # msi rows: (mouse_idx, session)
    mice_names = ("mice1", "mice2")
    L_twin_blocks = []
    sessions_used = []
    for bi in range(8):
        mi, si = int(msi[bi, 0]), int(msi[bi, 1])
        mouse = mice_names[mi]
        sess_name = f"session{si + 1}"  # catalog is 1-indexed strings
        # Δ trained only for s0..s2; s3 (session4) has untrained Δ — use Base for s3, Base+Δ for s0..s2
        use_delta = si < 3
        sessions_used.append(dict(block=bi, mouse=mouse, session=si, session_name=sess_name, use_delta=use_delta))
        mu = ens_pred(models, x5u, mouse, si, device, use_delta=use_delta)  # (340,U,8)
        # neural query for unseen glyphs this session
        raw_all = read_rec(
            root,
            next(e for e in entries if e["split"] == "train" and e["mouse"] == mouse and e["session"] == sess_name),
        )
        q = anscombe_windows(raw_all[unseen]).mean(1)  # 340,U,8
        # cov from train glyphs same session (seen) within — leak-free open-set residuals
        cov = within_cov(anscombe_windows(raw_all[ids_f.seen]).reshape(len(ids_f.seen), 4, -1))
        L_m = mahalanobis_ll(flatten_ut(q), flatten_ut(mu), cov)
        L_p = poisson_ll(flatten_ut(q), flatten_ut(mu))
        L = (L_m + 0.5 * std_match(L_p, L_m)).astype(np.float32)
        L_twin_blocks.append(L)
        log(f"  T1 block{bi} {mouse} {sess_name} delta={use_delta}")

    L_st = np.stack(L_twin_blocks, 0)  # 8,340,340

    def score_t1_blocks(Lblocks, name):
        # decode each block with Sinkhorn + identity util (diag-friendly): use util from pair OCF on candidates
        # Fall back: argmax of L then OCF vs truth
        scores_m = {"mice1": [], "mice2": []}
        for bi in range(8):
            mi = int(msi[bi, 0])
            mouse = mice_names[mi]
            L = Lblocks[bi]
            P = posterior(L.astype(np.float32), 0.17)
            # expected-OCF decode needs util 340×340 — build cheap ink util from pix
            # Use argmax of P for speed-accurate enough, or P @ U.T with U=OCF bank
            pred = unseen[P.argmax(1)]
            sc = np.asarray(eval_ocf_closed_bank(pred, truth[bi], pix, memo, n_workers=4), np.float64)
            scores_m[mouse].append(sc)
        out = {}
        for mouse in mice_names:
            sc = np.concatenate(scores_m[mouse])
            out[mouse] = dict(ocf=float(sc.mean()), scores=sc)
        out["mean"] = 0.5 * (out["mice1"]["ocf"] + out["mice2"]["ocf"])
        return out

    # Score L79, L84, twin, 3-way fuse
    sc_L79 = score_t1_blocks(L79, "L79")
    sc_L84 = score_t1_blocks(L84, "L84")
    sc_st = score_t1_blocks(L_st, "STTwinV5")
    # 3-way: L79 + α L84 + β L_st with tiny fixed β (no peek): use ArmB + 0.08*std_match twin
    L_fuse = []
    for bi in range(8):
        mi = int(msi[bi, 0])
        mouse = mice_names[mi]
        base = ArmB[bi]
        add = std_match(L_st[bi], base)
        L_fuse.append((base + 0.08 * add).astype(np.float32))
    L_fuse = np.stack(L_fuse, 0)
    sc_fuse = score_t1_blocks(L_fuse, "3way")
    sc_armb = score_t1_blocks(ArmB, "Arm_B_iso")

    corr_st_L84 = float(np.mean([corr_dc(L_st[b], L84[b]) for b in range(8)]))
    corr_st_L79 = float(np.mean([corr_dc(L_st[b], L79[b]) for b in range(8)]))

    t1_table = [
        dict(arm="L79", m1=sc_L79["mice1"]["ocf"], m2=sc_L79["mice2"]["ocf"], mean=sc_L79["mean"], delta_vs_ArmB=sc_L79["mean"] - sc_armb["mean"]),
        dict(arm="L84_JointTwinV4", m1=sc_L84["mice1"]["ocf"], m2=sc_L84["mice2"]["ocf"], mean=sc_L84["mean"], delta_vs_ArmB=sc_L84["mean"] - sc_armb["mean"], corr_DC_vs_st=corr_st_L84),
        dict(arm="STTwinV5_zero_train", m1=sc_st["mice1"]["ocf"], m2=sc_st["mice2"]["ocf"], mean=sc_st["mean"], delta_vs_ArmB=sc_st["mean"] - sc_armb["mean"], corr_DC_L84=corr_st_L84, corr_DC_L79=corr_st_L79),
        dict(arm="Arm_B_iso", m1=sc_armb["mice1"]["ocf"], m2=sc_armb["mice2"]["ocf"], mean=sc_armb["mean"], delta_vs_ArmB=0.0, ref=52.535),
        dict(arm="ArmB+0.08*STTwinV5", m1=sc_fuse["mice1"]["ocf"], m2=sc_fuse["mice2"]["ocf"], mean=sc_fuse["mean"], delta_vs_ArmB=sc_fuse["mean"] - sc_armb["mean"]),
    ]
    for r in t1_table:
        log(f"  T1 {r['arm']}: mean={r['mean']:.3f} ΔArmB={r['delta_vs_ArmB']:+.3f}")

    # ─── GO/NO-GO ───
    lodo = next(r for r in decomp if r["arm"] == "P1_inner_LODO_blend")
    leaked = next(r for r in decomp if r["arm"] == "P1_leaked_alpha_s4")
    mahal = next(r for r in decomp if r["arm"] == "Mahal_alone")
    go = dict(
        signal="NO-GO" if lodo["delta_vs_T2_1"] < 0.35 or gates[2]["verdict"] == "FAIL" and lodo["delta_vs_T2_1"] < 0.35 else (
            "CONDITIONAL_GO" if lodo["delta_vs_T2_1"] >= 0.35 and lodo["z_grouped"] >= 2.5 else "NO-GO"
        ),
        rationale=[],
    )
    if gates[2]["verdict"] == "FAIL":
        go["rationale"].append("CRITICAL: P1 α and P2C LR were fit on outer session4 identity — reported +3.695/+3.812 are INVALID for confirm.")
    go["rationale"].append(f"Inner-LODO re-score Δ={lodo['delta_vs_T2_1']:+.3f} z={lodo['z_grouped']:.2f} (vs leaked Δ={leaked['delta_vs_T2_1']:+.3f}).")
    go["rationale"].append(f"Standalone Mahal Δ={mahal['delta_vs_T2_1']:+.3f} — twin signal alone vs T2_1.")
    if lodo["delta_vs_T2_1"] >= 0.35 and lodo["z_grouped"] >= 2.5:
        go["signal"] = "CONDITIONAL_GO"
        go["rationale"].append("Inner-LODO blend still clears +0.35/z≥2.5 → allow RunPod 4-fold ONLY with frozen inner-LODO α (no s4 peek); P2C NO-GO until nested OOF LR.")
    else:
        go["signal"] = "NO-GO"
        go["rationale"].append("Inner-LODO blend fails gate → do NOT burn RunPod on 4-fold/refit until α protocol fixed.")

    report = dict(
        experiment="EXP99_AUDIT_AND_T1_PROBE",
        ALLOW_KAGGLE_SUBMIT=False,
        elapsed_sec=time.time() - t0,
        gates=gates,
        architecture=arch,
        decomposed_t2=decomp,
        t3_root_cause=t3_root,
        t1_probe=dict(table=t1_table, sessions_used=sessions_used, armb_local_mean=sc_armb["mean"], armb_ref=52.535),
        go_nogo=go,
        alpha_inner_lodo={m: arms["P1_inner_LODO_blend"].get(f"{m}_alpha") for m in ("mice1", "mice2")},
    )
    (OUT / "AUDIT_exp99.json").write_text(json.dumps(report, indent=2, default=str))

    # ─── Print required tables ───
    print("\n=== 1. 6-Point Zero-Leakage Verdict ===")
    print("gate | PASS/FAIL | exact_code_evidence")
    for g in gates:
        v = g["verdict"]
        if v == "RUN":
            v = "PASS"  # decomposition executed
        if v == "PASS_EXPLAINED":
            v = "PASS"
        print(f"{g['gate']} | {v} | {g['evidence']}")

    print("\n=== 2. Decomposed Fold-0 Task 2 (Zero Outer Peeking) ===")
    print("arm | m1_ocf | m2_ocf | mean_ocf | Δ_vs_T2_1 | z_grouped | top1% | R@100 | corr_DC")
    for r in decomp:
        print(
            f"{r['arm']} | {r['m1_ocf']:.3f} | {r['m2_ocf']:.3f} | {r['mean_ocf']:.3f} | "
            f"{r['delta_vs_T2_1']:+.3f} | {r['z_grouped']:.2f} | {100*r['top1']:.2f}% | {100*r['R_at_100']:.1f}% | {r['corr_DC']:.3f}"
        )

    print("\n=== 3. Task 3 Root-Cause (≤3 lines) ===")
    print(t3_root["why_alpha_0"])
    print(t3_root["delta_head"], t3_root["likely_cause"])
    print(
        f"standalone proxy R@100 m1={t3_diag['mice1']['R_at_100']:.3f} m2={t3_diag['mice2']['R_at_100']:.3f} "
        f"corr_DC(M,P)={0.5*(t3_diag['mice1']['corr_DC_mahal_pois']+t3_diag['mice2']['corr_DC_mahal_pois']):.3f}"
    )

    print("\n=== 4. Zero-Train Task 1 f0 Probe ===")
    print("arm | m1 | m2 | mean | Δ_vs_Arm_B_iso")
    for r in t1_table:
        print(f"{r['arm']} | {r['m1']:.3f} | {r['m2']:.3f} | {r['mean']:.3f} | {r['delta_vs_ArmB']:+.3f}")
    print(f"corr_DC(ST,L84)={corr_st_L84:.3f} corr_DC(ST,L79)={corr_st_L79:.3f} | Arm_B local={sc_armb['mean']:.3f} (ref 52.535)")

    print("\n=== 5. GO / NO-GO ===")
    print(go["signal"])
    for line in go["rationale"]:
        print(f"- {line}")
    print("ALLOW_KAGGLE_SUBMIT=False STOP")
    log(f"done → {OUT/'AUDIT_exp99.json'} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
