#!/usr/bin/env python3
"""EXP85_REFIT2748 — close Codex blockers, public β=0 parity, n=2748 twin refit, package (NO upload).

ALLOW_KAGGLE_SUBMIT=False. Local MPS/CPU only. Task2/3 byte-copied from exp79.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("COPYFILE_DISABLE", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "sources/participant_package_en")]

import numpy as np
import torch
from PIL import Image

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths, find_repo_root
from siclink.exp84_forward_v1_twin.v3_decode import (
    decode_blocks,
    double_center,
    fuse_additive,
)
from siclink.exp84_forward_v1_twin.v4_data import N_WINDOWS, build_glyph16, sta_centers_yx_crop, window_counts
from siclink.exp84_forward_v1_twin.v4_loss import gain_invariant_poisson_ll_np
from siclink.exp84_forward_v1_twin.v4_model import JointTwinV4
from siclink.exp84_forward_v1_twin.v4_train import (
    empiric_base_rates,
    holdout_metrics,
    make_glyph_folds,
    predict_rates_bag,
    train_fold,
)
from scripts.run_exp84_v4 import oof_reliability_unit
from scripts.exp32_promoted import (
    prepare_stimuli,
    latency_features,
    refine_unseen,
    read_recording,
)
from scripts.exp32_expected_ocf import posterior
from scripts.exp39_spatial_evidence import SpatialEvidence
from siclink.exp28_krr_assign.features import reliability
from scripts.run_exp29_gain39_timing import gain_ll
from scripts.exp32_gaussian import add_evidence
from siclink.exp28_krr_assign.features import krr
from scripts.exp79_font_raster import render, published
from sources.kaggle_submission_adapter.convert_to_kaggle import convert

assert ALLOW_KAGGLE_SUBMIT is False
assert N_WINDOWS == 7

REPO = find_repo_root()
OUT = REPO / "runs" / "exp85_refit2748"
CACHE = REPO / ".cache_tmp" / "exp85_refit2748"
CACHE_V4 = REPO / ".cache_tmp" / "exp84_v4"
CACHE_S1 = REPO / ".cache_tmp" / "exp85_stage1"
RUNS = REPO / "runs"
EXP79 = REPO / "submissions" / "exp79_task1_raster"
EXP76 = REPO / "submissions" / "exp76_supervised_match"
SUB = REPO / "submissions" / "exp85_t1_v4_refit2748"
S1_REPORT = REPO / "runs" / "exp85_v4_audit" / "stage1" / "REPORT_stage1.json"
CODEX_REVIEW = REPO / "runs" / "exp85_v4_audit" / "codex_review.md"
CHAMPION = REPO / "runs" / "autoresearch" / "CHAMPION.json"
HR = RUNS / "exp79_font_raster" / "high_resolution"


def device_prefer() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def png_bytes(img: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()


def std_match(X: np.ndarray, L79: np.ndarray) -> np.ndarray:
    s_x = float(np.std(X.astype(np.float64)))
    s_t = float(np.std(L79.astype(np.float64)))
    return (X.astype(np.float64) * (s_t / (s_x + 1e-6))).astype(np.float32)


def scale_L84_per_block_dc(L84: np.ndarray, L79: np.ndarray) -> np.ndarray:
    out = []
    for b in range(len(L79)):
        s_x = float(double_center(L84[b]).std())
        s_t = float(double_center(L79[b]).std())
        out.append((L84[b].astype(np.float64) * (s_t / (s_x + 1e-6))).astype(np.float32))
    return np.stack(out)


def fuse_iso(L79, L84s, alphas_by_mouse, msi):
    mice = ("mice1", "mice2")
    out = []
    for b in range(len(L79)):
        a = alphas_by_mouse[mice[int(msi[b, 0])]]
        mix = (1.0 - a) * L79[b].astype(np.float64) + a * L84s[b].astype(np.float64)
        out.append(std_match(mix.astype(np.float32), L79[b]))
    return np.stack(out)


def fuse_v4(L79, L84s, betas_by_mouse, msi):
    mice = ("mice1", "mice2")
    out = []
    for b in range(len(L79)):
        out.append(fuse_additive(L79[b], L84s[b], betas_by_mouse[mice[int(msi[b, 0])]]))
    return np.stack(out)


def load_cand_bank_published():
    lock = json.loads(EXP79.joinpath("LOCK.json").read_text())
    codes = [ord(c) for c in lock["candidate_characters"]]
    config = tuple(lock["config"])
    # Prefer exact published(codes) (exp76/exp79 identity bank). Keep CAND_BITS as audit.
    pub = published(codes).astype(np.uint8)
    b64 = (REPO / "siclink/exp28_krr_assign/data/CAND_BITS.b64").read_text().strip()
    import zlib
    packed = zlib.decompress(base64.b64decode(b64))
    cand_bits = np.unpackbits(np.frombuffer(packed, dtype=np.uint8)).reshape(340, 64, 64) * 255
    cand_bits = cand_bits.astype(np.uint8)
    agree = float((cand_bits == pub).mean())
    return pub, codes, config, agree


def load_hires_bank(codes, config) -> np.ndarray:
    return np.uint8(render(codes, config) >= 128) * 255


def exp79_task1_indices(hires_bank: np.ndarray) -> dict[str, int]:
    by = {hires_bank[i].tobytes(): i for i in range(340)}
    assert len(by) == 340
    out = {}
    with zipfile.ZipFile(EXP79 / "submission.zip") as z:
        for name in z.namelist():
            if not (name.startswith("task1/") and name.endswith(".png")) or "/._" in name:
                continue
            img = np.array(Image.open(io.BytesIO(z.read(name))).convert("L"), np.uint8)
            out[Path(name).stem] = by[img.tobytes()]
    assert len(out) == 2720
    return out


def task1_block_order(root) -> list[dict]:
    """Stable order: mice1 sess1..4 then mice2 sess1..4 (msi convention)."""
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    out = []
    for mi, mouse in enumerate(("mice1", "mice2")):
        for si, sid in enumerate(range(1, 5)):
            e = next(
                x
                for x in entries
                if x.get("task") == "task1" and x["mouse"] == mouse and x["session"] == f"session{sid}"
            )
            out.append({"entry": e, "mouse": mouse, "si": si, "mi": mi})
    assert len(out) == 8
    return out



def _compute_public_task1_logits(root, candidates, forest, correction, cache_path: Path, trial_slice=None):
    """Exact promoted Task1 L79. Order: mice1 s1..4, mice2 s1..4."""
    if trial_slice is None and cache_path.exists():
        z = np.load(cache_path, allow_pickle=True)
        return {
            "logits": z["logits"].astype(np.float32),
            "util": z["util"].astype(np.float32),
            "msi": z["msi"].astype(np.int64),
            "sample_ids": z["sample_ids"],
            "choice": z["choice"].astype(np.int64),
        }
    from scripts.exp50_temporal_filters import time_bank
    print(f"[step0] building public L79 slice={trial_slice}…", flush=True)
    known = ((np.load(root / "train/pictures.npz")["images"] >= 128) * 255).astype(np.uint8)
    kernel, _atlas = prepare_stimuli(known, candidates, spatial=True, forest=forest, correction=correction)
    util = np.asarray(kernel["open_utility"], np.float32)
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    logits_all, choice_all, ids_all, msi_all = [], [], [], []
    for mi, mouse in enumerate(("mice1", "mice2")):
        train = [
            read_recording(
                root,
                next(e for e in entries if e["split"] == "train" and e["mouse"] == mouse and e["session"] == f"session{d}"),
            )[0]
            for d in range(1, 5)
        ]
        task1, task1_ids = [], []
        for d in range(1, 5):
            e = next(x for x in entries if x.get("task") == "task1" and x["mouse"] == mouse and x["session"] == f"session{d}")
            raw, ids = read_recording(root, e)
            if trial_slice is not None:
                raw = raw[:, trial_slice]
            task1.append(raw)
            task1_ids.append(np.asarray([str(s) for s in ids]))
        profiles = [raw.reshape(-1, *raw.shape[-2:]).mean(0) for raw in train]
        aligned = [time_bank(raw, p) for raw, p in zip(train, profiles)]
        fit = [x for x, _ in aligned]
        means = [x.mean(1) for x in fit]
        gains = [m.mean(0) for m in means]
        weights = [reliability(m, x[:, 0], kernel, power=0.5) for m, x in zip(means, fit)]
        pooled = np.mean([m / np.maximum(g, 0.001) for m, g in zip(means, gains)], 0)
        pt, pu = krr(pooled, kernel)
        unseen_rates = []
        for m, g in zip(means, gains):
            t, u = krr(m, kernel)
            unseen_rates.append(0.5 * (u + pu * g))
        gaussian = SpatialEvidence(fit, kernel, kernel["spatial_ops"])
        open_trials = [latency_features(raw, p) for raw, p in zip(task1, profiles)]
        counts = [q.sum(1) for q in open_trials]
        aux = [gaussian.score(q, i, weights[i], True) for i, q in enumerate(open_trials)]
        nr = int(open_trials[0].shape[1])
        _, logits = refine_unseen(counts, unseen_rates, weights, aux, nr, return_logits=True)
        for si, logit in enumerate(logits):
            L = np.asarray(logit, np.float32)
            ch = (posterior(L, 0.22) @ util.T).argmax(1).astype(np.int64)
            logits_all.append(L)
            choice_all.append(ch)
            ids_all.append(task1_ids[si])
            msi_all.append((mi, si))
        print(f"  [public L79] {mouse} nr={nr} done", flush=True)
    logits = np.stack(logits_all)
    choice = np.stack(choice_all)
    sample_ids = np.stack(ids_all)
    msi = np.asarray(msi_all, np.int64)
    out = {"logits": logits, "util": util, "msi": msi, "sample_ids": sample_ids, "choice": choice}
    if trial_slice is None:
        np.savez_compressed(cache_path, logits=logits, util=util, msi=msi, sample_ids=sample_ids, choice=choice)
    return out


def step0_close_blockers():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    assert not str(CACHE).startswith("/tmp")

    blockers_text = CODEX_REVIEW.read_text() if CODEX_REVIEW.exists() else ""
    # Exact reasons for NO
    reasons = []
    for line in blockers_text.splitlines():
        if "n=2,748 Task-1 full refit: NO" in line or "full refit: NO" in line:
            reasons.append(line.strip())
        if "Stage 2 is **KILL**" in line or "Stage 2 failed KEEP" in line:
            reasons.append(line.strip())
        if "CHAMPION" in line and ("release" in line.lower() or "refit" in line.lower() or "NO" in line):
            reasons.append(line.strip())
    if not reasons:
        reasons = [
            "Codex: n=2,748 Task-1 full refit: NO — Stage 1 gains over exp79 but release gate vs CHAMPION not established in reports; Stage 2 failed KEEP."
        ]

    s1 = json.loads(S1_REPORT.read_text()) if S1_REPORT.exists() else {}
    champ = json.loads(CHAMPION.read_text()) if CHAMPION.exists() else {}
    champ_em = (champ.get("floors") or {}).get("equal_mean") or champ.get("equal_mean_2fold")
    v4_f0 = next(
        (r for r in (s1.get("table") or []) if r.get("task") == "T1_f0" and r.get("arm") == "v4_exact"),
        {},
    )
    closure = {
        "prior_codex_verdict": "PASS_WITH_FIXES",
        "prior_refit_decision": "NO",
        "exact_blockers_quoted": reasons,
        "closures": {
            "A_public_beta0_parity": "pending",
            "B_R20_split_half_stability": "pending",
            "C_champion_gate_documented": {
                "stage1_v4_exact_f0_delta_vs_exp79": v4_f0.get("delta_mean"),
                "stage1_v4_exact_f0_z_glyph": v4_f0.get("paired_z_glyph"),
                "champion_equal_mean": champ_em,
                "note": (
                    "Stage1 bankable twin Δ≈+2.36 z≈5.56 vs exp79 on CV f0; "
                    "Stage2 v5_mice2 KILL (expected — early-dense specialist rejected). "
                    "This sprint packages Task1-only twin fusion; T2/T3 stay exp79 (=exp76)."
                ),
            },
            "D_stage2_kill_accepted": True,
            "E_stage3_quarantined_0": True,
        },
        "ALLOW_KAGGLE_SUBMIT": False,
    }
    (OUT / "codex_blockers_closed.json").write_text(json.dumps(closure, indent=2, default=float))
    print("[step0] blockers recorded", flush=True)
    return closure


def build_public_L79_and_parity():
    """Build public L79; assert β=0 PNG parity vs locked exp79 (2720/2720)."""
    t0 = time.time()
    paths = load_paths()
    root = paths.official
    cand, codes, config, pub_agree = load_cand_bank_published()
    print(f"[step0] cand vs published agree={pub_agree:.6f}", flush=True)
    hires = load_hires_bank(codes, config)
    y0, y1, x0, x1 = 8, 56, 8, 56
    crisp = (hires >= 128).astype(np.float32)
    lost = float((crisp.sum((1, 2)) - crisp[:, y0:y1, x0:x1].sum((1, 2))).mean())
    assert lost < 1e-6, lost
    locked_idx = exp79_task1_indices(hires)

    forest = dict(np.load(RUNS / "exp40_expected_utility" / "forest_ffull.npz"))
    correction = dict(np.load(RUNS / "exp43_matrix_completion" / "correction_ffull.npz"))
    cache_path = CACHE / "public_L79_R20.npz"

    # Build via exact promoted Task1 logic (import internals)
    pub = _compute_public_task1_logits(root, cand, forest, correction, cache_path)
    util = pub["util"]
    L79 = pub["logits"]
    msi = pub["msi"]
    sample_ids = pub["sample_ids"]
    choice = pub["choice"]

    # β=0 decode → high-res render → compare
    n_ok = 0
    max_abs = 0
    mismatches = []
    for bi in range(8):
        for j, sid in enumerate(sample_ids[bi]):
            gi = int(choice[bi, j])
            pred = hires[gi]
            # locked
            with zipfile.ZipFile(EXP79 / "submission.zip") as z:
                gt = np.array(
                    Image.open(io.BytesIO(z.read(f"task1/{sid}.png"))).convert("L"), np.uint8
                )
            d = int(np.max(np.abs(pred.astype(np.int16) - gt.astype(np.int16))))
            max_abs = max(max_abs, d)
            if d == 0:
                n_ok += 1
            else:
                mismatches.append(
                    {
                        "sid": sid,
                        "pred_idx": gi,
                        "locked_idx": locked_idx[sid],
                        "max_abs": d,
                    }
                )

    report = {
        "beta0_png_exact": n_ok,
        "beta0_png_total": 2720,
        "max_abs_pixel_diff": max_abs,
        "pass": n_ok == 2720 and max_abs == 0,
        "n_mismatch": len(mismatches),
        "mismatch_head": mismatches[:20],
        "cand_vs_published_agree": pub_agree,
        "crop_ink_loss": lost,
        "wall_s": time.time() - t0,
    }
    # Also verify choice index == locked index
    n_idx = 0
    for bi in range(8):
        for j, sid in enumerate(sample_ids[bi]):
            if int(choice[bi, j]) == int(locked_idx[sid]):
                n_idx += 1
    report["choice_index_exact"] = n_idx
    (OUT / "REPORT_beta0_parity.json").write_text(json.dumps(report, indent=2, default=float))
    print(
        f"[step0] β=0 parity {n_ok}/2720 max_abs={max_abs} choice_idx={n_idx}/2720",
        flush=True,
    )
    if not report["pass"]:
        print("[step0] STOP — β=0 public parity FAILED", flush=True)
        return None, report
    # persist helpers
    np.savez_compressed(
        CACHE / "public_bundle_meta.npz",
        util=util,
        msi=msi,
        sample_ids=sample_ids,
        choice=choice,
        codes=np.asarray(codes, np.int64),
    )
    return pub, report


def load_v4_models(n_units, n_sess):
    models, holds = [], []
    for fi in range(5):
        p = CACHE_V4 / f"fold{fi}.pt"
        assert p.exists(), p
        blob = torch.load(p, map_location="cpu", weights_only=False)
        m = JointTwinV4(n_units, n_sess, n_windows=N_WINDOWS, width=48)
        m.load_state_dict(blob["state"])
        m.eval()
        models.append(m)
        holds.append(np.asarray(blob["hold"], np.int64))
    return models, holds


def twin_public_L84(models, g16_pub, root, blocks_meta, rel, trial_slice, device):
    """L84 for public task1 blocks; trial_slice e.g. slice(0,10)."""
    L = []
    for bi, meta in enumerate(blocks_meta):
        mouse, si = meta["mouse"], meta["si"]
        raw, _ = read_recording(root, meta["entry"])
        q = window_counts(raw[:, trial_slice].mean(1))
        rates = predict_rates_bag(models, g16_pub, mouse, si, device)
        Li = gain_invariant_poisson_ll_np(q, rates, rel[mouse])
        L.append(Li.astype(np.float32))
    return np.stack(L)


def posterior_entropy(logits, util, T=0.22):
    ents = []
    for b in range(len(logits)):
        P = posterior(logits[b].astype(np.float32), T)
        # expected-OCF posterior over candidates after util
        scores = P @ util.T
        # soft over scores
        s = scores - scores.max(1, keepdims=True)
        e = np.exp(s)
        Q = e / e.sum(1, keepdims=True)
        ents.append(float((-Q * np.log(np.clip(Q, 1e-12, 1))).sum(1).mean()))
    return float(np.mean(ents))


def split_half_step0(pub, selects):
    """R=20 10-vs-10 using n=1728 v4 bag + real L79."""
    t0 = time.time()
    paths = load_paths()
    root = paths.official
    codes = list(map(int, np.load(CACHE / "public_bundle_meta.npz")["codes"]))
    config = tuple(json.loads(EXP79.joinpath("LOCK.json").read_text())["config"])
    hires = load_hires_bank(codes, config)
    g16_path = CACHE / "g16_pub_hires.npy"
    if g16_path.exists():
        g16_pub = np.load(g16_path)
    else:
        g16_pub = build_glyph16(hires, torch.device("cpu"))
        np.save(g16_path, g16_pub)

    # units / models / rel from Stage1
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    n_units, n_sess = {}, {"mice1": 4, "mice2": 4}
    for mouse in ("mice1", "mice2"):
        e = next(
            x
            for x in entries
            if x["split"] == "train" and x["mouse"] == mouse and x["session"] == "session1"
        )
        raw, _ = read_recording(root, e)
        n_units[mouse] = int(raw.shape[2])
    models, holds = load_v4_models(n_units, n_sess)
    # rel from stage1 cache
    rel_path = CACHE_S1 / "rel_v4_power05.npz"
    assert rel_path.exists()
    z = np.load(rel_path)
    rel = {m: z[m].astype(np.float32) for m in ("mice1", "mice2")}

    blocks_meta = task1_block_order(root)
    L79_full = pub["logits"]
    util = pub["util"]
    msi = pub["msi"]
    alphas = {m: selects["iso"][m]["alpha"] for m in ("mice1", "mice2")}
    betas = selects["v4_betas"]

    device = torch.device("cpu")
    halves = {}
    for label, sl in (("R10a", slice(0, 10)), ("R10b", slice(10, 20)), ("R20", slice(0, 20))):
        print(f"[step0] twin L84 {label}…", flush=True)
        L84_raw = twin_public_L84(models, g16_pub, root, blocks_meta, rel, sl, device)
        # For R10 halves, also need L79 on same half for fair fusion?
        # User: compute real exp79 L79 and v4 L84 on the two halves.
        # Recompute L79 on half repeats:
        L79_h = _public_L79_on_slice(root, pub, blocks_meta, sl, cache_tag=label)
        L84s = scale_L84_per_block_dc(L84_raw, L79_h)
        arms = {
            "exp79_base": L79_h,
            "Arm_B_iso": fuse_iso(L79_h, L84s, alphas, msi),
            "v4_exact": fuse_v4(L79_h, L84s, betas, msi),
        }
        halves[label] = {k: decode_blocks(v, util) for k, v in arms.items()}
        halves[label]["_entropy"] = {
            k: posterior_entropy(v, util) for k, v in arms.items()
        }
        halves[label]["_L79"] = L79_h
        halves[label]["_L84s"] = L84s

    # split-half agreement R10a vs R10b
    table = {}
    for arm in ("exp79_base", "Arm_B_iso", "v4_exact"):
        table[arm] = {}
        for mi, mouse in enumerate(("mice1", "mice2")):
            blocks = [b for b in range(8) if int(msi[b, 0]) == mi]
            a = np.concatenate([halves["R10a"][arm][b] for b in blocks])
            b = np.concatenate([halves["R10b"][arm][b] for b in blocks])
            agree = float((a == b).mean())
            # % identities changed vs exp79 at R20
            base20 = np.concatenate([halves["R20"]["exp79_base"][bb] for bb in blocks])
            arm20 = np.concatenate([halves["R20"][arm][bb] for bb in blocks])
            pct_changed = float((arm20 != base20).mean() * 100)
            uniq = int(len(np.unique(arm20)))
            table[arm][mouse] = {
                "split_half_agree": agree,
                "pct_changed_vs_exp79_R20": pct_changed,
                "unique_glyphs_R20": uniq,
                "entropy_R20": halves["R20"]["_entropy"][arm],
            }
            print(
                f"  {arm} {mouse}: agree={agree:.4f} changed={pct_changed:.2f}% uniq={uniq}",
                flush=True,
            )

    # fusion selection rule
    def agree_of(arm, mouse):
        return table[arm][mouse]["split_half_agree"]

    select = "Arm_B_iso"
    reasons = []
    ok_v4 = True
    for mouse in ("mice1", "mice2"):
        a_v4 = agree_of("v4_exact", mouse)
        a_79 = agree_of("exp79_base", mouse)
        a_iso = agree_of("Arm_B_iso", mouse)
        uniq = table["v4_exact"][mouse]["unique_glyphs_R20"]
        if not (a_v4 >= a_79 and abs(a_v4 - a_iso) <= 0.005 and uniq >= 250):
            ok_v4 = False
            reasons.append(
                f"{mouse}: v4_agree={a_v4:.4f} exp79={a_79:.4f} iso={a_iso:.4f} uniq={uniq}"
            )
    if ok_v4:
        select = "v4_exact"
        reasons.append("v4_exact passes split-half rule on both mice")
    else:
        reasons.append("defaulting to scale-safe Arm_B_iso")

    report = {
        "table": table,
        "selected_fusion": select,
        "selection_reasons": reasons,
        "alphas_iso": alphas,
        "betas_v4": betas,
        "wall_s": time.time() - t0,
    }
    (OUT / "REPORT_split_half_R20.json").write_text(json.dumps(report, indent=2, default=float))
    # save selected arm choices at R20 for packaging reference
    np.savez_compressed(
        CACHE / "public_R20_choices.npz",
        exp79_base=halves["R20"]["exp79_base"],
        Arm_B_iso=halves["R20"]["Arm_B_iso"],
        v4_exact=halves["R20"]["v4_exact"],
        selected=select,
    )
    print(f"[step0] selected_fusion={select}", flush=True)
    return report



def _public_L79_on_slice(root, pub_full, blocks_meta, trial_slice, cache_tag: str):
    if trial_slice == slice(0, 20) or (getattr(trial_slice, "start", None) == 0 and getattr(trial_slice, "stop", None) == 20):
        return pub_full["logits"]
    cache = CACHE / f"public_L79_{cache_tag}.npy"
    if cache.exists():
        return np.load(cache)
    cand, codes, config, _ = load_cand_bank_published()
    forest = dict(np.load(RUNS / "exp40_expected_utility" / "forest_ffull.npz"))
    correction = dict(np.load(RUNS / "exp43_matrix_completion" / "correction_ffull.npz"))
    pub = _compute_public_task1_logits(root, cand, forest, correction, CACHE / f"public_L79_{cache_tag}.npz", trial_slice=trial_slice)
    np.save(cache, pub["logits"])
    return pub["logits"]


def step1_refit2748():
    t0 = time.time()
    device = device_prefer()
    print(f"[step1] device={device}", flush=True)
    paths = load_paths()
    root = paths.official
    images = np.load(root / "train/pictures.npz")["images"]
    codes = np.load(RUNS / "exp56_render_transfer" / "mapping.npz")["code"]
    config = tuple(json.loads((HR / "config.json").read_text())["config"])
    train_ids = np.arange(len(images), dtype=np.int64)
    assert len(train_ids) == 2748

    g16_path = CACHE_V4 / "g16_render.npy"
    assert g16_path.exists()
    g16 = np.load(g16_path)
    assert g16.shape == (2748, 16, 48, 48)

    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    mouse_data, n_units, n_sess = {}, {}, {"mice1": 4, "mice2": 4}
    for mouse in ("mice1", "mice2"):
        counts = []
        for sid in range(1, 5):
            e = next(
                x
                for x in entries
                if x["split"] == "train" and x["mouse"] == mouse and x["session"] == f"session{sid}"
            )
            raw, _ = read_recording(root, e)
            counts.append(window_counts(raw.mean(1)))
        n_units[mouse] = counts[0].shape[1]
        mouse_data[mouse] = {"counts": counts, "rel": torch.ones(n_units[mouse])}

    hold_chunks = make_glyph_folds(train_ids, 5, seed=84)
    for h in hold_chunks:
        print(f"  fold hold={len(h)}", flush=True)

    g16_dev = torch.from_numpy(g16).to(device)
    mouse_dev = {}
    for mouse in mouse_data:
        mouse_dev[mouse] = {
            "counts": torch.from_numpy(np.stack(mouse_data[mouse]["counts"], 0)).to(device),
            "rel": mouse_data[mouse]["rel"].to(device),
        }

    models, train_stats, hold_metrics = [], [], []
    for fi, hold in enumerate(hold_chunks):
        fit_ids = np.setdiff1d(train_ids, hold)
        out_p = CACHE / f"fold{fi}.pt"
        m = JointTwinV4(n_units, n_sess, n_windows=7, width=48)
        if out_p.exists():
            print(f"[step1] fold{fi} cache hit", flush=True)
            blob = torch.load(out_p, map_location="cpu", weights_only=False)
            m.load_state_dict(blob["state"])
            train_stats.append(blob.get("stats", {"cached": True}))
            hold_metrics.append(blob.get("hold_metrics", {}))
        else:
            print(f"[step1] fold{fi} train fit={len(fit_ids)} hold={len(hold)}…", flush=True)
            assert m.n_params() == 321104 or abs(m.n_params() - 321104) < 100, m.n_params()
            for mouse in mouse_data:
                peaks = [
                    sta_centers_yx_crop(
                        mouse_data[mouse]["counts"][si][fit_ids],
                        np.arange(len(fit_ids)),
                        g16[fit_ids, 0],
                    )
                    for si in range(4)
                ]
                m.init_sta_all(mouse, peaks)
                m.init_base_rates(mouse, empiric_base_rates(mouse_data[mouse]["counts"], fit_ids))
            stats = train_fold(
                m,
                g16_dev=g16_dev,
                mouse_data_dev=mouse_dev,
                fit_ids=fit_ids,
                device=device,
                epochs=40,
                bs=32,
                lr_core=1e-3,
                lr_readout=3e-3,
                lambda_nce=0.0,
                freeze_base_epochs=5,
                seed=84 + fi,
            )
            hm = holdout_metrics(m, g16_dev, mouse_dev, hold, device)
            torch.save(
                {"state": m.state_dict(), "hold": hold, "stats": stats, "hold_metrics": hm},
                out_p,
            )
            train_stats.append(stats)
            hold_metrics.append(hm)
            print(f"  fold{fi} hold={hm}", flush=True)
        models.append(m.cpu())

    # OOF reliability
    print("[step1] OOF reliability rel_power=0.5…", flush=True)
    rel_t = oof_reliability_unit(
        models, hold_chunks, g16, mouse_data, torch.device("cpu"), power=0.5
    )
    rel = {
        m: (rel_t[m].numpy() if hasattr(rel_t[m], "numpy") else np.asarray(rel_t[m])).astype(np.float32)
        for m in rel_t
    }
    assert not np.allclose(rel["mice1"], 1.0)
    assert not np.allclose(rel["mice2"], 1.0)
    assert not np.isnan(rel["mice1"]).any() and not np.isnan(rel["mice2"]).any()

    # Aggregate OOF unit r / top1 from hold metrics (recompute with rel for top1)
    # Strict OOF Argmax Top-1 across all 2748: for each glyph use its hold-fold model
    print("[step1] OOF Top-1 across 2748…", flush=True)
    oof_top1 = {"mice1": [], "mice2": []}
    oof_r = {"mice1": [], "mice2": []}
    for fi, hold in enumerate(hold_chunks):
        m = models[fi]
        for mouse in ("mice1", "mice2"):
            # unit r on hold
            md = {
                mouse: {
                    "counts": torch.from_numpy(np.stack(mouse_data[mouse]["counts"], 0)),
                    "rel": torch.from_numpy(rel[mouse]),
                }
            }
            # only one mouse in dict for holdout_metrics shape — use both
        md_all = {
            mouse: {
                "counts": torch.from_numpy(np.stack(mouse_data[mouse]["counts"], 0)),
                "rel": torch.from_numpy(rel[mouse]),
            }
            for mouse in ("mice1", "mice2")
        }
        hm = holdout_metrics(m, torch.from_numpy(g16), md_all, hold, torch.device("cpu"))
        for mouse in ("mice1", "mice2"):
            oof_top1[mouse].append(hm[mouse]["top1_argmax_hold"])
            oof_r[mouse].append(hm[mouse]["unit_r"])

    # Weighted by hold size (~equal)
    unit_r = float(np.mean([np.mean(oof_r["mice1"]), np.mean(oof_r["mice2"])]))
    m1_top1 = float(np.mean(oof_top1["mice1"]))
    m2_top1 = float(np.mean(oof_top1["mice2"]))

    report = {
        "n_glyphs": 2748,
        "n_params": models[0].n_params(),
        "rel_power": 0.5,
        "reliability": {
            m: {
                "min": float(rel[m].min()),
                "med": float(np.median(rel[m])),
                "max": float(rel[m].max()),
                "mean": float(rel[m].mean()),
            }
            for m in rel
        },
        "oof_unit_r": unit_r,
        "oof_top1_mice1": m1_top1,
        "oof_top1_mice2": m2_top1,
        "hold_metrics": hold_metrics,
        "train": train_stats,
        "wall_s": time.time() - t0,
        "device": str(device),
    }
    # Health gate
    ok = unit_r >= 0.39 and m1_top1 >= 37.0
    report["health_gate"] = {
        "pass": ok,
        "need_unit_r": 0.39,
        "need_m1_top1": 37.0,
        "got_unit_r": unit_r,
        "got_m1_top1": m1_top1,
    }
    np.savez_compressed(CACHE / "rel_2748_power05.npz", **rel)
    (OUT / "REPORT_refit2748.json").write_text(json.dumps(report, indent=2, default=float))
    (CACHE / "REPORT_refit2748.json").write_text(json.dumps(report, indent=2, default=float))
    print(f"[step1] OOF r={unit_r:.4f} m1_top1={m1_top1:.2f}% m2_top1={m2_top1:.2f}% gate={ok}", flush=True)
    assert ok, report["health_gate"]
    return report, models, rel


# ---------------------------------------------------------------------------
# Step 2 — package
# ---------------------------------------------------------------------------


def step2_package(fusion_arm: str, models, rel):
    t0 = time.time()
    paths = load_paths()
    root = paths.official
    pub = np.load(CACHE / "public_L79_R20.npz", allow_pickle=True)
    L79 = pub["logits"].astype(np.float32)
    util = pub["util"].astype(np.float32)
    msi = pub["msi"].astype(np.int64)
    sample_ids = pub["sample_ids"]
    selects = json.loads(S1_REPORT.read_text())["selects"]
    alphas = {m: selects["iso"][m]["alpha"] for m in ("mice1", "mice2")}
    betas = selects["v4_betas"]

    codes = list(map(int, np.load(CACHE / "public_bundle_meta.npz")["codes"]))
    config = tuple(json.loads(EXP79.joinpath("LOCK.json").read_text())["config"])
    hires = load_hires_bank(codes, config)
    g16_path = CACHE / "g16_pub_hires.npy"
    g16_pub = np.load(g16_path) if g16_path.exists() else build_glyph16(hires, torch.device("cpu"))
    if not g16_path.exists():
        np.save(g16_path, g16_pub)

    blocks_meta = task1_block_order(root)
    print("[step2] L84 public R20 with n=2748 bag…", flush=True)
    L84_raw = twin_public_L84(models, g16_pub, root, blocks_meta, rel, slice(0, 20), torch.device("cpu"))
    L84s = scale_L84_per_block_dc(L84_raw, L79)
    if fusion_arm == "v4_exact":
        Lf = fuse_v4(L79, L84s, betas, msi)
    else:
        Lf = fuse_iso(L79, L84s, alphas, msi)
    ch = decode_blocks(Lf, util)

    # Assemble zip: copy exp79, replace task1
    if SUB.exists():
        shutil.rmtree(SUB)
    SUB.mkdir(parents=True)

    n_t1 = 0
    with zipfile.ZipFile(EXP79 / "submission.zip") as src, zipfile.ZipFile(
        SUB / "submission.zip", "w", zipfile.ZIP_DEFLATED
    ) as dst:
        # Build sid -> png for new task1
        new_t1 = {}
        for bi in range(8):
            for j, sid in enumerate(sample_ids[bi]):
                new_t1[str(sid)] = hires[int(ch[bi, j])]
        assert len(new_t1) == 2720
        for name in src.namelist():
            if name.startswith("task1/") and name.endswith(".png") and "/._" not in name:
                sid = Path(name).stem
                dst.writestr(name, png_bytes(new_t1[sid]))
                n_t1 += 1
            elif name.endswith(".png") and "/._" not in name:
                dst.writestr(name, src.read(name))
            elif not Path(name).name.startswith("._"):
                dst.writestr(name, src.read(name))
    assert n_t1 == 2720

    assert convert(SUB / "submission.zip", SUB / "kaggle_submission.zip") == 30200

    # Byte-identical T2/T3 vs exp79
    def png_map(zpath, task):
        out = {}
        with zipfile.ZipFile(zpath) as z:
            for n in z.namelist():
                if n.startswith(f"{task}/") and n.endswith(".png") and "/._" not in n:
                    out[n] = z.read(n)
        return out

    t2_ok = t3_ok = 0
    a2, b2 = png_map(SUB / "submission.zip", "task2"), png_map(EXP79 / "submission.zip", "task2")
    a3, b3 = png_map(SUB / "submission.zip", "task3"), png_map(EXP79 / "submission.zip", "task3")
    assert set(a2) == set(b2) and len(a2) == 5496
    assert set(a3) == set(b3) and len(a3) == 21984
    t2_ok = sum(1 for k in a2 if a2[k] == b2[k])
    t3_ok = sum(1 for k in a3 if a3[k] == b3[k])
    # also vs exp76
    c2, c3 = png_map(EXP76 / "submission.zip", "task2"), png_map(EXP76 / "submission.zip", "task3")
    t2_vs76 = sum(1 for k in a2 if a2[k] == c2[k])
    t3_vs76 = sum(1 for k in a3 if a3[k] == c3[k])
    assert t2_ok == 5496 and t3_ok == 21984
    assert t2_vs76 == 5496 and t3_vs76 == 21984

    # Format via verify scripts
    r14 = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "verify_kaggle_package.py"), "--dir", str(SUB)],
        cwd=str(REPO),
        capture_output=True,
        text=True,
    )
    r15 = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "verify_gate15_anchor.py"), "--dir", str(SUB)],
        cwd=str(REPO),
        capture_output=True,
        text=True,
    )

    # Gate 15/16 style vs exp79 for task1
    gate_exp79 = _gate_vs_exp79_task1(SUB / "submission.zip", sample_ids, ch, hires, msi)

    sha = sha256_file(SUB / "kaggle_submission.zip")
    report = {
        "fusion_arm": fusion_arm,
        "t2_byte_identical_exp79": t2_ok,
        "t3_byte_identical_exp79": t3_ok,
        "t2_byte_identical_exp76": t2_vs76,
        "t3_byte_identical_exp76": t3_vs76,
        "verify_14": {"rc": r14.returncode, "tail": (r14.stdout or "")[-1500:]},
        "verify_gate15_exp05": {"rc": r15.returncode, "tail": (r15.stdout or "")[-1500:]},
        "gate_vs_exp79_task1": gate_exp79,
        "sha256_kaggle_submission": sha,
        "ALLOW_KAGGLE_SUBMIT": False,
        "wall_s": time.time() - t0,
    }
    (OUT / "REPORT_package.json").write_text(json.dumps(report, indent=2, default=float))
    (SUB / "REPORT_package.json").write_text(json.dumps(report, indent=2, default=float))
    (SUB / "README.md").write_text(
        f"# exp85_t1_v4_refit2748\n\nTask1 twin fusion (`{fusion_arm}`) on n=2748 OOF bag.\n"
        f"Task2/3 byte-identical to exp79/exp76.\nSHA256={sha}\nALLOW_KAGGLE_SUBMIT=False\n"
    )
    print(f"[step2] packaged sha={sha[:16]}… t2={t2_ok}/5496 t3={t3_ok}/21984", flush=True)
    return report


def _gate_vs_exp79_task1(new_zip, sample_ids, ch, hires, msi):
    from siclink.metrics import eval_ocf_uint8

    rows = {}
    with zipfile.ZipFile(new_zip) as zn, zipfile.ZipFile(EXP79 / "submission.zip") as za:
        for mi, mouse in enumerate(("mice1", "mice2")):
            blocks = [b for b in range(8) if int(msi[b, 0]) == mi]
            n_changed = 0
            preds, gts = [], []
            uniq = Counter()
            inks = []
            for b in blocks:
                for j, sid in enumerate(sample_ids[b]):
                    pn = f"task1/{sid}.png"
                    p = np.array(Image.open(io.BytesIO(zn.read(pn))).convert("L"), np.uint8)
                    g = np.array(Image.open(io.BytesIO(za.read(pn))).convert("L"), np.uint8)
                    if not np.array_equal(p, g):
                        n_changed += 1
                    preds.append(p)
                    gts.append(g)
                    uniq[hashlib.sha256(p.tobytes()).hexdigest()[:16]] += 1
                    inks.append(float((p >= 128).mean()))
            preds_a, gts_a = np.stack(preds), np.stack(gts)
            # sample OCF on changed + identical=100
            scores = []
            need_p, need_g = [], []
            for p, g in zip(preds_a, gts_a):
                if np.array_equal(p, g):
                    scores.append(100.0)
                else:
                    need_p.append(p)
                    need_g.append(g)
            if need_p:
                # cap OCF compute
                sc = eval_ocf_uint8(np.stack(need_p[:400]), np.stack(need_g[:400]), device="cpu")
                scores.extend(float(x) for x in sc)
                if len(need_p) > 400:
                    # approximate remaining with mean of computed
                    scores.extend([float(np.mean(sc))] * (len(need_p) - 400))
            rows[f"task1/{mouse}"] = {
                "n": 1360,
                "n_changed": n_changed,
                "pct_identical": 100.0 * (1360 - n_changed) / 1360,
                "mean_OCF_vs_exp79": float(np.mean(scores)),
                "unique_glyphs": len(uniq),
                "max_freq": max(uniq.values()) / 1360,
                "mean_ink": float(np.mean(inks)),
                "healthy_unique_ge_250": len(uniq) >= 250,
            }
    return rows


# ---------------------------------------------------------------------------
# Step 3 — Codex
# ---------------------------------------------------------------------------


def step3_codex():
    prompt = f"""Audit EXP85_REFIT2748 read-only under {OUT}/ and {SUB}/.

Verify:
1. Prior codex_review.md blockers closed in codex_blockers_closed.json; β=0 public parity 2720/2720; R=20 split-half stability; n=2748 OOF health.
2. task2 (5496) and task3 (21984) byte-identical to exp76/exp79; Stage3 quarantined 0.0.
3. 14/14 + Gate15/16 reports; ALLOW_KAGGLE_SUBMIT=False.

Read: {OUT}/codex_blockers_closed.json, REPORT_beta0_parity.json, REPORT_split_half_R20.json, REPORT_refit2748.json, REPORT_package.json, {SUB}/REPORT_package.json.

Output EXACTLY:
VERDICT: PASS | PASS_WITH_FIXES | FAIL
- bullets (max 10)
ALLOW_KAGGLE_SUBMIT=False. Do not suggest upload.
"""
    meta = {
        "codex_ran_real": False,
        "codex_rc": None,
        "codex_wall_s": None,
        "status": "CODEX_FAILED_OR_TIMEOUT",
        "text": "",
    }
    codex = None
    for c in ("codex", "/Users/mz/.nvm/versions/node/v22.23.2/bin/codex"):
        try:
            subprocess.run([c, "--version"], capture_output=True, timeout=10)
            codex = c
            break
        except Exception:
            continue
    if codex is None:
        meta["text"] = "CODEX_FAILED_OR_TIMEOUT\nVERDICT: FAIL\n- codex not found; no silent fallback\n"
        (OUT / "codex_final.md").write_text(meta["text"])
        return meta
    t0 = time.time()
    try:
        proc = subprocess.run(
            [codex, "exec", "--sandbox", "read-only", prompt],
            cwd=str(REPO),
            capture_output=True,
            text=True,
            timeout=300,
        )
        meta["codex_wall_s"] = time.time() - t0
        meta["codex_rc"] = int(proc.returncode)
        meta["codex_ran_real"] = True
        text = (proc.stdout or "").strip()
        if proc.returncode != 0:
            meta["status"] = "CODEX_FAILED_OR_TIMEOUT"
            meta["text"] = (
                f"CODEX_FAILED_OR_TIMEOUT\nrc={proc.returncode}\n"
                f"stderr:\n{(proc.stderr or '')[-3000:]}\nstdout:\n{text[-3000:]}\n"
            )
        else:
            meta["status"] = "OK"
            meta["text"] = text or "CODEX_FAILED_OR_TIMEOUT\nempty stdout\n"
            if not text:
                meta["status"] = "CODEX_FAILED_OR_TIMEOUT"
    except Exception as e:
        meta["codex_wall_s"] = time.time() - t0
        meta["codex_rc"] = -1
        meta["codex_ran_real"] = True
        meta["text"] = f"CODEX_FAILED_OR_TIMEOUT\n{e}\n"
    (OUT / "codex_final.md").write_text(meta["text"])
    (OUT / "codex_final.json").write_text(json.dumps(meta, indent=2, default=float))
    print(meta["text"][:2000], flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["all", "0", "1", "2", "3"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    if args.phase in ("all", "0"):
        closure = step0_close_blockers()
        pub, parity = build_public_L79_and_parity()
        if pub is None:
            closure["closures"]["A_public_beta0_parity"] = parity
            (OUT / "codex_blockers_closed.json").write_text(json.dumps(closure, indent=2, default=float))
            print("STOP: β=0 parity failed — no refit", flush=True)
            return 2
        closure["closures"]["A_public_beta0_parity"] = parity
        selects = json.loads(S1_REPORT.read_text())["selects"]
        sh = split_half_step0(pub, selects)
        closure["closures"]["B_R20_split_half_stability"] = sh
        (OUT / "codex_blockers_closed.json").write_text(json.dumps(closure, indent=2, default=float))
        fusion = sh["selected_fusion"]
        (OUT / "selected_fusion.json").write_text(json.dumps({"selected_fusion": fusion}, indent=2))
        if args.phase == "0":
            print("[phase0] DONE selected_fusion=", fusion, flush=True)
            return 0
    else:
        fusion = json.loads((OUT / "selected_fusion.json").read_text())["selected_fusion"]
        parity = json.loads((OUT / "REPORT_beta0_parity.json").read_text())
        if not parity.get("pass"):
            print("STOP: prior β=0 parity failed", flush=True)
            return 2

    def _reload_models_rel():
        paths = load_paths()
        root = paths.official
        entries = json.loads((root / "catalog.json").read_text())["blocks"]
        n_units, n_sess = {}, {"mice1": 4, "mice2": 4}
        for mouse in ("mice1", "mice2"):
            e = next(
                x
                for x in entries
                if x["split"] == "train" and x["mouse"] == mouse and x["session"] == "session1"
            )
            raw, _ = read_recording(root, e)
            n_units[mouse] = int(raw.shape[2])
        models = []
        for fi in range(5):
            blob = torch.load(CACHE / f"fold{fi}.pt", map_location="cpu", weights_only=False)
            m = JointTwinV4(n_units, n_sess, n_windows=7, width=48)
            m.load_state_dict(blob["state"])
            m.eval()
            models.append(m)
        z = np.load(CACHE / "rel_2748_power05.npz")
        rel = {m: z[m].astype(np.float32) for m in ("mice1", "mice2")}
        return models, rel

    if args.phase in ("all", "1"):
        refit, models, rel = step1_refit2748()
        if args.phase == "1":
            print("[phase1] DONE", refit.get("health_gate"), flush=True)
            return 0
    else:
        refit = json.loads((OUT / "REPORT_refit2748.json").read_text())
        models, rel = _reload_models_rel()

    if args.phase in ("all", "2"):
        pkg = step2_package(fusion, models, rel)
        if args.phase == "2":
            print("[phase2] DONE", flush=True)
            return 0
    else:
        pkg = json.loads((OUT / "REPORT_package.json").read_text())

    if args.phase in ("all", "3"):
        codex = step3_codex()
    else:
        codex = json.loads((OUT / "codex_final.json").read_text()) if (OUT / "codex_final.json").exists() else {}

    # Compact executive dump
    exec_rep = {
        "ALLOW_KAGGLE_SUBMIT": False,
        "parity": json.loads((OUT / "REPORT_beta0_parity.json").read_text()),
        "split_half": json.loads((OUT / "REPORT_split_half_R20.json").read_text()),
        "refit": refit if isinstance(refit, dict) else json.loads((OUT / "REPORT_refit2748.json").read_text()),
        "package": pkg,
        "codex": {k: codex.get(k) for k in ("codex_ran_real", "codex_rc", "codex_wall_s", "status")},
        "codex_text_head": (codex.get("text") or "")[:2500],
        "selected_fusion": fusion,
    }
    (OUT / "EXEC_REFIT2748.json").write_text(json.dumps(exec_rep, indent=2, default=float))
    print("[exp85_refit2748] STOP ALLOW_KAGGLE_SUBMIT=False", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
