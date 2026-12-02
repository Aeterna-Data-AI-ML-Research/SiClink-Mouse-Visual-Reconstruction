#!/usr/bin/env python3
"""EXP84_v4c: residual-orthogonal twin (± mice2 early-window) before exp79 fusion.

Reuses v4 fold checkpoints + L84_f0 cache. Writes REPORT_v4c.{json,md} only.
ALLOW_KAGGLE_SUBMIT=False. Cache under .cache_tmp/exp84_v4c.
"""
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

import numpy as np
import torch

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths, find_repo_root
from siclink.paired_gate import paired_sample_bootstrap_z
from scripts.exp32_promoted import read_recording
from siclink.exp84_forward_v1_twin.v3_decode import (
    decode_blocks,
    double_center,
    fuse_additive,
    score_choices_rendered,
)
from siclink.exp84_forward_v1_twin.v3_gallery import load_or_build_gallery, query_counts_for_bundle
from siclink.exp84_forward_v1_twin.v4_data import N_WINDOWS, window_counts
from siclink.exp84_forward_v1_twin.v4_loss import gain_invariant_poisson_ll_np
from siclink.exp84_forward_v1_twin.v4_model import JointTwinV4
from siclink.exp84_forward_v1_twin.v4_train import predict_rates_bag

assert ALLOW_KAGGLE_SUBMIT is False

REPO = find_repo_root()
OUT = REPO / "runs" / "exp84_forward_v1_twin"
CACHE_V4 = REPO / ".cache_tmp" / "exp84_v4"
CACHE_V4B = REPO / ".cache_tmp" / "exp84_v4b"
CACHE = REPO / ".cache_tmp" / "exp84_v4c"
RUNS = REPO / "runs"
V3C = REPO / ".cache_tmp" / "exp84_v3"

# denser mice2 β; mice1 stays on v4 grid
BETA_M1 = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0]
BETA_M2 = [0.0, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.35, 0.50]
# early windows (2,4),(4,6),(6,8) ×2 — mice2 ~39 ms peak
EARLY_W = np.array([2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0], np.float64)
assert len(EARLY_W) == N_WINDOWS


def device_prefer() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def residualize(L_prior: np.ndarray, L_base: np.ndarray) -> np.ndarray:
    """Remove Frobenius projection of dc(prior) onto dc(base)."""
    A = double_center(L_prior).astype(np.float64).ravel()
    B = double_center(L_base).astype(np.float64).ravel()
    denom = float(B @ B)
    if denom < 1e-12:
        return L_prior.astype(np.float32)
    R = A - ((A @ B) / denom) * B
    return R.reshape(L_prior.shape).astype(np.float32)


def match_dc_std(L: np.ndarray, target: float) -> np.ndarray:
    s = float(double_center(L).std())
    if s < 1e-8:
        return L.astype(np.float32)
    return (L.astype(np.float64) * (target / s)).astype(np.float32)


def block_ocf(bundle, L_block, truth_row):
    ch = decode_blocks(L_block[None], bundle["util"])[0]
    sc = score_choices_rendered(
        ch, truth_row, bundle["rendered"], bundle["pix"][bundle["unseen"]]
    )
    return float(sc.mean())


def select_betas(bundle, L79, L84, grids) -> dict:
    best = {}
    for m_i, mouse in enumerate(("mice1", "mice2")):
        blocks = [b for b in range(8) if int(bundle["msi"][b, 0]) == m_i]
        grid = grids[mouse]
        best_b, best_ocf = 0.0, -1e9
        for beta in grid:
            ocfs = [
                block_ocf(bundle, fuse_additive(L79[b], L84[b], beta), bundle["truth"][b])
                for b in blocks
            ]
            mo = float(np.mean(ocfs))
            print(f"  [β] {mouse} β={beta:.2f} ocf={mo:.3f}", flush=True)
            if mo > best_ocf + 1e-9 or (abs(mo - best_ocf) < 1e-9 and beta < best_b):
                best_b, best_ocf = beta, mo
        best[mouse] = {"beta": best_b, "ocf_mouse_blocks": best_ocf}
        print(f"[select] {mouse} β*={best_b} ocf={best_ocf:.3f}", flush=True)
    return best


def apply_betas(bundle, L79, L84, betas) -> np.ndarray:
    mice = ("mice1", "mice2")
    out = []
    for b in range(8):
        mouse = mice[int(bundle["msi"][b, 0])]
        beta = betas[mouse]["beta"] if isinstance(betas[mouse], dict) else betas[mouse]
        out.append(fuse_additive(L79[b], L84[b], beta))
    return np.stack(out)


def eval_arm(bundle, Lf, base_choice):
    ch = decode_blocks(Lf, bundle["util"])
    sc = score_choices_rendered(
        ch, bundle["truth"], bundle["rendered"], bundle["pix"][bundle["unseen"]]
    )
    base = score_choices_rendered(
        base_choice, bundle["truth"], bundle["rendered"], bundle["pix"][bundle["unseen"]]
    )
    gate = paired_sample_bootstrap_z(sc.ravel(), base.ravel(), seed=84 + int(bundle["fold"]))
    return {
        "mean_ocf": float(sc.mean()),
        "delta_vs_exp79": float(sc.mean() - base.mean()),
        "paired_z": float(gate["z"]),
        "top1_bayes": float((ch == bundle["truth"]).mean() * 100),
        "top1_argmax": float((Lf.argmax(-1) == bundle["truth"]).mean() * 100),
    }


def load_twin_models(n_units, n_sess, device):
    models = []
    for fi in range(5):
        p = CACHE_V4 / f"fold{fi}.pt"
        assert p.exists(), p
        m = JointTwinV4(n_units, n_sess, n_windows=N_WINDOWS, width=48)
        blob = torch.load(p, map_location="cpu", weights_only=False)
        m.load_state_dict(blob["state"])
        models.append(m)
    return models


def twin_logits_windowed(models, g16, root, bundle, rel, device, scale: float, win_w: np.ndarray | None):
    qc = query_counts_for_bundle(root, bundle, window_counts)
    mice = ("mice1", "mice2")
    L = []
    for bi in range(len(bundle["msi"])):
        mi, si = int(bundle["msi"][bi, 0]), int(bundle["msi"][bi, 1])
        rates = predict_rates_bag(models, g16[bundle["unseen"]], mice[mi], si, device)
        r = rel[mice[mi]]
        if isinstance(r, torch.Tensor):
            r = r.numpy()
        c = qc[bi]
        rr = rates
        if win_w is not None and mi == 1:  # mice2 only
            w = win_w.astype(np.float32)
            c = c * w[None, None, :]
            rr = rr * w[None, None, :]
        L.append(gain_invariant_poisson_ll_np(c, rr, r) * scale)
    return np.stack(L)


def corr_dc(A, B) -> float:
    a = double_center(A).ravel()
    b = double_center(B).ravel()
    return float(np.corrcoef(a, b)[0, 1])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    assert not str(CACHE).startswith("/tmp")
    t0 = time.time()
    device = device_prefer()
    print(f"[v4c] device={device}", flush=True)

    v4 = json.loads((OUT / "REPORT_v4.json").read_text())
    twin_scale = float(v4.get("f0_logit_scale", 15.677))
    v4_delta = float(v4["f0_gate"]["delta"])
    v4_betas = v4.get("f0_betas") or {"mice1": 1.0, "mice2": 0.1}

    report = {
        "experiment": "exp84_v4c_residual",
        "ALLOW_KAGGLE_SUBMIT": False,
        "device": str(device),
        "cache": str(CACHE),
        "parent": "exp84_v4",
        "v4_baseline_delta": v4_delta,
        "twin_logit_scale": twin_scale,
        "v4_betas": {k: v4_betas[k] for k in ("mice1", "mice2") if k in v4_betas},
    }

    paths = load_paths()
    root = paths.official
    images = np.load(root / "train/pictures.npz")["images"]
    codes = np.load(RUNS / "exp56_render_transfer" / "mapping.npz")["code"]
    config = tuple(
        json.loads((RUNS / "exp79_font_raster" / "high_resolution" / "config.json").read_text())["config"]
    )

    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    n_units, n_sess = {}, {"mice1": 4, "mice2": 4}
    for mouse in ("mice1", "mice2"):
        e = next(
            x
            for x in entries
            if x["split"] == "train" and x["mouse"] == mouse and x["session"] == "session1"
        )
        raw, _ = read_recording(root, e)
        n_units[mouse] = raw.shape[2]

    g16 = np.load(CACHE_V4 / "g16_render.npy")
    models = load_twin_models(n_units, n_sess, device)
    rel = {m: np.ones(n_units[m], np.float32) for m in n_units}

    f0 = load_or_build_gallery(
        0, root=root, runs=RUNS, cache_dir=V3C, images=images, codes=codes, config=config
    )
    L79 = f0["logits"]
    target_std = float(np.mean([double_center(L79[b]).std() for b in range(8)]))

    twin_path = CACHE_V4B / "L84_f0.npy"
    assert twin_path.exists(), twin_path
    Lt_raw = np.load(twin_path)
    Lt = Lt_raw * twin_scale
    print(f"[v4c] L84 cache hit std_dc={double_center(Lt[0]).std():.2f} target={target_std:.2f}", flush=True)

    # --- variant A: denser β on raw twin (v4 prior) ---
    print("[v4c] A denser-β select…", flush=True)
    sel_a_path = CACHE / "select_dense_beta.json"
    if sel_a_path.exists():
        sel_a = json.loads(sel_a_path.read_text())
        print("[v4c] reuse select_dense_beta.json", flush=True)
    else:
        sel_a = select_betas(f0, L79, Lt, {"mice1": BETA_M1, "mice2": BETA_M2})
        sel_a_path.write_text(json.dumps(sel_a, indent=2, default=float))

    # --- variant B: residual orth twin ---
    print("[v4c] B residualize twin vs L79…", flush=True)
    Lt_orth = np.stack(
        [match_dc_std(residualize(Lt[b], L79[b]), target_std) for b in range(8)]
    )
    corrs = [corr_dc(Lt[b], L79[b]) for b in range(8)]
    corrs_o = [corr_dc(Lt_orth[b], L79[b]) for b in range(8)]
    report["corr_twin_L79"] = {"mean": float(np.mean(corrs)), "per_block": corrs}
    report["corr_orth_L79"] = {"mean": float(np.mean(corrs_o)), "per_block": corrs_o}
    print(f"  corr twin/L79={np.mean(corrs):.3f} → orth={np.mean(corrs_o):.3f}", flush=True)

    sel_b_path = CACHE / "select_orth.json"
    if sel_b_path.exists():
        sel_b = json.loads(sel_b_path.read_text())
        print("[v4c] reuse select_orth.json", flush=True)
    else:
        print("[v4c] B orth β select…", flush=True)
        sel_b = select_betas(f0, L79, Lt_orth, {"mice1": BETA_M1, "mice2": BETA_M2})
        sel_b_path.write_text(json.dumps(sel_b, indent=2, default=float))

    # --- variant C: mice2 early-window LL (only if A/B don't beat v4) ---
    # scored after A/B full OCF; compute early logits lazily

    def score_variant(name, L84, sel):
        # freeze v4 betas reference arm once
        Lf = apply_betas(f0, L79, L84, sel)
        row = eval_arm(f0, Lf, f0["choice_exp79"])
        row["arm"] = name
        row["task"] = "T1_f0"
        row["betas"] = {m: sel[m]["beta"] for m in ("mice1", "mice2")}
        print(
            f"  {name}: OCF={row['mean_ocf']:.3f} Δ={row['delta_vs_exp79']:+.3f} "
            f"z={row['paired_z']:.2f} β={row['betas']}",
            flush=True,
        )
        return row

    print("[v4c] score f0 arms…", flush=True)
    table = []
    # v4 locked β reference on same Lt
    v4_sel = {
        "mice1": {"beta": float(v4_betas.get("mice1", 1.0))},
        "mice2": {"beta": float(v4_betas.get("mice2", 0.1))},
    }
    table.append(score_variant("v4_ref", Lt, v4_sel))
    table.append(score_variant("dense_beta", Lt, sel_a))
    table.append(score_variant("orth", Lt_orth, sel_b))

    best = max(table, key=lambda r: r["delta_vs_exp79"])
    need_early = best["delta_vs_exp79"] < v4_delta + 0.10
    sel_c = None
    Lt_early = None
    if need_early:
        print("[v4c] C mice2 early-window LL…", flush=True)
        early_path = CACHE / "L84_f0_early.npy"
        if early_path.exists():
            Lt_early = np.load(early_path)
            print("[v4c] early LL cache hit", flush=True)
        else:
            Lt_early = twin_logits_windowed(
                models, g16, root, f0, rel, device, scale=twin_scale, win_w=EARLY_W
            )
            np.save(early_path, Lt_early)
        # mix: mice1 from Lt, mice2 from early
        Lt_mix = Lt.copy()
        for b in range(8):
            if int(f0["msi"][b, 0]) == 1:
                Lt_mix[b] = Lt_early[b]
        sel_c_path = CACHE / "select_early.json"
        if sel_c_path.exists():
            sel_c = json.loads(sel_c_path.read_text())
            print("[v4c] reuse select_early.json", flush=True)
        else:
            sel_c = select_betas(f0, L79, Lt_mix, {"mice1": BETA_M1, "mice2": BETA_M2})
            sel_c_path.write_text(json.dumps(sel_c, indent=2, default=float))
        table.append(score_variant("early_mice2", Lt_mix, sel_c))
        # orth of early mix
        Lt_eo = np.stack(
            [match_dc_std(residualize(Lt_mix[b], L79[b]), target_std) for b in range(8)]
        )
        sel_d_path = CACHE / "select_early_orth.json"
        if sel_d_path.exists():
            sel_d = json.loads(sel_d_path.read_text())
        else:
            print("[v4c] D early+orth β select…", flush=True)
            sel_d = select_betas(f0, L79, Lt_eo, {"mice1": BETA_M1, "mice2": BETA_M2})
            sel_d_path.write_text(json.dumps(sel_d, indent=2, default=float))
        table.append(score_variant("early_orth", Lt_eo, sel_d))
        best = max(table, key=lambda r: r["delta_vs_exp79"])

    report["f0_table"] = table
    report["best_arm"] = best["arm"]
    report["selects"] = {
        "dense_beta": sel_a,
        "orth": sel_b,
        "early": sel_c,
    }

    # Gate: must beat v4 by ≥+0.20 OCF and z≥2.5
    gate_ok = best["delta_vs_exp79"] >= v4_delta + 0.20 and best["paired_z"] >= 2.5
    report["f0_gate"] = {
        "pass": gate_ok,
        "best_delta": best["delta_vs_exp79"],
        "best_z": best["paired_z"],
        "v4_delta": v4_delta,
        "need": "Δ >= v4+0.20 & z>=2.5",
    }
    print(
        f"[v4c] best={best['arm']} Δ={best['delta_vs_exp79']:+.3f} vs v4 {v4_delta:+.3f} "
        f"gate={'PASS' if gate_ok else 'FAIL'}",
        flush=True,
    )

    if not gate_ok:
        report["verdict"] = "KILL" if best["delta_vs_exp79"] <= v4_delta + 0.05 else "ITERATE"
        report["note"] = (
            f"No arm beat v4 by ≥+0.20 (best {best['arm']} Δ={best['delta_vs_exp79']:+.3f}). "
            "f4/f5 skipped."
        )
        report["next_lever"] = (
            "mice2 capacity: per-mouse core width / mice2-only fine-tune fold0; "
            "or Hungarian-assign KRR residual orth (not additive raw)"
        )
        report["wall_s"] = time.time() - t0
        _write(report)
        print("[STOP]", report["verdict"], flush=True)
        return

    # Confirmation f4/f5 with locked arm recipe
    arm = best["arm"]
    print(f"[v4c] confirm f4/f5 with arm={arm}…", flush=True)
    conf_rows = list(table)
    for fold in (4, 5):
        b = load_or_build_gallery(
            fold, root=root, runs=RUNS, cache_dir=V3C, images=images, codes=codes, config=config
        )
        exp83 = RUNS / "exp83_t1_shortlist" / f"cache_decode_f{fold}.npz"
        if exp83.exists():
            z = np.load(exp83)
            b["logits"] = z["logits"]
            b["truth"] = z["truth"]
            b["choice_exp79"] = z["choice_exp79"]
            b["msi"] = z["mouse_session_index"] if "mouse_session_index" in z.files else z["msi"]
        L79f = b["logits"]
        tstd = float(np.mean([double_center(L79f[i]).std() for i in range(8)]))
        # build L84 for fold
        if arm in ("v4_ref", "dense_beta"):
            L84f = twin_logits_windowed(models, g16, root, b, rel, device, twin_scale, None)
            sel = v4_sel if arm == "v4_ref" else sel_a
        elif arm == "orth":
            raw = twin_logits_windowed(models, g16, root, b, rel, device, twin_scale, None)
            L84f = np.stack([match_dc_std(residualize(raw[i], L79f[i]), tstd) for i in range(8)])
            sel = sel_b
        elif arm == "early_mice2":
            early = twin_logits_windowed(models, g16, root, b, rel, device, twin_scale, EARLY_W)
            base = twin_logits_windowed(models, g16, root, b, rel, device, twin_scale, None)
            L84f = base.copy()
            for i in range(8):
                if int(b["msi"][i, 0]) == 1:
                    L84f[i] = early[i]
            sel = sel_c
        else:  # early_orth
            early = twin_logits_windowed(models, g16, root, b, rel, device, twin_scale, EARLY_W)
            base = twin_logits_windowed(models, g16, root, b, rel, device, twin_scale, None)
            mix = base.copy()
            for i in range(8):
                if int(b["msi"][i, 0]) == 1:
                    mix[i] = early[i]
            L84f = np.stack([match_dc_std(residualize(mix[i], L79f[i]), tstd) for i in range(8)])
            sel = json.loads((CACHE / "select_early_orth.json").read_text())

        Lf = apply_betas(b, L79f, L84f, sel)
        for name, Lx in [("exp79_beta0", L79f), ("v4c_fused", Lf)]:
            row = eval_arm(b, Lx, b["choice_exp79"])
            row["arm"] = name
            row["task"] = f"T1_f{fold}"
            conf_rows.append(row)
            print(
                f"  f{fold} {name}: OCF={row['mean_ocf']:.3f} Δ={row['delta_vs_exp79']:+.3f} "
                f"z={row['paired_z']:.2f}",
                flush=True,
            )

    f4e = next(r for r in conf_rows if r["task"] == "T1_f4" and r["arm"] == "v4c_fused")
    f5e = next(r for r in conf_rows if r["task"] == "T1_f5" and r["arm"] == "v4c_fused")
    conf_ok = (
        f4e["delta_vs_exp79"] >= 0.30
        and f5e["delta_vs_exp79"] >= 0.30
        and f4e["paired_z"] >= 2.5
        and f5e["paired_z"] >= 2.5
    )
    report["table"] = conf_rows
    report["confirmation"] = {"pass": conf_ok, "f4": f4e, "f5": f5e}
    if conf_ok:
        report["verdict"] = "GO_CANDIDATE"
        report["note"] = f"arm={arm} cleared f0 vs v4 and f4/f5 confirmation"
        report["next_lever"] = "2-fold CV vs CHAMPION; still no pack/submit"
    else:
        report["verdict"] = "ITERATE"
        report["note"] = f"arm={arm} won f0 but f4/f5 confirmation failed"
        report["next_lever"] = "mice2-only fine-tune; freeze mice1 readout"
    report["wall_s"] = time.time() - t0
    _write(report)
    print("[done]", report["verdict"], flush=True)


def _write(report: dict):
    (OUT / "REPORT_v4c.json").write_text(json.dumps(report, indent=2, default=float))
    (CACHE / "REPORT_v4c.json").write_text(json.dumps(report, indent=2, default=float))
    lines = [
        "# EXP84_v4c — Residual Orth + mice2 levers",
        "",
        f"**Verdict: {report.get('verdict')}** · `ALLOW_KAGGLE_SUBMIT=False`",
        "",
        f"- v4 baseline Δ = {report.get('v4_baseline_delta')}",
        f"- best arm = **{report.get('best_arm')}**",
        f"- f0 gate: `{report.get('f0_gate')}`",
        "",
        "## f0 arms",
    ]
    for row in report.get("f0_table") or []:
        lines.append(
            f"- {row['arm']}: OCF={row['mean_ocf']:.3f} Δ={row['delta_vs_exp79']:+.3f} "
            f"z={row['paired_z']:.2f} β={row.get('betas')}"
        )
    if report.get("confirmation"):
        lines += ["", "## Confirmation", f"`{report['confirmation']}`"]
    lines += ["", f"## Note\n{report.get('note','')}", f"\n## Next\n{report.get('next_lever','')}"]
    md = "\n".join(lines)
    (OUT / "REPORT_v4c.md").write_text(md)
    (CACHE / "REPORT_v4c.md").write_text(md)


if __name__ == "__main__":
    main()
