#!/usr/bin/env python3
"""EXP84_v4e: KRR residual-orthogonal (+ optional Hungarian choices) vs L79/twin.

Reuses L84 + Lkrr caches. REPORT_v4e only. ALLOW_KAGGLE_SUBMIT=False.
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

from siclink.paths import ALLOW_KAGGLE_SUBMIT, find_repo_root, load_paths
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.exp84_forward_v1_twin.v3_decode import (
    decode_blocks,
    double_center,
    score_choices_rendered,
)
from siclink.exp84_forward_v1_twin.v3_gallery import load_or_build_gallery
from siclink.exp28_krr_assign.features import assign as hungarian_assign

assert ALLOW_KAGGLE_SUBMIT is False

REPO = find_repo_root()
OUT = REPO / "runs" / "exp84_forward_v1_twin"
CACHE_V4B = REPO / ".cache_tmp" / "exp84_v4b"
CACHE = REPO / ".cache_tmp" / "exp84_v4e"
RUNS = REPO / "runs"
V3C = REPO / ".cache_tmp" / "exp84_v3"

BK = [0.0, 0.1, 0.2, 0.35]
BT = {"mice1": [0.75, 1.0], "mice2": [0.05, 0.1, 0.12]}


def residualize(L_prior, L_base):
    A = double_center(L_prior).astype(np.float64).ravel()
    B = double_center(L_base).astype(np.float64).ravel()
    denom = float(B @ B)
    if denom < 1e-12:
        return L_prior.astype(np.float32)
    R = A - ((A @ B) / denom) * B
    return R.reshape(L_prior.shape).astype(np.float32)


def match_dc_std(L, target):
    s = float(double_center(L).std())
    if s < 1e-8:
        return L.astype(np.float32)
    return (L.astype(np.float64) * (target / s)).astype(np.float32)


def fuse3(L79, Lk, Lt, bk, bt):
    return (
        L79.astype(np.float64)
        + float(bk) * double_center(Lk)
        + float(bt) * double_center(Lt)
    ).astype(np.float32)


def block_ocf_bayes(bundle, L_block, truth_row):
    ch = decode_blocks(L_block[None], bundle["util"])[0]
    sc = score_choices_rendered(
        ch, truth_row, bundle["rendered"], bundle["pix"][bundle["unseen"]]
    )
    return float(sc.mean()), ch


def block_ocf_hung(bundle, L_block, truth_row):
    ch = hungarian_assign(L_block).astype(np.int64)
    sc = score_choices_rendered(
        ch, truth_row, bundle["rendered"], bundle["pix"][bundle["unseen"]]
    )
    return float(sc.mean()), ch


def select_mouse(bundle, L79, Lk, Lt, mouse, m_i, decoder="bayes"):
    blocks = [b for b in range(8) if int(bundle["msi"][b, 0]) == m_i]
    score_fn = block_ocf_bayes if decoder == "bayes" else block_ocf_hung
    best = None
    best_ocf = -1e9
    for bk in BK:
        for bt in BT[mouse]:
            ocfs = []
            for b in blocks:
                Lf = fuse3(L79[b], Lk[b], Lt[b], bk, bt)
                ocfs.append(score_fn(bundle, Lf, bundle["truth"][b])[0])
            mo = float(np.mean(ocfs))
            print(f"  [{decoder}] {mouse} bk={bk} bt={bt} ocf={mo:.3f}", flush=True)
            if mo > best_ocf + 1e-9:
                best_ocf = mo
                best = {"bk": bk, "bt": bt, "ocf_mouse_blocks": mo}
    print(f"[select] {decoder} {mouse} {best}", flush=True)
    return best


def apply_sel(bundle, L79, Lk, Lt, sel):
    mice = ("mice1", "mice2")
    out = []
    for b in range(8):
        cfg = sel[mice[int(bundle["msi"][b, 0])]]
        out.append(fuse3(L79[b], Lk[b], Lt[b], cfg["bk"], cfg["bt"]))
    return np.stack(out)


def eval_full(bundle, Lf, base_choice, decoder="bayes"):
    if decoder == "bayes":
        ch = decode_blocks(Lf, bundle["util"])
    else:
        ch = np.stack([hungarian_assign(Lf[b]) for b in range(8)])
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
        "top1": float((ch == bundle["truth"]).mean() * 100),
        "decoder": decoder,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    v4 = json.loads((OUT / "REPORT_v4.json").read_text())
    twin_scale = float(v4.get("f0_logit_scale", 15.677))
    v4_delta = float(v4["f0_gate"]["delta"])
    report = {
        "experiment": "exp84_v4e_krr_orth",
        "ALLOW_KAGGLE_SUBMIT": False,
        "parent": "exp84_v4",
        "v4_baseline_delta": v4_delta,
        "twin_logit_scale": twin_scale,
        "cache": str(CACHE),
    }
    print(f"[v4e] v4Δ={v4_delta:+.3f}", flush=True)

    paths = load_paths()
    root = paths.official
    images = np.load(root / "train/pictures.npz")["images"]
    codes = np.load(RUNS / "exp56_render_transfer" / "mapping.npz")["code"]
    config = tuple(
        json.loads((RUNS / "exp79_font_raster" / "high_resolution" / "config.json").read_text())["config"]
    )

    f0 = load_or_build_gallery(
        0, root=root, runs=RUNS, cache_dir=V3C, images=images, codes=codes, config=config
    )
    L79 = f0["logits"]
    target_std = float(np.mean([double_center(L79[b]).std() for b in range(8)]))

    Lt = np.load(CACHE_V4B / "L84_f0.npy") * twin_scale
    Lk_raw = np.load(CACHE_V4B / "Lkrr_f0_n1728.npy")
    Lk_s = np.stack([match_dc_std(Lk_raw[b], target_std) for b in range(8)])
    Lk_orth = np.stack(
        [match_dc_std(residualize(Lk_s[b], L79[b]), target_std) for b in range(8)]
    )
    # also orth KRR vs twin (then fuse with twin)
    Lk_vs_t = np.stack(
        [match_dc_std(residualize(Lk_s[b], Lt[b]), target_std) for b in range(8)]
    )
    corrs = {
        "krr_L79": float(np.mean([np.corrcoef(double_center(Lk_s[b]).ravel(), double_center(L79[b]).ravel())[0, 1] for b in range(8)])),
        "krr_orth_L79": float(np.mean([np.corrcoef(double_center(Lk_orth[b]).ravel(), double_center(L79[b]).ravel())[0, 1] for b in range(8)])),
        "krr_vs_twin": float(np.mean([np.corrcoef(double_center(Lk_vs_t[b]).ravel(), double_center(Lt[b]).ravel())[0, 1] for b in range(8)])),
    }
    report["corrs"] = corrs
    print(f"[v4e] corrs {corrs}", flush=True)

    variants = {
        "krr_orth_L79": Lk_orth,
        "krr_orth_vs_twin": Lk_vs_t,
    }
    table = []
    selects = {}

    # twin-only reference (bayes)
    twin_ref = np.stack(
        [
            fuse3(L79[b], Lk_orth[b], Lt[b], 0.0, 1.0 if int(f0["msi"][b, 0]) == 0 else 0.1)
            for b in range(8)
        ]
    )
    r = eval_full(f0, twin_ref, f0["choice_exp79"], "bayes")
    r.update({"arm": "twin_only_v4beta", "task": "T1_f0"})
    table.append(r)
    print(f"  twin_only: Δ={r['delta_vs_exp79']:+.3f}", flush=True)

    # Bayes select only (Hungarian is OCF-slow; score hung once on best bayes Lf)
    for vname, Lk in variants.items():
        decoder = "bayes"
        key = f"{vname}_{decoder}"
        sp = CACHE / f"select_{key}.json"
        if sp.exists():
            sel = json.loads(sp.read_text())
            print(f"[v4e] reuse {sp.name}", flush=True)
        else:
            print(f"[v4e] select {key}…", flush=True)
            sel = {
                "mice1": select_mouse(f0, L79, Lk, Lt, "mice1", 0, decoder),
                "mice2": select_mouse(f0, L79, Lk, Lt, "mice2", 1, decoder),
            }
            sp.write_text(json.dumps(sel, indent=2, default=float))
        selects[key] = sel
        Lf = apply_sel(f0, L79, Lk, Lt, sel)
        row = eval_full(f0, Lf, f0["choice_exp79"], decoder)
        row.update({"arm": key, "task": "T1_f0", "sel": sel})
        table.append(row)
        print(
            f"  {key}: OCF={row['mean_ocf']:.3f} Δ={row['delta_vs_exp79']:+.3f} z={row['paired_z']:.2f}",
            flush=True,
        )
        # one Hungarian decode of the same fused logits
        row_h = eval_full(f0, Lf, f0["choice_exp79"], "hung")
        row_h.update({"arm": f"{vname}_hung", "task": "T1_f0", "sel": sel})
        table.append(row_h)
        print(
            f"  {row_h['arm']}: OCF={row_h['mean_ocf']:.3f} Δ={row_h['delta_vs_exp79']:+.3f} z={row_h['paired_z']:.2f}",
            flush=True,
        )

    best = max(table, key=lambda r: r["delta_vs_exp79"])
    report["f0_table"] = table
    report["selects"] = selects
    report["best_arm"] = best["arm"]
    gate_ok = best["delta_vs_exp79"] >= v4_delta + 0.20 and best["paired_z"] >= 2.5
    report["f0_gate"] = {
        "pass": gate_ok,
        "best_delta": best["delta_vs_exp79"],
        "v4_delta": v4_delta,
        "need": "Δ >= v4+0.20 & z>=2.5",
    }
    print(
        f"[v4e] best={best['arm']} Δ={best['delta_vs_exp79']:+.3f} gate={'PASS' if gate_ok else 'FAIL'}",
        flush=True,
    )

    if not gate_ok:
        report["verdict"] = "KILL"
        report["note"] = (
            f"KRR residual-orth / Hungarian did not beat v4 (best {best['arm']} "
            f"Δ={best['delta_vs_exp79']:+.3f}). Fusion/logit levers exhausted on twin bag."
        )
        report["next_lever"] = (
            "Architecture: mice2 readout rank↑ or separate mice2 core; "
            "or joint retrain loss_weight_mice2=2 from scratch (fold0 discovery). "
            "Do not pack/submit."
        )
        report["wall_s"] = time.time() - t0
        _write(report)
        print("[STOP] KILL", flush=True)
        return

    report["verdict"] = "ITERATE_OR_GO"
    report["note"] = f"{best['arm']} beat v4 on f0 — confirm f4/f5 next"
    report["next_lever"] = "f4/f5 confirmation with locked sel"
    report["wall_s"] = time.time() - t0
    _write(report)
    print("[done]", report["verdict"], flush=True)


def _write(report):
    (OUT / "REPORT_v4e.json").write_text(json.dumps(report, indent=2, default=float))
    (CACHE / "REPORT_v4e.json").write_text(json.dumps(report, indent=2, default=float))
    lines = [
        "# EXP84_v4e — KRR residual orth + Hungarian",
        "",
        f"**Verdict: {report.get('verdict')}** · `ALLOW_KAGGLE_SUBMIT=False`",
        "",
        f"- v4 Δ = {report.get('v4_baseline_delta')}",
        f"- best = **{report.get('best_arm')}**",
        f"- gate: `{report.get('f0_gate')}`",
        f"- corrs: `{report.get('corrs')}`",
        "",
        "## f0",
    ]
    for row in report.get("f0_table") or []:
        lines.append(
            f"- {row['arm']}: OCF={row['mean_ocf']:.3f} Δ={row['delta_vs_exp79']:+.3f} "
            f"z={row['paired_z']:.2f} top1={row.get('top1', float('nan')):.1f}%"
        )
    lines += ["", f"## Note\n{report.get('note','')}", f"\n## Next\n{report.get('next_lever','')}"]
    md = "\n".join(lines)
    (OUT / "REPORT_v4e.md").write_text(md)
    (CACHE / "REPORT_v4e.md").write_text(md)


if __name__ == "__main__":
    main()
