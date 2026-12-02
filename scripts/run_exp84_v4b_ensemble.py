#!/usr/bin/env python3
"""EXP84_v4b: KRR + V1-twin LL ensemble before exp79 fusion.

Reuses v4 fold checkpoints. Writes REPORT_v4b.{json,md} only (does not touch REPORT_v4).
ALLOW_KAGGLE_SUBMIT=False. Cache under .cache_tmp/exp84_v4b.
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
from siclink.validation import make_fold_splits
from scripts.exp56_render_transfer import sources
from scripts.exp32_promoted import read_recording
from siclink.exp28_krr_assign.features import (
    WINDOWS as W28,
    build_kernels,
    krr,
    poisson_ll_arousal,
    reliability,
)
from siclink.exp84_forward_v1_twin.v3_decode import (
    decode_blocks,
    double_center,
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
CACHE = REPO / ".cache_tmp" / "exp84_v4b"
RUNS = REPO / "runs"
V3C = REPO / ".cache_tmp" / "exp84_v3"
BETA = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0]
ALPHA = [0.0, 0.25, 0.5, 0.75, 1.0]  # blend weight on KRR vs twin inside prior


def device_prefer() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def wc28(raw: np.ndarray) -> np.ndarray:
    return np.stack([raw[..., a:b].sum(-1) for a, b in W28], -1).astype(np.float32)


def scale_to_std(L: np.ndarray, target: float) -> np.ndarray:
    s = float(double_center(L).std())
    if s < 1e-8:
        return L.astype(np.float32)
    return (L.astype(np.float64) * (target / s)).astype(np.float32)


def fuse3(L79: np.ndarray, Lk: np.ndarray, Lt: np.ndarray, bk: float, bt: float) -> np.ndarray:
    return (
        L79.astype(np.float64)
        + float(bk) * double_center(Lk)
        + float(bt) * double_center(Lt)
    ).astype(np.float32)


def fuse_blend(L79: np.ndarray, Lk: np.ndarray, Lt: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    prior = alpha * double_center(Lk) + (1.0 - alpha) * double_center(Lt)
    return (L79.astype(np.float64) + float(beta) * prior).astype(np.float32)


def block_ocf(bundle, L_block, truth_row, util=None):
    util = bundle["util"] if util is None else util
    ch = decode_blocks(L_block[None], util)[0]
    sc = score_choices_rendered(
        ch, truth_row, bundle["rendered"], bundle["pix"][bundle["unseen"]]
    )
    return float(sc.mean()), ch


def eval_arm(bundle, Lf, base_choice):
    ch = decode_blocks(Lf, bundle["util"])
    sc = score_choices_rendered(ch, bundle["truth"], bundle["rendered"], bundle["pix"][bundle["unseen"]])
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


def krr_logits_for_bundle(root, bundle, train_ids, entries) -> np.ndarray:
    """Per-block KRR LL (8, 340, 340) with W28 + rel p=0.5 + arousal LL."""
    unseen = bundle["unseen"]
    pix = np.uint8(bundle["pix"] >= 128).astype(np.float32)
    # kernels once
    kern = build_kernels(pix[train_ids], pix[unseen], lam=1.0)
    mice = ("mice1", "mice2")
    out = []
    for bi in range(len(bundle["msi"])):
        mi, si = int(bundle["msi"][bi, 0]), int(bundle["msi"][bi, 1])
        mouse = mice[mi]
        e = next(
            x
            for x in entries
            if x["split"] == "train" and x["mouse"] == mouse and x["session"] == f"session{si + 1}"
        )
        raw, _ = read_recording(root, e)
        Y = wc28(raw.mean(1)[train_ids]).reshape(len(train_ids), -1)
        _, Rc = krr(Y, kern)
        q = wc28(raw.mean(1)[unseen[bundle["truth"][bi]]]).reshape(340, -1)
        w = reliability(Y, wc28(raw[:, 0][train_ids]).reshape(len(train_ids), -1), kern, 0.5)
        L = poisson_ll_arousal(q, 1.0, Rc, w).astype(np.float32)
        out.append(L)
        print(f"  [krr] block={bi} {mouse} s{si+1} arg={(L.argmax(1)==bundle['truth'][bi]).mean()*100:.1f}%", flush=True)
    return np.stack(out)


def twin_logits(models, g16, root, bundle, rel, device, scale: float) -> np.ndarray:
    qc = query_counts_for_bundle(root, bundle, window_counts)
    mice = ("mice1", "mice2")
    L = []
    for bi in range(len(bundle["msi"])):
        mi, si = int(bundle["msi"][bi, 0]), int(bundle["msi"][bi, 1])
        rates = predict_rates_bag(models, g16[bundle["unseen"]], mice[mi], si, device)
        r = rel[mice[mi]]
        if isinstance(r, torch.Tensor):
            r = r.numpy()
        L.append(gain_invariant_poisson_ll_np(qc[bi], rates, r) * scale)
    return np.stack(L)


def _bayes_top1(bundle, Lf, blocks) -> float:
    hits = []
    for b in blocks:
        ch = decode_blocks(Lf[b][None], bundle["util"])[0]
        hits.append(float((ch == bundle["truth"][b]).mean()))
    return float(np.mean(hits) * 100)


def select_ensemble_f0(bundle, L79, Lk, Lt):
    """Sparse real-OCF search around v4 twin betas + KRR; few OCF calls."""
    best = {}
    for m_i, mouse in enumerate(("mice1", "mice2")):
        blocks = [b for b in range(8) if int(bundle["msi"][b, 0]) == m_i]
        v4_bt = 1.0 if mouse == "mice1" else 0.1
        # Minimal real-OCF grid: v4 twin anchor ± KRR only (4–5 calls)
        specs = [("add3", bk, v4_bt, 0.0, 0.0) for bk in (0.0, 0.1, 0.2, 0.35, 0.5)]
        # one blend probe near forensics KRR-scaled β
        specs.append(("blend", 0.0, 0.0, 0.5, 0.2))
        best_cfg, best_ocf = None, -1e9
        for mode, bk, bt, alpha, beta in specs:
            if mode == "add3":
                Lf = [fuse3(L79[b], Lk[b], Lt[b], bk, bt) for b in blocks]
            else:
                Lf = [fuse_blend(L79[b], Lk[b], Lt[b], alpha, beta) for b in blocks]
            ocf = float(np.mean([block_ocf(bundle, Lf[i], bundle["truth"][blocks[i]])[0] for i in range(len(blocks))]))
            top1 = float(
                np.mean(
                    [
                        (decode_blocks(Lf[i][None], bundle["util"])[0] == bundle["truth"][blocks[i]]).mean()
                        for i in range(len(blocks))
                    ]
                )
                * 100
            )
            if ocf > best_ocf + 1e-9:
                best_ocf = ocf
                best_cfg = {
                    "mode": mode,
                    "bk": bk,
                    "bt": bt,
                    "alpha": alpha,
                    "beta": beta,
                    "proxy_bayes_top1": top1,
                    "ocf_mouse_blocks": ocf,
                }
            print(f"  [cand] {mouse} {mode} bk={bk} bt={bt} a={alpha} β={beta} ocf={ocf:.3f} top1={top1:.1f}", flush=True)
        best[mouse] = best_cfg
        print(f"[select] {mouse} {best[mouse]}", flush=True)
    return best


def apply_ensemble(bundle, L79, Lk, Lt, sel) -> np.ndarray:
    mice = ("mice1", "mice2")
    out = []
    for b in range(8):
        mouse = mice[int(bundle["msi"][b, 0])]
        cfg = sel[mouse]
        if cfg["mode"] == "add3":
            out.append(fuse3(L79[b], Lk[b], Lt[b], cfg["bk"], cfg["bt"]))
        else:
            out.append(fuse_blend(L79[b], Lk[b], Lt[b], cfg["alpha"], cfg["beta"]))
    return np.stack(out)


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


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    assert not str(CACHE).startswith("/tmp")
    t0 = time.time()
    device = device_prefer()
    report = {
        "experiment": "exp84_v4b_ensemble",
        "ALLOW_KAGGLE_SUBMIT": False,
        "device": str(device),
        "cache": str(CACHE),
        "parent": "exp84_v4",
    }
    print(f"[v4b] device={device}", flush=True)

    v4 = json.loads((OUT / "REPORT_v4.json").read_text())
    twin_scale = float(v4.get("f0_logit_scale", 15.677))
    v4_delta = float(v4["f0_gate"]["delta"])
    report["v4_baseline_delta"] = v4_delta
    report["twin_logit_scale"] = twin_scale

    paths = load_paths()
    root = paths.official
    images = np.load(root / "train/pictures.npz")["images"]
    codes = np.load(RUNS / "exp56_render_transfer" / "mapping.npz")["code"]
    config = tuple(json.loads((RUNS / "exp79_font_raster" / "high_resolution" / "config.json").read_text())["config"])
    groups = [s.unseen_targets for s in make_fold_splits(images, seed=0)] + sources(images)
    f0_ids, f4_ids, f5_ids = map(np.asarray, (groups[0], groups[4], groups[5]))
    exclude = np.unique(np.concatenate([f0_ids, f4_ids, f5_ids]))
    train1728 = np.setdiff1d(np.arange(len(images)), exclude)
    train2408_f0 = np.setdiff1d(np.arange(len(images)), f0_ids)

    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    # unit counts from catalog via one recording
    n_units, n_sess = {}, {"mice1": 4, "mice2": 4}
    for mouse in ("mice1", "mice2"):
        e = next(x for x in entries if x["split"] == "train" and x["mouse"] == mouse and x["session"] == "session1")
        raw, _ = read_recording(root, e)
        n_units[mouse] = raw.shape[2]

    g16 = np.load(CACHE_V4 / "g16_render.npy")
    models = load_twin_models(n_units, n_sess, device)
    # uniform rel (v4 report had ~1.0); mild unit ones
    rel = {m: np.ones(n_units[m], np.float32) for m in n_units}

    f0 = load_or_build_gallery(0, root=root, runs=RUNS, cache_dir=V3C, images=images, codes=codes, config=config)
    L79 = f0["logits"]
    target_std = float(np.mean([double_center(L79[b]).std() for b in range(8)]))

    # Twin logits (cached)
    twin_path = CACHE / "L84_f0.npy"
    if twin_path.exists():
        Lt_raw = np.load(twin_path)
        print("[v4b] L84 cache hit", flush=True)
    else:
        print("[v4b] twin LL f0…", flush=True)
        Lt_raw = twin_logits(models, g16, root, f0, rel, device, scale=1.0)
        np.save(twin_path, Lt_raw)
    # apply same scale as v4
    Lt = Lt_raw * twin_scale

    rows_summary = {}
    selected = {}

    def run_f0_n(nname, tids, *, full_ocf: bool):
        print(f"[v4b] KRR {nname}…", flush=True)
        krr_path = CACHE / f"Lkrr_f0_{nname}.npy"
        if krr_path.exists():
            Lk = np.load(krr_path)
        else:
            Lk = krr_logits_for_bundle(root, f0, tids, entries)
            np.save(krr_path, Lk)
        Lk_s = np.stack([scale_to_std(Lk[b], target_std) for b in range(8)])
        # Match v4: use twin logits at twin_scale, then dc inside fuse (no second std warp)
        Lt_use = Lt

        sel_path = CACHE / f"select_{nname}.json"
        if sel_path.exists():
            print(f"[v4b] reuse select {sel_path.name}", flush=True)
            sel = json.loads(sel_path.read_text())
        else:
            print(f"[v4b] select ensemble on f0 ({nname})…", flush=True)
            sel = select_ensemble_f0(f0, L79, Lk_s, Lt_use)
            sel_path.write_text(json.dumps(sel, indent=2, default=float))
        Lf = apply_ensemble(f0, L79, Lk_s, Lt_use, sel)

        table = []
        arms = [("exp79_beta0", L79), ("ensemble", Lf)]
        if full_ocf:
            twin_ref = np.stack(
                [
                    fuse3(L79[b], Lk_s[b], Lt_use[b], 0.0, 1.0 if int(f0["msi"][b, 0]) == 0 else 0.1)
                    for b in range(8)
                ]
            )
            arms.insert(1, ("twin_only", twin_ref))
        for name, Lx in arms:
            row = eval_arm(f0, Lx, f0["choice_exp79"])
            row["arm"] = name
            row["task"] = "T1_f0"
            table.append(row)
            print(
                f"  {name}: OCF={row['mean_ocf']:.3f} Δ={row['delta_vs_exp79']:+.3f} "
                f"z={row['paired_z']:.2f} bayes={row['top1_bayes']:.1f}%",
                flush=True,
            )
        for name, Lx in [
            ("krr_stand", np.stack([double_center(Lk_s[b]) for b in range(8)])),
            ("twin_stand", np.stack([double_center(Lt_use[b]) for b in range(8)])),
        ]:
            ch = decode_blocks(Lx, f0["util"])
            table.append(
                {
                    "task": "T1_f0",
                    "arm": name,
                    "mean_ocf": None,
                    "delta_vs_exp79": None,
                    "paired_z": None,
                    "top1_bayes": float((ch == f0["truth"]).mean() * 100),
                    "top1_argmax": float((Lx.argmax(-1) == f0["truth"]).mean() * 100),
                }
            )
            print(f"  {name}: bayes={table[-1]['top1_bayes']:.1f}%", flush=True)

        ens = next(r for r in table if r["arm"] == "ensemble")
        rows_summary[nname] = {
            "select": sel,
            "table": table,
            "delta": ens["delta_vs_exp79"],
            "z": ens["paired_z"],
        }
        selected[nname] = {
            "sel": sel,
            "Lk_s": Lk_s,
            "Lt_s": Lt_use,
            "ens_delta": ens["delta_vs_exp79"],
        }

    # Primary hygienic n1728 with full OCF; n2408 select+ensemble OCF only (diagnostic)
    run_f0_n("n1728", train1728, full_ocf=True)
    run_f0_n("n2408", train2408_f0, full_ocf=False)

    d1728 = rows_summary["n1728"]["delta"]
    d2408 = rows_summary["n2408"]["delta"]
    if d2408 >= d1728 + 0.15 and d2408 >= v4_delta + 0.10:
        locked_n = "n2408"
        report["lock_note"] = "n2408 wins on f0 by ≥+0.15 vs n1728 and beats v4"
    else:
        locked_n = "n1728"
        report["lock_note"] = "n1728 locked for confirmation hygiene"
    report["f0_by_n"] = {
        k: {"delta": v["delta"], "z": v["z"], "select": v["select"], "table": v["table"]}
        for k, v in rows_summary.items()
    }
    report["locked_n"] = locked_n
    print(f"[v4b] LOCKED {locked_n} Δ={rows_summary[locked_n]['delta']:+.3f} (v4 was {v4_delta:+.3f})", flush=True)

    # Absolute discovery gate (v4 already cleared); beats_v4 tracked separately
    ens_d = rows_summary[locked_n]["delta"]
    ens_z = rows_summary[locked_n]["z"]
    gate_ok = ens_d >= 0.20 and ens_z >= 2.5
    beats_v4 = ens_d >= v4_delta + 0.10
    report["f0_gate"] = {
        "pass": gate_ok,
        "beats_v4": beats_v4,
        "ens_delta": ens_d,
        "ens_z": ens_z,
        "v4_delta": v4_delta,
        "need": "Δ>=0.20 & z>=2.5",
    }

    if not gate_ok:
        report["verdict"] = "ITERATE"
        report["note"] = "ensemble did not clear v4 lift on f0 — f4/f5 not re-scored"
        report["wall_s"] = time.time() - t0
        (OUT / "REPORT_v4b.json").write_text(json.dumps(report, indent=2, default=float))
        (CACHE / "REPORT_v4b.json").write_text(json.dumps(report, indent=2, default=float))
        _write_md(report)
        print("[STOP]", report["verdict"], flush=True)
        return

    # f4/f5 confirmation with locked sel; KRR train = all \ fold_unseen (2408) if locked n2408 else 1728-style exclude-3
    sel = selected[locked_n]["sel"]
    # twin scale fixed; recompute Lt for f4/f5
    table = list(rows_summary[locked_n]["table"])
    for fold in (4, 5):
        print(f"[v4b] confirm f{fold}…", flush=True)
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
        if locked_n == "n2408":
            tids = np.setdiff1d(np.arange(len(images)), b["unseen"])
        else:
            tids = train1728
        Lk = krr_logits_for_bundle(root, b, tids, entries)
        tstd = float(np.mean([double_center(b["logits"][i]).std() for i in range(8)]))
        Lk_s = np.stack([scale_to_std(Lk[i], tstd) for i in range(8)])
        Lt_f = twin_logits(models, g16, root, b, rel, device, scale=twin_scale)
        Lf = apply_ensemble(b, b["logits"], Lk_s, Lt_f, sel)
        for name, Lx in [("exp79_beta0", b["logits"]), ("ensemble", Lf)]:
            row = eval_arm(b, Lx, b["choice_exp79"])
            row["arm"] = name
            row["task"] = f"T1_f{fold}"
            table.append(row)
            print(f"  f{fold} {name}: OCF={row['mean_ocf']:.3f} Δ={row['delta_vs_exp79']:+.3f} z={row['paired_z']:.2f}", flush=True)

    f4e = next(r for r in table if r["task"] == "T1_f4" and r["arm"] == "ensemble")
    f5e = next(r for r in table if r["task"] == "T1_f5" and r["arm"] == "ensemble")
    conf_ok = (
        f4e["delta_vs_exp79"] >= 0.30
        and f5e["delta_vs_exp79"] >= 0.30
        and f4e["paired_z"] >= 2.5
        and f5e["paired_z"] >= 2.5
    )
    # also vs v4 fused deltas
    v4_table = v4.get("table") or []
    v4_f4 = next((r for r in v4_table if r["task"] == "T1_f4" and r["arm"] == "exp84_fused"), None)
    v4_f5 = next((r for r in v4_table if r["task"] == "T1_f5" and r["arm"] == "exp84_fused"), None)
    report["table"] = table
    report["confirmation"] = {
        "pass": conf_ok,
        "f4": f4e,
        "f5": f5e,
        "v4_f4_delta": None if v4_f4 is None else v4_f4["delta_vs_exp79"],
        "v4_f5_delta": None if v4_f5 is None else v4_f5["delta_vs_exp79"],
    }
    if conf_ok:
        beat_v4 = True
        if v4_f4 is not None and v4_f5 is not None:
            beat_v4 = (
                f4e["delta_vs_exp79"] + f5e["delta_vs_exp79"]
                >= v4_f4["delta_vs_exp79"] + v4_f5["delta_vs_exp79"] + 0.20
            )
        report["verdict"] = "GO_CANDIDATE" if beat_v4 else "ITERATE_OR_GO"
        report["note"] = "ensemble cleared f0 and f4/f5 confirmation"
        report["next_lever"] = (
            "If GO: mice2-weighted twin + KRR@fold-2408 bag; still no submit until unlock. "
            "Consider T2/T3 only after user unlock path."
        )
    else:
        report["verdict"] = "ITERATE"
        report["note"] = "f0 ensemble ok-ish but f4/f5 confirmation failed"
        report["next_lever"] = "Drop n2408 peek; boost mice2 twin; try Hungarian-assign KRR prior"

    report["wall_s"] = time.time() - t0
    (OUT / "REPORT_v4b.json").write_text(json.dumps(report, indent=2, default=float))
    (CACHE / "REPORT_v4b.json").write_text(json.dumps(report, indent=2, default=float))
    _write_md(report)
    print("[done]", report["verdict"], flush=True)


def _write_md(report: dict):
    lines = [
        "# EXP84_v4b — KRR + Twin Ensemble",
        "",
        f"**Verdict: {report.get('verdict')}** · `ALLOW_KAGGLE_SUBMIT=False`",
        "",
        f"- Parent v4 fused f0 Δ = {report.get('v4_baseline_delta')}",
        f"- Locked KRR train: **{report.get('locked_n')}** — {report.get('lock_note')}",
        f"- f0 gate: `{report.get('f0_gate')}`",
        "",
        "## f0 by n",
    ]
    for n, blk in (report.get("f0_by_n") or {}).items():
        lines.append(f"### {n} (Δ={blk['delta']:+.3f}, z={blk['z']:.2f})")
        lines.append(f"select: `{blk['select']}`")
        for row in blk["table"]:
            if row["arm"] in ("exp79_beta0", "ensemble", "krr_only", "twin_only", "krr_stand", "twin_stand"):
                if row.get("mean_ocf") is None:
                    lines.append(f"- {row['arm']}: bayes={row['top1_bayes']:.1f}%")
                else:
                    lines.append(
                        f"- {row['arm']}: OCF={row['mean_ocf']:.3f} Δ={row['delta_vs_exp79']:+.3f} "
                        f"z={row['paired_z']:.2f} bayes={row['top1_bayes']:.1f}%"
                    )
    if report.get("confirmation"):
        lines += ["", "## Confirmation", f"`{report['confirmation']}`"]
    lines += ["", f"## Note\n{report.get('note','')}", f"\n## Next\n{report.get('next_lever','')}"]
    (OUT / "REPORT_v4b.md").write_text("\n".join(lines))
    (CACHE / "REPORT_v4b.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
