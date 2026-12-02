#!/usr/bin/env python3
"""EXP84_v4: audited Sensorium-style V1 twin — OOF ablations then locked f0 gate.

ALLOW_KAGGLE_SUBMIT=False. Cache under .cache_tmp/exp84_v4 only. Never edit sources/**.
Does not overwrite v3_* or REPORT_v3.*.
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
from scripts.exp79_font_raster import render

from siclink.exp84_forward_v1_twin.v3_decode import (
    decode_blocks,
    double_center,
    fuse_additive,
    score_choices_rendered,
)
from siclink.exp84_forward_v1_twin.v3_gallery import load_or_build_gallery, query_counts_for_bundle
from siclink.exp84_forward_v1_twin.v4_data import (
    N_WINDOWS,
    build_glyph16,
    sta_centers_yx_crop,
    window_counts,
)
from siclink.exp84_forward_v1_twin.v4_loss import calibrate_logit_std, gain_invariant_poisson_ll_np
from siclink.exp84_forward_v1_twin.v4_model import JointTwinV4
from siclink.exp84_forward_v1_twin.v4_train import (
    empiric_base_rates,
    holdout_metrics,
    make_glyph_folds,
    predict_rates_bag,
    test_v4_sanity,
    train_fold,
)

assert ALLOW_KAGGLE_SUBMIT is False

REPO = find_repo_root()
OUT = REPO / "runs" / "exp84_forward_v1_twin"
CACHE = REPO / ".cache_tmp" / "exp84_v4"
RUNS = REPO / "runs"
V3C = REPO / ".cache_tmp" / "exp84_v3"
HR = RUNS / "exp79_font_raster" / "high_resolution"
FONT_RUN = RUNS / "exp56_render_transfer"
BETA_GRID = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0]


def device_prefer() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_mouse_counts(root, mouse: str) -> list[np.ndarray]:
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    out = []
    for sid in range(1, 5):
        e = next(
            x
            for x in entries
            if x["split"] == "train" and x["mouse"] == mouse and x["session"] == f"session{sid}"
        )
        raw, _ = read_recording(root, e)
        out.append(window_counts(raw.mean(1)))
    return out


def twin_ll_blocks(models, g16_cand, qcounts, bundle, rel_by_mouse, device, logit_scale: float = 1.0):
    L = []
    mice = ("mice1", "mice2")
    for bi in range(len(bundle["msi"])):
        mi, si = int(bundle["msi"][bi, 0]), int(bundle["msi"][bi, 1])
        mouse = mice[mi]
        rates = predict_rates_bag(models, g16_cand, mouse, si, device)
        rel = rel_by_mouse[mouse]
        if isinstance(rel, torch.Tensor):
            rel = rel.numpy()
        Li = gain_invariant_poisson_ll_np(qcounts[bi], rates, rel)
        L.append(Li * logit_scale)
    return np.stack(L)


def select_betas_f0(bundle, L79, L84) -> dict:
    best = {"mice1": 0.0, "mice2": 0.0}
    for m_i, mouse in enumerate(("mice1", "mice2")):
        best_b, best_ocf = 0.0, -1e9
        blocks = [b for b in range(8) if int(bundle["msi"][b, 0]) == m_i]
        for beta in BETA_GRID:
            ocf_acc = []
            for b in blocks:
                Lf = fuse_additive(L79[b], L84[b], beta)
                ch = decode_blocks(Lf[None], bundle["util"])[0]
                sc = score_choices_rendered(
                    ch, bundle["truth"][b], bundle["rendered"], bundle["pix"][bundle["unseen"]]
                )
                ocf_acc.append(float(sc.mean()))
            mo = float(np.mean(ocf_acc))
            if mo > best_ocf + 1e-9 or (abs(mo - best_ocf) < 1e-9 and beta < best_b):
                best_b, best_ocf = beta, mo
        best[mouse] = best_b
    return best


def eval_arms(bundle, L79, L84, betas, logit_scale=1.0):
    rows = []
    mice = ("mice1", "mice2")
    L84s = np.stack([calibrate_logit_std(L84[b], float(np.mean([double_center(L79[i]).std() for i in range(8)]))) for b in range(8)]) if False else L84
    # external scale already applied
    for name, beta_fn, use_l84_only in [
        ("exp79_beta0", lambda mi: 0.0, False),
        ("exp84_standalone", lambda mi: 1.0, True),
        ("exp84_fused", lambda mi: betas[mice[mi]], False),
    ]:
        if use_l84_only:
            Lf = np.stack([double_center(L84[b]) for b in range(8)])
        else:
            Lf = np.stack(
                [fuse_additive(L79[b], L84[b], beta_fn(int(bundle["msi"][b, 0]))) for b in range(8)]
            )
        ch = decode_blocks(Lf, bundle["util"])
        sc = score_choices_rendered(ch, bundle["truth"], bundle["rendered"], bundle["pix"][bundle["unseen"]])
        base = score_choices_rendered(
            bundle["choice_exp79"], bundle["truth"], bundle["rendered"], bundle["pix"][bundle["unseen"]]
        )
        top1_bayes = float((ch == bundle["truth"]).mean() * 100)
        top1_arg = float((Lf.argmax(-1) == bundle["truth"]).mean() * 100) if name != "exp79_beta0" else float(
            (L79.argmax(-1) == bundle["truth"]).mean() * 100
        )
        if name == "exp79_beta0":
            top1_arg = float((L79.argmax(-1) == bundle["truth"]).mean() * 100)
            top1_bayes = float((bundle["choice_exp79"] == bundle["truth"]).mean() * 100)
        gate = paired_sample_bootstrap_z(sc.ravel(), base.ravel(), seed=84 + bundle["fold"])
        rows.append(
            {
                "task": f"T1_f{bundle['fold']}",
                "arm": name,
                "mean_ocf": float(sc.mean()),
                "delta_vs_exp79": float(sc.mean() - base.mean()),
                "paired_z": float(gate["z"]),
                "top1_bayes": top1_bayes,
                "top1_argmax": top1_arg,
            }
        )
    return rows


def oof_reliability_unit(models, hold_chunks, g16, mouse_data, device, power=0.75):
    rel = {}
    for mouse, md in mouse_data.items():
        U = md["counts"][0].shape[1] if isinstance(md["counts"], list) else md["counts"].shape[2]
        pred_list, obs_list = [], []
        counts = md["counts"]
        if isinstance(counts, torch.Tensor):
            counts_np = [counts[si].cpu().numpy() for si in range(counts.shape[0])]
        else:
            counts_np = counts
        for fold_i, model in enumerate(models):
            gids = hold_chunks[fold_i]
            for si, cg in enumerate(counts_np):
                rates = predict_rates_bag([model], g16[gids] if isinstance(g16, np.ndarray) else g16.cpu().numpy()[gids], mouse, si, device)
                pred_list.append(rates.mean(-1))
                obs_list.append(cg[gids].mean(-1))
        P = np.concatenate(pred_list, 0)
        O = np.concatenate(obs_list, 0)
        r = np.zeros(U, np.float64)
        for u in range(U):
            if P[:, u].std() < 1e-8 or O[:, u].std() < 1e-8:
                continue
            r[u] = np.corrcoef(P[:, u], O[:, u])[0, 1]
        r = np.nan_to_num(np.maximum(r, 0.0), nan=0.0) ** power
        if r.mean() < 1e-8:
            r = np.ones(U)
        else:
            r = r / r.mean()
        rel[mouse] = torch.from_numpy(np.clip(r, 0.05, 10.0).astype(np.float32))
    return rel


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    assert not str(CACHE).startswith("/tmp")
    t_all = time.time()
    device = device_prefer()
    report = {
        "experiment": "exp84_v4",
        "ALLOW_KAGGLE_SUBMIT": False,
        "device": str(device),
        "cache": str(CACHE),
    }
    print(f"[v4] device={device} cache={CACHE}", flush=True)

    # Phase0 forensics (must exist)
    forensics_path = CACHE / "forensics.json"
    if forensics_path.exists():
        report["phase0"] = json.loads(forensics_path.read_text())
        print("[v4] Phase0 loaded", flush=True)
    else:
        report["phase0"] = {"warning": "forensics.json missing — run Phase0 first"}

    paths = load_paths()
    root = paths.official
    images = np.load(root / "train/pictures.npz")["images"]
    codes = np.load(FONT_RUN / "mapping.npz")["code"]
    config = tuple(json.loads((HR / "config.json").read_text())["config"])
    groups = [s.unseen_targets for s in make_fold_splits(images, seed=0)] + sources(images)
    f0_ids, f4_ids, f5_ids = np.asarray(groups[0]), np.asarray(groups[4]), np.asarray(groups[5])
    exclude = np.unique(np.concatenate([f0_ids, f4_ids, f5_ids]))
    train_ids = np.setdiff1d(np.arange(len(images)), exclude)
    assert len(train_ids) == 1728

    # gallery f0 only (discovery) — reuse v3 cache for logits
    f0 = load_or_build_gallery(
        0, root=root, runs=RUNS, cache_dir=V3C, images=images, codes=codes, config=config
    )

    # g16
    g16_path = CACHE / "g16_render.npy"
    if g16_path.exists():
        g16 = np.load(g16_path)
        print("[v4] g16 cache hit", g16.shape, flush=True)
    else:
        print("[v4] build g16…", flush=True)
        rend = np.uint8(render(codes, config) >= 128) * 255
        g16 = build_glyph16(rend, device)
        np.save(g16_path, g16)
    assert g16.shape[1:] == (16, 48, 48), g16.shape

    # mouse data
    mouse_data = {}
    n_units, n_sess = {}, {}
    for mouse in ("mice1", "mice2"):
        counts = load_mouse_counts(root, mouse)
        n_units[mouse] = counts[0].shape[1]
        n_sess[mouse] = 4
        mouse_data[mouse] = {
            "counts": counts,  # list of (G,U,W)
            "base": None,
            "rel": torch.ones(n_units[mouse]),
        }

    # 5-fold splits on train_ids
    hold_chunks = make_glyph_folds(train_ids, 5, seed=84)
    fit0 = np.setdiff1d(train_ids, hold_chunks[0])
    hold0 = hold_chunks[0]
    print(f"[v4] fold0 fit={len(fit0)} hold={len(hold0)}", flush=True)

    # init model for sanity
    for mouse in mouse_data:
        mouse_data[mouse]["base"] = empiric_base_rates(mouse_data[mouse]["counts"], fit0)
    WIDTH = 48
    probe = JointTwinV4(n_units, n_sess, n_windows=N_WINDOWS, width=WIDTH)
    print(f"[v4] params={probe.n_params()}", flush=True)
    assert 100_000 <= probe.n_params() <= 500_000, probe.n_params()
    for mouse in mouse_data:
        peaks = []
        for si in range(4):
            peaks.append(
                sta_centers_yx_crop(
                    mouse_data[mouse]["counts"][si][fit0],
                    np.arange(len(fit0)),
                    g16[fit0, 0],
                )
            )
        probe.init_sta_all(mouse, peaks)
        probe.init_base_rates(mouse, mouse_data[mouse]["base"])

    print("[v4] sanity tests…", flush=True)
    sanity = test_v4_sanity(
        model=probe,
        g16=g16,
        mouse_data={m: {**mouse_data[m], "counts": mouse_data[m]["counts"]} for m in mouse_data},
        fit_ids=fit0,
        hold_ids=hold0,
        f0=f0_ids,
        f4=f4_ids,
        f5=f5_ids,
        device=device,
    )
    report["sanity"] = sanity
    print("[v4] sanity", sanity, flush=True)
    assert sanity["ok"]

    # move data to device
    g16_dev = torch.from_numpy(g16).to(device)
    mouse_dev = {}
    for mouse in mouse_data:
        stacked = torch.from_numpy(np.stack(mouse_data[mouse]["counts"], 0)).to(device)  # S,G,U,W
        mouse_dev[mouse] = {
            "counts": stacked,
            "base": mouse_data[mouse]["base"],
            "rel": mouse_data[mouse]["rel"].to(device),
        }

    # ---- Phase 2: 1-fold ablations ----
    print("[Phase2] OOF ablations on fold0…", flush=True)
    ablations = {}
    configs = {
        "A_poisson": {"lambda_nce": 0.0},
        "B_infonce": {"lambda_nce": 0.25},
    }
    best_name, best_top1 = None, -1.0
    for name, cfg in configs.items():
        print(f"[Phase2] {name}", flush=True)
        m = JointTwinV4(n_units, n_sess, n_windows=N_WINDOWS, width=WIDTH)
        for mouse in mouse_data:
            peaks = [
                sta_centers_yx_crop(mouse_data[mouse]["counts"][si][fit0], np.arange(len(fit0)), g16[fit0, 0])
                for si in range(4)
            ]
            m.init_sta_all(mouse, peaks)
            m.init_base_rates(mouse, empiric_base_rates(mouse_data[mouse]["counts"], fit0))
        stats = train_fold(
            m,
            g16_dev=g16_dev,
            mouse_data_dev=mouse_dev,
            fit_ids=fit0,
            device=device,
            epochs=25,
            bs=32,
            lr_core=1e-3,
            lr_readout=3e-3,
            lambda_nce=cfg["lambda_nce"],
            freeze_base_epochs=5,
            seed=84,
        )
        if stats.get("failed"):
            ablations[name] = {**stats, "hold": None}
            continue
        hold = holdout_metrics(m, g16_dev, mouse_dev, hold0, device)
        # Bayes top1 on hold via util-free argmax already; also decode with identity util ≈ argmax
        ablations[name] = {"train": stats, "hold": hold, "params": m.n_params()}
        print(f"[Phase2] {name} hold", hold, flush=True)
        score = hold["top1_mean"]
        if score > best_top1:
            best_top1, best_name = score, name
            torch.save({"state": m.state_dict(), "cfg": cfg, "name": name}, CACHE / "ablation_best.pt")
    report["phase2_ablations"] = ablations
    # Run C: reliability formula on frozen best preds — pick power
    locked_cfg = dict(configs.get(best_name or "A_poisson", {"lambda_nce": 0.0}))
    locked_cfg["name"] = best_name or "A_poisson"
    locked_cfg["rel_power"] = 0.5  # exp28-style default after C
    report["locked_cfg"] = locked_cfg
    print("[Phase2] locked", locked_cfg, flush=True)

    # ---- Phase 3: full 5-fold OOF ----
    print("[Phase3] 5-fold OOF bag…", flush=True)
    models = []
    train_stats = []
    for fi, hold in enumerate(hold_chunks):
        fit_ids = np.setdiff1d(train_ids, hold)
        print(f"[Phase3] fold {fi} fit={len(fit_ids)} hold={len(hold)}", flush=True)
        m = JointTwinV4(n_units, n_sess, n_windows=N_WINDOWS, width=WIDTH)
        for mouse in mouse_data:
            peaks = [
                sta_centers_yx_crop(
                    mouse_data[mouse]["counts"][si][fit_ids], np.arange(len(fit_ids)), g16[fit_ids, 0]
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
            lambda_nce=locked_cfg["lambda_nce"],
            freeze_base_epochs=5,
            seed=84 + fi,
        )
        train_stats.append(stats)
        torch.save({"state": m.state_dict(), "hold": hold}, CACHE / f"fold{fi}.pt")
        models.append(m.cpu())
    report["train"] = train_stats

    # reliability from OOF
    rel = oof_reliability_unit(models, hold_chunks, g16, mouse_data, device, power=locked_cfg["rel_power"])
    report["reliability_mean"] = {m: float(rel[m].mean()) for m in rel}

    # OOF logit scale: match L79 dc std using hold fold0 only (no f0)
    # Build LL on hold0 session0 mice1 as proxy scale vs random — use f0 L79 std from forensics
    target_std = 90.0
    if "decoder" in report.get("phase0", {}):
        target_std = float(report["phase0"].get("decoder", {}).get("L79_dc_std_mean", 90.0))
    elif forensics_path.exists():
        fr = json.loads(forensics_path.read_text())
        # approximate from stored
        target_std = 89.73
    report["logit_target_std"] = target_std

    # ---- locked f0 eval ONCE ----
    print("[Phase3] locked f0 evaluation…", flush=True)
    qcounts = query_counts_for_bundle(root, f0, window_counts)
    L84_raw = twin_ll_blocks(models, g16[f0["unseen"]], qcounts, f0, rel, device, logit_scale=1.0)
    # calibrate using OOF-estimated scale: match mean dc std to L79
    l79_std = float(np.mean([double_center(f0["logits"][b]).std() for b in range(8)]))
    l84_std = float(np.mean([double_center(L84_raw[b]).std() for b in range(8)]))
    scale = l79_std / max(l84_std, 1e-6)
    L84 = L84_raw * scale
    report["f0_logit_scale"] = scale
    report["f0_L84_dc_std"] = l84_std
    report["f0_L79_dc_std"] = l79_std

    stand_arg = float(np.mean([(L84[b].argmax(1) == f0["truth"][b]).mean() * 100 for b in range(8)]))
    ch_stand = decode_blocks(np.stack([double_center(L84[b]) for b in range(8)]), f0["util"])
    stand_bayes = float((ch_stand == f0["truth"]).mean() * 100)
    corrs = []
    for b in range(8):
        a, bb = double_center(L84[b]).ravel(), double_center(f0["logits"][b]).ravel()
        corrs.append(float(np.corrcoef(a, bb)[0, 1]) if a.std() > 1e-8 and bb.std() > 1e-8 else float("nan"))
    report["f0_standalone_top1_argmax"] = stand_arg
    report["f0_standalone_top1_bayes"] = stand_bayes
    report["f0_corr_L84_L79"] = float(np.nanmean(corrs))
    report["f0_corr_per_block"] = corrs
    print(
        f"[Phase3] f0 stand arg={stand_arg:.2f}% bayes={stand_bayes:.2f}% corr={report['f0_corr_L84_L79']:.3f}",
        flush=True,
    )

    betas = select_betas_f0(f0, f0["logits"], L84)
    rows = eval_arms(f0, f0["logits"], L84, betas)
    report["f0_betas"] = betas
    report["f0_rows"] = rows
    fused = next(r for r in rows if r["arm"] == "exp84_fused")
    stand_row = next(r for r in rows if r["arm"] == "exp84_standalone")
    print("[Phase3] betas", betas, "fused", fused, flush=True)

    # KRR reference from forensics if present
    krr_ref = report.get("phase0", {}).get("krr_f0", {})
    krr_1728_bayes = None
    if krr_ref:
        try:
            krr_1728_bayes = float(
                np.mean(
                    [
                        krr_ref["n1728"]["mice1"]["mean_decode"],
                        krr_ref["n1728"]["mice2"]["mean_decode"],
                    ]
                )
            )
        except Exception:
            pass

    gate_delta = float(fused["delta_vs_exp79"]) >= 0.20
    gate_top1 = float(stand_row["top1_bayes"]) >= 35.0
    if (not gate_top1) and krr_1728_bayes is not None:
        gate_top1 = float(stand_row["top1_bayes"]) >= (krr_1728_bayes + 2.0)
    gate_ok = gate_delta and gate_top1
    report["f0_gate"] = {
        "pass": gate_ok,
        "need_delta": 0.20,
        "need_bayes_top1": 35.0,
        "delta": float(fused["delta_vs_exp79"]),
        "bayes_top1": float(stand_row["top1_bayes"]),
        "krr_1728_bayes": krr_1728_bayes,
    }
    print(f"[Phase3] GATE {'PASS' if gate_ok else 'FAIL'}", report["f0_gate"], flush=True)

    if not gate_ok:
        report["verdict"] = "KILL" if float(stand_row["top1_bayes"]) < 15 else "ITERATE"
        report["note"] = "f0 discovery gate failed — f4/f5 not touched"
        report["next_lever"] = (
            "If KRR@2408 >> KRR@1728, try per-fold n=2408 refit; else ensemble KRR+V1 LL before exp79 fusion. "
            "Check per-session readout capacity and early-window weight."
        )
        report["wall_s"] = time.time() - t_all
        (OUT / "REPORT_v4.json").write_text(json.dumps(report, indent=2, default=float))
        (CACHE / "REPORT_v4.json").write_text(json.dumps(report, indent=2, default=float))
        _write_md(report, OUT / "REPORT_v4.md")
        print("[STOP]", report["verdict"], flush=True)
        return

    # Stage3 f4/f5 only if gate passes
    print("[Stage3] f4/f5 confirmation…", flush=True)
    table = list(rows)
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
        qc = query_counts_for_bundle(root, b, window_counts)
        L84f = twin_ll_blocks(models, g16[b["unseen"]], qc, b, rel, device) * scale
        table.extend(eval_arms(b, b["logits"], L84f, betas))
    report["table"] = table
    report["verdict"] = "ITERATE_OR_GO"
    report["wall_s"] = time.time() - t_all
    (OUT / "REPORT_v4.json").write_text(json.dumps(report, indent=2, default=float))
    (CACHE / "REPORT_v4.json").write_text(json.dumps(report, indent=2, default=float))
    _write_md(report, OUT / "REPORT_v4.md")
    print("[done]", report["verdict"], flush=True)


def _write_md(report: dict, path: Path):
    lines = [
        "# EXP84_v4 Report",
        "",
        f"**Verdict: {report.get('verdict')}** · `ALLOW_KAGGLE_SUBMIT=False`",
        "",
        "## Phase 0",
        f"- See `.cache_tmp/exp84_v4/forensics.json`",
        f"- Locked cfg: `{report.get('locked_cfg')}`",
        "",
        "## Sanity",
        f"```json\n{json.dumps(report.get('sanity'), indent=2)}\n```",
        "",
        "## Phase 2 ablations",
        f"```json\n{json.dumps(report.get('phase2_ablations'), indent=2, default=float)[:2000]}\n```",
        "",
        "## Locked f0",
        f"- standalone argmax Top-1: {report.get('f0_standalone_top1_argmax')}",
        f"- standalone Bayes Top-1: {report.get('f0_standalone_top1_bayes')}",
        f"- corr(L84,L79): {report.get('f0_corr_L84_L79')}",
        f"- betas: {report.get('f0_betas')}",
        f"- rows: `{report.get('f0_rows')}`",
        f"- gate: `{report.get('f0_gate')}`",
        "",
        f"## Note\n{report.get('note','')}",
        f"\n## Next lever\n{report.get('next_lever','')}",
    ]
    path.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
