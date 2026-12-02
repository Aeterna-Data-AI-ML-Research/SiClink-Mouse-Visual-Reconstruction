#!/usr/bin/env python3
"""EXP84_v4f: joint retrain with mice2 Poisson loss ×2 (from scratch, 5-fold bag).

Writes REPORT_v4f. Cache .cache_tmp/exp84_v4f. ALLOW_KAGGLE_SUBMIT=False.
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
from siclink.exp84_forward_v1_twin.v3_decode import (
    decode_blocks,
    double_center,
    fuse_additive,
    score_choices_rendered,
)
from siclink.exp84_forward_v1_twin.v3_gallery import load_or_build_gallery, query_counts_for_bundle
from siclink.exp84_forward_v1_twin.v4_data import N_WINDOWS, sta_centers_yx_crop, window_counts
from siclink.exp84_forward_v1_twin.v4_loss import (
    gain_invariant_poisson_ll_np,
    gain_invariant_poisson_nll,
    rf_regularizer,
)
from siclink.exp84_forward_v1_twin.v4_model import JointTwinV4
from siclink.exp84_forward_v1_twin.v4_train import empiric_base_rates, make_glyph_folds, predict_rates_bag

assert ALLOW_KAGGLE_SUBMIT is False

REPO = find_repo_root()
OUT = REPO / "runs" / "exp84_forward_v1_twin"
CACHE_V4 = REPO / ".cache_tmp" / "exp84_v4"
CACHE = REPO / ".cache_tmp" / "exp84_v4f"
RUNS = REPO / "runs"
V3C = REPO / ".cache_tmp" / "exp84_v3"

MOUSE_W = {"mice1": 1.0, "mice2": 2.0}
BETA_M1 = [0.0, 0.5, 0.75, 1.0]
BETA_M2 = [0.0, 0.05, 0.1, 0.12, 0.2]
EPOCHS = 40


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


def train_fold_weighted(
    model,
    *,
    g16_dev,
    mouse_data_dev,
    fit_ids,
    device,
    mouse_w,
    epochs=EPOCHS,
    bs=32,
    lr_core=1e-3,
    lr_readout=3e-3,
    freeze_base_epochs=5,
    seed=84,
):
    model = model.to(device)
    core_params = list(model.core.parameters())
    other = [p for n, p in model.named_parameters() if not n.startswith("core.")]
    opt = torch.optim.AdamW(
        [{"params": core_params, "lr": lr_core}, {"params": other, "lr": lr_readout}],
        weight_decay=1e-4,
    )
    warmup = 5
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs - warmup, 1))
    rng = np.random.default_rng(seed)
    gids = np.asarray(fit_ids, np.int64)
    history = []
    t0 = time.time()
    n_params = model.n_params()
    assert n_params >= 300_000, n_params
    for ep in range(epochs):
        model.train()
        model.freeze_base(ep < freeze_base_epochs)
        order = rng.permutation(len(gids))
        ep_loss, steps = 0.0, 0
        for i0 in range(0, len(order), bs):
            bg = torch.from_numpy(gids[order[i0 : i0 + bs]]).to(device)
            xb = g16_dev[bg]
            feat = model.encode(xb)
            loss = xb.new_zeros(())
            wsum = 0.0
            for mouse, md in mouse_data_dev.items():
                rates = model.rates_all_sessions(feat, mouse)
                y = md["counts"][:, bg]
                rel = md["rel"]
                mw = float(mouse_w.get(mouse, 1.0))
                for si in range(rates.shape[0]):
                    loss = loss + mw * gain_invariant_poisson_nll(y[si], rates[si], reliability=rel)
                    wsum += mw
                for ro in model.readouts[mouse]:
                    loss = loss + rf_regularizer(ro.xy, ro.log_sig, scale=0.01)
            loss = loss / max(wsum, 1.0) + 1e-4 * model.core.stem_laplacian()
            if not bool(torch.isfinite(loss).item()):
                opt.zero_grad(set_to_none=True)
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.detach().item())
            steps += 1
        if ep >= warmup:
            sched.step()
        mean_loss = ep_loss / max(steps, 1)
        history.append(mean_loss)
        if ep % 5 == 0 or ep == epochs - 1:
            print(f"  [v4f] ep={ep} loss={mean_loss:.4f} wall={time.time()-t0:.0f}s", flush=True)
    return {
        "history": history,
        "wall_s": time.time() - t0,
        "loss_first": history[0],
        "loss_last": history[-1],
        "loss_decreased": history[-1] < history[0] - 1e-6,
        "n_params": n_params,
    }


def twin_ll(models, g16, root, bundle, rel, device, scale):
    qc = query_counts_for_bundle(root, bundle, window_counts)
    mice = ("mice1", "mice2")
    L = []
    for bi in range(len(bundle["msi"])):
        mi, si = int(bundle["msi"][bi, 0]), int(bundle["msi"][bi, 1])
        rates = predict_rates_bag(models, g16[bundle["unseen"]], mice[mi], si, device)
        L.append(gain_invariant_poisson_ll_np(qc[bi], rates, rel[mice[mi]]) * scale)
    return np.stack(L)


def block_ocf(bundle, L_block, truth_row):
    ch = decode_blocks(L_block[None], bundle["util"])[0]
    sc = score_choices_rendered(
        ch, truth_row, bundle["rendered"], bundle["pix"][bundle["unseen"]]
    )
    return float(sc.mean())


def select_betas(bundle, L79, L84):
    best = {}
    for m_i, mouse in enumerate(("mice1", "mice2")):
        blocks = [b for b in range(8) if int(bundle["msi"][b, 0]) == m_i]
        grid = BETA_M1 if mouse == "mice1" else BETA_M2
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
        best[mouse] = best_b
        print(f"[select] {mouse} β*={best_b}", flush=True)
    return best


def eval_fused(bundle, L79, L84, betas):
    mice = ("mice1", "mice2")
    Lf = np.stack(
        [fuse_additive(L79[b], L84[b], betas[mice[int(bundle["msi"][b, 0])]]) for b in range(8)]
    )
    ch = decode_blocks(Lf, bundle["util"])
    sc = score_choices_rendered(
        ch, bundle["truth"], bundle["rendered"], bundle["pix"][bundle["unseen"]]
    )
    base = score_choices_rendered(
        bundle["choice_exp79"], bundle["truth"], bundle["rendered"], bundle["pix"][bundle["unseen"]]
    )
    gate = paired_sample_bootstrap_z(sc.ravel(), base.ravel(), seed=84 + int(bundle["fold"]))
    return {
        "mean_ocf": float(sc.mean()),
        "delta_vs_exp79": float(sc.mean() - base.mean()),
        "paired_z": float(gate["z"]),
        "top1_bayes": float((ch == bundle["truth"]).mean() * 100),
        "betas": dict(betas),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    device = device_prefer()
    print(f"[v4f] device={device} mouse_w={MOUSE_W}", flush=True)

    v4 = json.loads((OUT / "REPORT_v4.json").read_text())
    v4_delta = float(v4["f0_gate"]["delta"])
    report = {
        "experiment": "exp84_v4f_mice2_weight",
        "ALLOW_KAGGLE_SUBMIT": False,
        "device": str(device),
        "cache": str(CACHE),
        "parent": "exp84_v4",
        "v4_baseline_delta": v4_delta,
        "mouse_loss_weight": MOUSE_W,
        "epochs": EPOCHS,
    }

    paths = load_paths()
    root = paths.official
    images = np.load(root / "train/pictures.npz")["images"]
    codes = np.load(RUNS / "exp56_render_transfer" / "mapping.npz")["code"]
    config = tuple(
        json.loads((RUNS / "exp79_font_raster" / "high_resolution" / "config.json").read_text())["config"]
    )
    groups = [s.unseen_targets for s in make_fold_splits(images, seed=0)] + sources(images)
    f0_ids, f4_ids, f5_ids = map(np.asarray, (groups[0], groups[4], groups[5]))
    train_ids = np.setdiff1d(np.arange(len(images)), np.unique(np.concatenate([f0_ids, f4_ids, f5_ids])))
    assert len(train_ids) == 1728
    hold_chunks = make_glyph_folds(train_ids, 5, seed=84)

    mouse_data = {}
    n_units, n_sess = {}, {"mice1": 4, "mice2": 4}
    for mouse in ("mice1", "mice2"):
        counts = load_mouse_counts(root, mouse)
        n_units[mouse] = counts[0].shape[1]
        mouse_data[mouse] = {"counts": counts, "rel": torch.ones(n_units[mouse])}

    g16 = np.load(CACHE_V4 / "g16_render.npy")
    g16_dev = torch.from_numpy(g16).to(device)
    mouse_dev = {
        m: {
            "counts": torch.from_numpy(np.stack(mouse_data[m]["counts"], 0)).to(device),
            "rel": mouse_data[m]["rel"].to(device),
        }
        for m in mouse_data
    }

    models, ft_stats = [], []
    for fi, hold in enumerate(hold_chunks):
        fit_ids = np.setdiff1d(train_ids, hold)
        out_p = CACHE / f"fold{fi}.pt"
        m = JointTwinV4(n_units, n_sess, n_windows=N_WINDOWS, width=48)
        if out_p.exists():
            print(f"[v4f] fold{fi} cache hit", flush=True)
            blob = torch.load(out_p, map_location="cpu", weights_only=False)
            m.load_state_dict(blob["state"])
            ft_stats.append(blob.get("stats", {"cached": True}))
        else:
            print(f"[v4f] fold{fi} train fit={len(fit_ids)}…", flush=True)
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
            stats = train_fold_weighted(
                m,
                g16_dev=g16_dev,
                mouse_data_dev=mouse_dev,
                fit_ids=fit_ids,
                device=device,
                mouse_w=MOUSE_W,
                seed=84 + fi,
            )
            assert stats["loss_decreased"], stats
            torch.save({"state": m.state_dict(), "stats": stats, "hold": hold}, out_p)
            ft_stats.append(stats)
            print(
                f"  fold{fi} {stats['loss_first']:.4f}→{stats['loss_last']:.4f} params={stats['n_params']}",
                flush=True,
            )
        models.append(m.cpu())
    report["train"] = ft_stats
    report["n_params"] = models[0].n_params()

    rel = {m: np.ones(n_units[m], np.float32) for m in n_units}
    f0 = load_or_build_gallery(
        0, root=root, runs=RUNS, cache_dir=V3C, images=images, codes=codes, config=config
    )
    L79 = f0["logits"]
    l79_std = float(np.mean([double_center(L79[b]).std() for b in range(8)]))

    print("[v4f] twin LL f0…", flush=True)
    Lpath = CACHE / "L84_f0.npy"
    if Lpath.exists():
        L84_raw = np.load(Lpath)
    else:
        L84_raw = twin_ll(models, g16, root, f0, rel, device, 1.0)
        np.save(Lpath, L84_raw)
    l84_std = float(np.mean([double_center(L84_raw[b]).std() for b in range(8)]))
    scale = l79_std / max(l84_std, 1e-6)
    L84 = L84_raw * scale
    report["f0_logit_scale"] = scale

    ch_stand = decode_blocks(np.stack([double_center(L84[b]) for b in range(8)]), f0["util"])
    m_bayes = {}
    for m_i, mouse in enumerate(("mice1", "mice2")):
        blocks = [b for b in range(8) if int(f0["msi"][b, 0]) == m_i]
        m_bayes[mouse] = float(np.mean([(ch_stand[b] == f0["truth"][b]).mean() for b in blocks]) * 100)
    report["standalone_bayes"] = {
        "all": float((ch_stand == f0["truth"]).mean() * 100),
        **m_bayes,
    }
    print(f"[v4f] stand bayes={report['standalone_bayes']}", flush=True)

    sel_path = CACHE / "select_betas.json"
    if sel_path.exists():
        betas = json.loads(sel_path.read_text())
    else:
        print("[v4f] select β…", flush=True)
        betas = select_betas(f0, L79, L84)
        sel_path.write_text(json.dumps(betas, indent=2))
    row = eval_fused(f0, L79, L84, betas)
    row.update({"arm": "v4f_fused", "task": "T1_f0"})
    print(f"[v4f] fused Δ={row['delta_vs_exp79']:+.3f} z={row['paired_z']:.2f}", flush=True)

    report["f0_table"] = [row]
    gate_ok = row["delta_vs_exp79"] >= v4_delta + 0.20 and row["paired_z"] >= 2.5
    report["f0_gate"] = {
        "pass": gate_ok,
        "delta": row["delta_vs_exp79"],
        "z": row["paired_z"],
        "v4_delta": v4_delta,
        "need": "Δ >= v4+0.20 & z>=2.5",
    }

    if not gate_ok:
        report["verdict"] = "KILL" if row["delta_vs_exp79"] <= v4_delta + 0.05 else "ITERATE"
        report["note"] = f"mice2×2 retrain Δ={row['delta_vs_exp79']:+.3f} vs v4 {v4_delta:+.3f}"
        report["next_lever"] = "mice2 separate core / higher rank readout; stop fusion tweaks"
        report["wall_s"] = time.time() - t0
        _write(report)
        print("[STOP]", report["verdict"], flush=True)
        return

    table = [row]
    for fold in (4, 5):
        print(f"[v4f] confirm f{fold}…", flush=True)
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
        L84f = twin_ll(models, g16, root, b, rel, device, scale)
        r = eval_fused(b, b["logits"], L84f, betas)
        r.update({"arm": "v4f_fused", "task": f"T1_f{fold}"})
        table.append(r)
        print(f"  f{fold} Δ={r['delta_vs_exp79']:+.3f}", flush=True)
    f4e = next(r for r in table if r["task"] == "T1_f4")
    f5e = next(r for r in table if r["task"] == "T1_f5")
    conf_ok = all(
        r["delta_vs_exp79"] >= 0.30 and r["paired_z"] >= 2.5 for r in (f4e, f5e)
    )
    report["table"] = table
    report["confirmation"] = {"pass": conf_ok, "f4": f4e, "f5": f5e}
    report["verdict"] = "GO_CANDIDATE" if conf_ok else "ITERATE"
    report["note"] = "mice2×2 cleared f0 vs v4" + (" + f4/f5" if conf_ok else "; confirm failed")
    report["next_lever"] = "2-fold CV vs CHAMPION" if conf_ok else "tune mice2 weight / rank"
    report["wall_s"] = time.time() - t0
    _write(report)
    print("[done]", report["verdict"], flush=True)


def _write(report):
    (OUT / "REPORT_v4f.json").write_text(json.dumps(report, indent=2, default=float))
    (CACHE / "REPORT_v4f.json").write_text(json.dumps(report, indent=2, default=float))
    lines = [
        "# EXP84_v4f — mice2 loss ×2 retrain",
        "",
        f"**Verdict: {report.get('verdict')}** · `ALLOW_KAGGLE_SUBMIT=False`",
        "",
        f"- v4 Δ = {report.get('v4_baseline_delta')}",
        f"- mouse_w = `{report.get('mouse_loss_weight')}`",
        f"- stand bayes: `{report.get('standalone_bayes')}`",
        f"- f0 gate: `{report.get('f0_gate')}`",
        "",
        "## f0",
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
    (OUT / "REPORT_v4f.md").write_text(md)
    (CACHE / "REPORT_v4f.md").write_text(md)


if __name__ == "__main__":
    main()
