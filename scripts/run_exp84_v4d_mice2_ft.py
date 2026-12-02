#!/usr/bin/env python3
"""EXP84_v4d: mice2-only fine-tune of v4 fold bag (core+mice1 frozen).

Writes REPORT_v4d.{json,md}. Cache .cache_tmp/exp84_v4d. ALLOW_KAGGLE_SUBMIT=False.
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
from siclink.exp84_forward_v1_twin.v4_data import N_WINDOWS, window_counts
from siclink.exp84_forward_v1_twin.v4_loss import gain_invariant_poisson_ll_np, gain_invariant_poisson_nll, rf_regularizer
from siclink.exp84_forward_v1_twin.v4_model import JointTwinV4
from siclink.exp84_forward_v1_twin.v4_train import empiric_base_rates, make_glyph_folds, predict_rates_bag

assert ALLOW_KAGGLE_SUBMIT is False

REPO = find_repo_root()
OUT = REPO / "runs" / "exp84_forward_v1_twin"
CACHE_V4 = REPO / ".cache_tmp" / "exp84_v4"
CACHE = REPO / ".cache_tmp" / "exp84_v4d"
RUNS = REPO / "runs"
V3C = REPO / ".cache_tmp" / "exp84_v3"

EARLY_W = torch.tensor([2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32)
assert EARLY_W.numel() == N_WINDOWS
BETA_M1 = [0.0, 0.35, 0.50, 0.75, 1.0]
BETA_M2 = [0.0, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.35]
EPOCHS_FT = 20
LR_M2 = 3e-3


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
        out.append(window_counts(raw.mean(1)))  # G,U,W
    return out


def freeze_except_mice2(model: JointTwinV4):
    for p in model.parameters():
        p.requires_grad_(False)
    for ro in model.readouts["mice2"]:
        for p in ro.parameters():
            p.requires_grad_(True)
    model.log_mu_base["mice2"].requires_grad_(True)


def finetune_mice2(
    model: JointTwinV4,
    *,
    g16_dev: torch.Tensor,
    mouse_dev: dict,
    fit_ids: np.ndarray,
    device: torch.device,
    epochs: int = EPOCHS_FT,
    bs: int = 32,
    lr: float = LR_M2,
    seed: int = 84,
    win_w: torch.Tensor | None = EARLY_W,
) -> dict:
    freeze_except_mice2(model)
    model = model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    assert n_train > 0
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    rng = np.random.default_rng(seed)
    gids = np.asarray(fit_ids, np.int64)
    history = []
    ww = None if win_w is None else win_w.to(device).view(1, 1, -1)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        # keep mice2 base unfrozen entire FT
        model.log_mu_base["mice2"].requires_grad_(True)
        order = rng.permutation(len(gids))
        ep_loss, steps = 0.0, 0
        for i0 in range(0, len(order), bs):
            bg = torch.from_numpy(gids[order[i0 : i0 + bs]]).to(device)
            xb = g16_dev[bg]
            feat = model.encode(xb)  # core frozen; grads flow into mice2 readout
            rates = model.rates_all_sessions(feat, "mice2")  # S,B,U,W
            y = mouse_dev["mice2"]["counts"][:, bg]
            rel = mouse_dev["mice2"]["rel"]
            loss = xb.new_zeros(())
            for si in range(rates.shape[0]):
                ys, rs = y[si], rates[si]
                if ww is not None:
                    ys = ys * ww
                    rs = rs * ww
                loss = loss + gain_invariant_poisson_nll(ys, rs, reliability=rel)
            for ro in model.readouts["mice2"]:
                loss = loss + rf_regularizer(ro.xy, ro.log_sig, scale=0.01)
            loss = loss / rates.shape[0]
            if not bool(torch.isfinite(loss).item()):
                opt.zero_grad(set_to_none=True)
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            ep_loss += float(loss.detach().item())
            steps += 1
        sched.step()
        mean_loss = ep_loss / max(steps, 1)
        history.append(mean_loss)
        if ep % 5 == 0 or ep == epochs - 1:
            print(
                f"  [m2ft] ep={ep} loss={mean_loss:.4f} n_train={n_train} wall={time.time()-t0:.0f}s",
                flush=True,
            )
    return {
        "history": history,
        "wall_s": time.time() - t0,
        "loss_first": history[0],
        "loss_last": history[-1],
        "n_train_params": n_train,
        "loss_decreased": history[-1] < history[0] - 1e-6,
    }


def twin_ll(models, g16, root, bundle, rel, device, scale: float) -> np.ndarray:
    qc = query_counts_for_bundle(root, bundle, window_counts)
    mice = ("mice1", "mice2")
    L = []
    for bi in range(len(bundle["msi"])):
        mi, si = int(bundle["msi"][bi, 0]), int(bundle["msi"][bi, 1])
        rates = predict_rates_bag(models, g16[bundle["unseen"]], mice[mi], si, device)
        r = rel[mice[mi]]
        L.append(gain_invariant_poisson_ll_np(qc[bi], rates, r) * scale)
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
        "top1_argmax": float((Lf.argmax(-1) == bundle["truth"]).mean() * 100),
        "betas": dict(betas),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    device = device_prefer()
    print(f"[v4d] device={device}", flush=True)

    v4 = json.loads((OUT / "REPORT_v4.json").read_text())
    twin_scale = float(v4.get("f0_logit_scale", 15.677))
    v4_delta = float(v4["f0_gate"]["delta"])

    report = {
        "experiment": "exp84_v4d_mice2_ft",
        "ALLOW_KAGGLE_SUBMIT": False,
        "device": str(device),
        "cache": str(CACHE),
        "parent": "exp84_v4",
        "v4_baseline_delta": v4_delta,
        "twin_logit_scale": twin_scale,
        "epochs_ft": EPOCHS_FT,
        "lr_m2": LR_M2,
        "early_w": EARLY_W.tolist(),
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
        mouse_data[mouse] = {
            "counts": counts,
            "rel": torch.ones(n_units[mouse]),
        }

    g16 = np.load(CACHE_V4 / "g16_render.npy")
    g16_dev = torch.from_numpy(g16).to(device)
    mouse_dev = {}
    for mouse in mouse_data:
        mouse_dev[mouse] = {
            "counts": torch.from_numpy(np.stack(mouse_data[mouse]["counts"], 0)).to(device),
            "rel": mouse_data[mouse]["rel"].to(device),
        }

    # Fine-tune each fold
    models = []
    ft_stats = []
    for fi, hold in enumerate(hold_chunks):
        fit_ids = np.setdiff1d(train_ids, hold)
        out_p = CACHE / f"fold{fi}_m2ft.pt"
        m = JointTwinV4(n_units, n_sess, n_windows=N_WINDOWS, width=48)
        blob = torch.load(CACHE_V4 / f"fold{fi}.pt", map_location="cpu", weights_only=False)
        m.load_state_dict(blob["state"])
        if out_p.exists():
            print(f"[v4d] fold{fi} FT cache hit", flush=True)
            ft_blob = torch.load(out_p, map_location="cpu", weights_only=False)
            m.load_state_dict(ft_blob["state"])
            ft_stats.append(ft_blob.get("stats", {"cached": True}))
        else:
            print(f"[v4d] fold{fi} mice2 FT fit={len(fit_ids)}…", flush=True)
            stats = finetune_mice2(
                m,
                g16_dev=g16_dev,
                mouse_dev=mouse_dev,
                fit_ids=fit_ids,
                device=device,
                seed=840 + fi,
            )
            torch.save({"state": m.state_dict(), "stats": stats, "hold": hold}, out_p)
            ft_stats.append(stats)
            print(
                f"  fold{fi} loss {stats['loss_first']:.4f}→{stats['loss_last']:.4f} "
                f"↓={stats['loss_decreased']}",
                flush=True,
            )
        models.append(m.cpu())
    report["ft_stats"] = ft_stats
    for i, s in enumerate(ft_stats):
        if s.get("cached"):
            continue
        print(
            f"[v4d] fold{i} loss_decreased={s.get('loss_decreased')} "
            f"{s.get('loss_first')}→{s.get('loss_last')}",
            flush=True,
        )

    rel = {m: np.ones(n_units[m], np.float32) for m in n_units}

    f0 = load_or_build_gallery(
        0, root=root, runs=RUNS, cache_dir=V3C, images=images, codes=codes, config=config
    )
    L79 = f0["logits"]

    print("[v4d] twin LL f0 (m2ft bag)…", flush=True)
    Lpath = CACHE / "L84_f0_m2ft.npy"
    if Lpath.exists():
        L84 = np.load(Lpath)
        print("[v4d] L84 cache hit", flush=True)
    else:
        L84 = twin_ll(models, g16, root, f0, rel, device, twin_scale)
        np.save(Lpath, L84)

    # standalone bayes
    ch_stand = decode_blocks(np.stack([double_center(L84[b]) for b in range(8)]), f0["util"])
    stand_bayes = float((ch_stand == f0["truth"]).mean() * 100)
    # per-mouse bayes
    m_bayes = {}
    for m_i, mouse in enumerate(("mice1", "mice2")):
        blocks = [b for b in range(8) if int(f0["msi"][b, 0]) == m_i]
        hits = [(ch_stand[b] == f0["truth"][b]).mean() for b in blocks]
        m_bayes[mouse] = float(np.mean(hits) * 100)
    report["standalone_bayes"] = {"all": stand_bayes, **m_bayes}
    print(f"[v4d] stand bayes={stand_bayes:.1f}% m1={m_bayes['mice1']:.1f} m2={m_bayes['mice2']:.1f}", flush=True)

    sel_path = CACHE / "select_betas.json"
    if sel_path.exists():
        betas = json.loads(sel_path.read_text())
        print("[v4d] reuse betas", betas, flush=True)
    else:
        print("[v4d] select β…", flush=True)
        betas = select_betas(f0, L79, L84)
        sel_path.write_text(json.dumps(betas, indent=2))

    row = eval_fused(f0, L79, L84, betas)
    row["arm"] = "m2ft_fused"
    row["task"] = "T1_f0"
    print(
        f"[v4d] fused OCF={row['mean_ocf']:.3f} Δ={row['delta_vs_exp79']:+.3f} z={row['paired_z']:.2f}",
        flush=True,
    )

    # also score v4 β* for apples-to-apples
    v4b = {"mice1": 1.0, "mice2": 0.1}
    row_v4b = eval_fused(f0, L79, L84, v4b)
    row_v4b["arm"] = "m2ft_v4betas"
    row_v4b["task"] = "T1_f0"
    print(
        f"[v4d] v4β OCF={row_v4b['mean_ocf']:.3f} Δ={row_v4b['delta_vs_exp79']:+.3f}",
        flush=True,
    )

    best = row if row["delta_vs_exp79"] >= row_v4b["delta_vs_exp79"] else row_v4b
    report["f0_table"] = [row, row_v4b]
    report["best"] = best
    gate_ok = best["delta_vs_exp79"] >= v4_delta + 0.20 and best["paired_z"] >= 2.5
    report["f0_gate"] = {
        "pass": gate_ok,
        "best_delta": best["delta_vs_exp79"],
        "v4_delta": v4_delta,
        "need": "Δ >= v4+0.20 & z>=2.5",
    }

    if not gate_ok:
        report["verdict"] = "KILL" if best["delta_vs_exp79"] <= v4_delta + 0.05 else "ITERATE"
        report["note"] = (
            f"mice2 FT bag best Δ={best['delta_vs_exp79']:+.3f} vs v4 {v4_delta:+.3f}; "
            f"stand m2 bayes={m_bayes['mice2']:.1f}%"
        )
        report["next_lever"] = (
            "Hungarian-assign KRR residual orth; or widen mice2 readout rank; "
            "or joint retrain with mice2 loss weight×2 from scratch fold0"
        )
        report["wall_s"] = time.time() - t0
        _write(report)
        print("[STOP]", report["verdict"], flush=True)
        return

    # f4/f5 confirm
    table = list(report["f0_table"])
    use_betas = best["betas"]
    for fold in (4, 5):
        print(f"[v4d] confirm f{fold}…", flush=True)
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
        L84f = twin_ll(models, g16, root, b, rel, device, twin_scale)
        r = eval_fused(b, b["logits"], L84f, use_betas)
        r["arm"] = "m2ft_fused"
        r["task"] = f"T1_f{fold}"
        table.append(r)
        print(f"  f{fold} Δ={r['delta_vs_exp79']:+.3f} z={r['paired_z']:.2f}", flush=True)

    f4e = next(r for r in table if r["task"] == "T1_f4")
    f5e = next(r for r in table if r["task"] == "T1_f5")
    conf_ok = (
        f4e["delta_vs_exp79"] >= 0.30
        and f5e["delta_vs_exp79"] >= 0.30
        and f4e["paired_z"] >= 2.5
        and f5e["paired_z"] >= 2.5
    )
    report["table"] = table
    report["confirmation"] = {"pass": conf_ok, "f4": f4e, "f5": f5e}
    report["verdict"] = "GO_CANDIDATE" if conf_ok else "ITERATE"
    report["note"] = "mice2 FT cleared f0 vs v4" + (" and f4/f5" if conf_ok else " but confirm failed")
    report["next_lever"] = "2-fold CV vs CHAMPION" if conf_ok else "adjust FT lr/epochs; mice2 rank"
    report["wall_s"] = time.time() - t0
    _write(report)
    print("[done]", report["verdict"], flush=True)


def _write(report: dict):
    (OUT / "REPORT_v4d.json").write_text(json.dumps(report, indent=2, default=float))
    (CACHE / "REPORT_v4d.json").write_text(json.dumps(report, indent=2, default=float))
    lines = [
        "# EXP84_v4d — mice2-only fine-tune",
        "",
        f"**Verdict: {report.get('verdict')}** · `ALLOW_KAGGLE_SUBMIT=False`",
        "",
        f"- v4 baseline Δ = {report.get('v4_baseline_delta')}",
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
    (OUT / "REPORT_v4d.md").write_text(md)
    (CACHE / "REPORT_v4d.md").write_text(md)


if __name__ == "__main__":
    main()
