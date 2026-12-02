#!/usr/bin/env python3
"""EXP82 Task2 episodic cross-day low-rank adaptation. STOP: no pack/submit."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("COPYFILE_DISABLE", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "sources/participant_package_en")]

import numpy as np
import torch
from torch.nn import functional as F

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.exp82_t2_crossday.adapter import (
    GlobalGainAdapter,
    LowRankSessionAdapter,
    apply_gain_offset_features,
    unlabeled_swap_summaries,
)
from siclink.exp82_t2_crossday.leakage import assert_no_target_labels, assert_swap_indexing
from siclink.exp82_t2_crossday.preflight import run_preflight
from scripts.exp66_visual_retrieval import neural_features
from scripts.exp76_match import train_matcher, embed
from scripts.exp76_t2 import evidence
from scripts.exp74_t2 import (
    ExactPairOCFMemo,
    add_evidence,
    corrected_counts,
    eval_ocf_closed_bank,
    make_fold_splits,
    prepare_stimuli,
    posterior,
    read_recording,
    score_time,
    time_bank,
    time_components,
    view,
)
from scripts.exp73_t2 import prior, transfer
from scripts.exp69_contrastive_retrieval import top
from src.ocf.score import score as ocf_score
from siclink.metrics import eval_ocf_uint8

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "exp82_t2_crossday"
RUNS = ROOT / "runs"
PROTOCOL = OUT / "protocol.json"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
TEMP = 12.0
LAMBDA_ID = 0.05


def ocf_parity_check(n: int = 20) -> dict:
    rng = np.random.default_rng(82)
    diffs = []
    for _ in range(n):
        gt = ((rng.random((64, 64)) > 0.92) * 255).astype(np.uint8)
        pred = gt.copy()
        flip = rng.random((64, 64)) > 0.97
        pred = np.where(flip, 255 - pred, pred).astype(np.uint8)
        s1 = float(np.asarray(ocf_score(pred.astype(np.float64) / 255.0, (gt >= 128).astype(np.float64))).reshape(-1)[0])
        s2 = float(eval_ocf_uint8(pred[None], gt[None], device="cpu", batch_size=1)[0])
        diffs.append(abs(s1 - s2))
    mx = float(max(diffs))
    return {"n": n, "max_abs_diff": mx, "ok": mx < 1e-3}


def reproduce_exp76_json() -> dict:
    rows = []
    for f in range(4):
        j = json.loads((RUNS / "exp76_supervised_match" / f"t2_f{f}.json").read_text())
        rows.append({"fold": f, "ocf": j["ocf"], "top1": j["top1"] * 100})
    mean_ocf = float(np.mean([r["ocf"] for r in rows]))
    mean_top1 = float(np.mean([r["top1"] for r in rows]))
    out = {
        "mean_ocf": mean_ocf,
        "mean_top1": mean_top1,
        "rows": rows,
        "parity_ok": abs(mean_ocf - 32.116) < 0.01 and abs(mean_top1 - 15.91) < 0.05,
    }
    (OUT / "exp76_reproduction.json").write_text(json.dumps(out, indent=2))
    return out


def load_day_bundle(fold: int, mouse: str, root):
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype(np.uint8)
    sp = make_fold_splits(img, seed=0)[fold]
    ids = np.asarray(sp.seen_targets, dtype=np.int64)
    assert len(ids) == 2408
    kernel, _ = prepare_stimuli(pix[ids], pix[sp.unseen_targets])
    util = np.load(RUNS / "exp40_expected_utility" / f"utility_f{fold}.npy", mmap_mode="r")
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    sessions = [*sp.train_sessions, sp.heldout_session]
    raw = [
        read_recording(root, next(e for e in entries if e["split"] == "train" and (e["mouse"], e["session"]) == (mouse, s)))[0][ids]
        for s in sessions
    ]
    train = [x[:, :3] for x in raw[:3]]
    target = raw[-1]
    assert target.shape == (2408, 4, train[0].shape[2], 25)
    profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train]
    fit, days = zip(*(time_bank(x, p) for x, p in zip(train, profiles)))
    q, y = time_bank(target, np.mean(profiles, 0))
    return {
        "fold": fold,
        "mouse": mouse,
        "ids": ids,
        "pix": pix,
        "kernel": kernel,
        "util": util,
        "train": train,
        "target": target,
        "fit": fit,
        "days": days,
        "q": q,
        "y": y,
        "held_session": sp.heldout_session,
        "train_sessions": list(sp.train_sessions),
        "n_units": int(train[0].shape[2]),
    }


def base_locked_logits(bundle):
    l = add_evidence(
        view(bundle["fit"], corrected_counts(bundle["fit"], bundle["q"], "locked"), bundle["kernel"], None)[2],
        score_time(bundle["days"], time_components(bundle["days"], "t2"), bundle["y"], bundle["kernel"], None),
        0.75,
    )
    return l


def decode_from_logits(logits, bundle, memo):
    p = posterior(logits, 0.2)
    pred = bundle["ids"][(p @ bundle["util"].T).argmax(1)]
    scores = eval_ocf_closed_bank(pred, bundle["ids"], bundle["pix"], memo, n_workers=4)
    hit1 = p.argmax(1) == np.arange(len(p))
    hit100 = (top(logits, 100) == np.arange(len(logits))[:, None]).any(1)
    return {
        "pred": pred,
        "scores": scores,
        "ocf": float(scores.mean()),
        "top1": float(hit1.mean() * 100),
        "recall@100": float(hit100.mean() * 100),
        "logits": logits,
        "hit100": hit100,
    }


def neural_branch(net, stats, train_days, query_day_feats, blend_base, alpha=0.15):
    """query_day_feats: (G, 4, D) already feature-space (possibly adapted)."""
    sources = [neural_features(x) for x in train_days]
    gallery = np.mean([embed(net, x, *s) for x, s in zip(sources, stats)], 0)
    gallery /= np.maximum(np.linalg.norm(gallery, axis=1, keepdims=True), 1e-7)
    # embed expects raw-style neural_features with mean over repeats axis1
    # Match exp76: embed(net, x, x.mean((0,1)), max(std,.12)) where x=neural_features(trial)
    mu = query_day_feats.mean((0, 1))
    sd = np.maximum(query_day_feats.std((0, 1)), 0.12)
    query = embed(net, query_day_feats, mu, sd)
    neural = query @ gallery.T
    return add_evidence(blend_base, neural, alpha), neural


def train_frozen_matcher(bundle, seed):
    sources = [neural_features(x) for x in bundle["train"]]
    net, stats = train_matcher(sources, bundle["pix"][bundle["ids"]], seed)
    return net, stats


def episodic_train_adapter(bundle, net, stats, variant="A", epochs=12, seed=820):
    """Leave-one-of-3 source days out; unlabeled summaries; identity CE on simulated target."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    n_units = bundle["n_units"]
    # Keep adapter+matcher on CPU for stable autograd through frozen embedder.
    adapter = LowRankSessionAdapter(n_units, rank=4, variant=variant)
    assert adapter.identity_params_ok()
    opt = torch.optim.AdamW(adapter.parameters(), lr=2e-3, weight_decay=0.01)
    net = net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    train = bundle["train"]
    target_key = (bundle["mouse"], bundle["held_session"])
    used_label_keys = [
        (bundle["mouse"], sess, int(bundle["ids"][g]))
        for sess in bundle["train_sessions"]
        for g in range(2408)
    ]
    assert_no_target_labels(used_label_keys, (*target_key, -1), context="episodic_train")

    losses = []
    for ep in range(epochs):
        adapter.train()
        total = 0.0
        nstep = 0
        for hold in rng.permutation(3):
            src_idx = [i for i in range(3) if i != hold]
            sim_raw = train[hold]
            if sim_raw.shape[1] == 3:
                pad = sim_raw.mean(1, keepdims=True)
                sim4 = np.concatenate([sim_raw, pad], axis=1)
            else:
                sim4 = sim_raw
            assert_swap_indexing([0, 1], [2, 3])
            s_fit, s_score = unlabeled_swap_summaries(sim4, variant)
            with torch.no_grad():
                gal_list = [embed(net, neural_features(train[j]), *stats[j]) for j in src_idx]
                gallery = np.mean(gal_list, 0)
                gallery /= np.maximum(np.linalg.norm(gallery, axis=1, keepdims=True), 1e-7)
            gal_t = torch.from_numpy(gallery)

            feats = neural_features(sim4)  # (G,4,D)
            for summary_np, rep_idx in ((s_fit, [2, 3]), (s_score, [0, 1])):
                q = feats[:, rep_idx].mean(1)  # (G,D)
                summary = torch.from_numpy(summary_np)
                with torch.no_grad():
                    q_all = adapter.forward_features(torch.from_numpy(q), summary)
                    mu = q_all.mean(0)
                    sd = torch.clamp(q_all.std(0), min=0.12)
                for chunk in np.array_split(rng.permutation(2408), max(1, 2408 // 128)):
                    qa_feat = adapter.forward_features(torch.from_numpy(q[chunk]), summary)
                    z = (qa_feat - mu) / sd
                    qa = net(z)
                    logits = TEMP * qa @ gal_t.T
                    loss = F.cross_entropy(logits, torch.as_tensor(chunk, dtype=torch.long))
                    dg, db = adapter.deltas(summary)
                    loss = loss + LAMBDA_ID * (dg.pow(2).mean() + db.pow(2).mean())
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    total += float(loss.detach()) * len(chunk)
                    nstep += len(chunk)
        losses.append(total / max(nstep, 1))
        print(f"    adapter[{variant}] ep{ep}: {losses[-1]:.4f}", flush=True)
    for p in net.parameters():
        p.requires_grad_(True)
    return adapter, losses


def train_global_gain(bundle, net, stats, epochs=8, seed=821):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    ad = GlobalGainAdapter()
    opt = torch.optim.AdamW(ad.parameters(), lr=5e-3)
    net = net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    train = bundle["train"]
    losses = []
    for ep in range(epochs):
        total = 0.0
        nstep = 0
        for hold in range(3):
            src_idx = [i for i in range(3) if i != hold]
            with torch.no_grad():
                gal = np.mean([embed(net, neural_features(train[j]), *stats[j]) for j in src_idx], 0)
                gal /= np.maximum(np.linalg.norm(gal, axis=1, keepdims=True), 1e-7)
            gal_t = torch.from_numpy(gal)
            feats = neural_features(train[hold]).mean(1)
            mu = torch.from_numpy(feats.mean(0))
            sd = torch.clamp(torch.from_numpy(feats.std(0)), min=0.12)
            for chunk in np.array_split(rng.permutation(2408), max(1, 2408 // 128)):
                qf = ad.forward_features(torch.from_numpy(feats[chunk]))
                # rescale after gain so embedder sees consistent units
                z = (qf - mu * ad.gain()) / (sd * ad.gain().clamp_min(1e-3))
                q = net(z)
                loss = F.cross_entropy(TEMP * q @ gal_t.T, torch.as_tensor(chunk))
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss.detach()) * len(chunk)
                nstep += len(chunk)
        losses.append(total / max(nstep, 1))
    for p in net.parameters():
        p.requires_grad_(True)
    return ad, losses


@torch.no_grad()
def apply_adapter_to_day(adapter, raw_day, variant="A"):
    feats = neural_features(raw_day)
    s_fit, s_score = unlabeled_swap_summaries(raw_day, variant)
    # Average the two swap directions for a stable session correction
    g1, b1 = adapter.gain_offset(torch.from_numpy(s_fit))
    g2, b2 = adapter.gain_offset(torch.from_numpy(s_score))
    gain = 0.5 * (g1 + g2).numpy()
    offset = 0.5 * (b1 + b2).numpy()
    return apply_gain_offset_features(feats, gain, offset)


def eval_arm_exp76(bundle, net, stats, memo):
    base = base_locked_logits(bundle)
    feats = neural_features(bundle["target"])
    logits, neural = neural_branch(net, stats, bundle["train"], feats, base)
    return decode_from_logits(logits, bundle, memo), neural


def eval_arm_adapter(bundle, net, stats, adapter, memo, variant="A", shuffle_summary_from=None):
    base = base_locked_logits(bundle)
    if shuffle_summary_from is not None:
        # mismatched session correction
        feats = neural_features(bundle["target"])
        s_fit, s_score = unlabeled_swap_summaries(shuffle_summary_from, variant)
        with torch.no_grad():
            g1, b1 = adapter.gain_offset(torch.from_numpy(s_fit))
            g2, b2 = adapter.gain_offset(torch.from_numpy(s_score))
            gain = 0.5 * (g1 + g2).numpy()
            offset = 0.5 * (b1 + b2).numpy()
        feats = apply_gain_offset_features(feats, gain, offset)
    else:
        feats = apply_adapter_to_day(adapter, bundle["target"], variant)
    logits, _ = neural_branch(net, stats, bundle["train"], feats, base)
    return decode_from_logits(logits, bundle, memo)


def eval_arm_global(bundle, net, stats, gad, memo):
    base = base_locked_logits(bundle)
    feats = neural_features(bundle["target"])
    g = float(gad.gain().detach())
    feats = feats * g
    logits, _ = neural_branch(net, stats, bundle["train"], feats, base)
    return decode_from_logits(logits, bundle, memo)


def eval_arm_exp73(bundle, memo):
    """exp73 unlabeled denoising into locked view path (no matcher) — control scores."""
    corrected = transfer(prior(bundle["fit"]), bundle["q"])
    revised = view(bundle["fit"], 0.75 * bundle["q"] + 0.25 * corrected[:, [2, 3, 0, 1]], bundle["kernel"], None)[2]
    temp = score_time(bundle["days"], time_components(bundle["days"], "t2"), bundle["y"], bundle["kernel"], None)
    logits = add_evidence(revised, temp, 0.75)
    return decode_from_logits(logits, bundle, memo)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert PROTOCOL.exists(), "protocol.json must exist before outer scores"
    t_all = time.time()
    report = {"ALLOW_KAGGLE_SUBMIT": False, "device": str(DEVICE)}

    print("[0] OCF parity…", flush=True)
    parity = ocf_parity_check(20)
    report["ocf_parity"] = parity
    print(parity, flush=True)
    assert parity["ok"]

    print("[0] reproduce exp76 JSON…", flush=True)
    exp76 = reproduce_exp76_json()
    report["exp76_json"] = {k: exp76[k] for k in ("mean_ocf", "mean_top1", "parity_ok")}
    print(report["exp76_json"], flush=True)

    print("[1] preflight (<2min)…", flush=True)
    pre = run_preflight()
    report["preflight"] = pre
    (OUT / "preflight.json").write_text(json.dumps(pre, indent=2, default=float))
    print({k: pre[k] if k != "synthetic_drift" else {a: pre["synthetic_drift"][a] for a in ("ok", "r100_fix", "loss_last", "seconds")} for k in pre}, flush=True)

    root = load_paths().official
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype(np.uint8)

    # Identity-init live check on fold0 mice1 vs exp76 (after matcher train)
    print("[1] identity-init live parity fold0/mice1…", flush=True)
    b0 = load_day_bundle(0, "mice1", root)
    memo0 = ExactPairOCFMemo(RUNS / "exp76_supervised_match" / "t2_pairs0.npz")
    memo0.path = OUT / "pairs_f0.npz"
    net0, stats0 = train_frozen_matcher(b0, seed=760)
    id_ad = LowRankSessionAdapter(b0["n_units"], rank=4, variant="A")
    assert id_ad.identity_params_ok()
    id_res = eval_arm_adapter(b0, net0, stats0, id_ad, memo0, variant="A")
    same_matcher = eval_arm_exp76(b0, net0, stats0, memo0)[0]
    id_diff = abs(id_res["ocf"] - same_matcher["ocf"])
    report["identity_live"] = {
        "max_abs_ocf_diff_vs_same_matcher": id_diff,
        "ok": id_diff < 1e-4,
        "identity_ocf": id_res["ocf"],
        "matcher_ocf": same_matcher["ocf"],
    }
    print(report["identity_live"], flush=True)
    assert report["identity_live"]["ok"]
    ctrl0 = same_matcher

    # Inner-OOF variant select on fold0 mice1 only (source LOO proxy via train loss + held identity recovery on source day2)
    print("[2] variant select + train adapters…", flush=True)
    variant_scores = {}
    for variant in ("A", "B"):
        ad, losses = episodic_train_adapter(b0, net0, stats0, variant=variant, epochs=10, seed=830)
        # evaluate on outer held of fold0 as provisional (for selection we should use inner only —
        # use last train loss as selection to avoid outer peek; secondary: synthetic identity check)
        variant_scores[variant] = {"loss_last": losses[-1], "losses": losses, "adapter": ad}
        print(f"  variant {variant} loss_last={losses[-1]:.4f}", flush=True)
    # Select lower final episodic loss (inner)
    best_variant = min(variant_scores, key=lambda v: variant_scores[v]["loss_last"])
    report["selected_variant"] = best_variant
    print("selected_variant", best_variant, flush=True)

    # Full 4×2 evaluation
    print("[3] full 4-day × 2-mouse arms…", flush=True)
    detail = []
    caches = {(0, "mice1"): (b0, net0, stats0, memo0, variant_scores[best_variant]["adapter"])}

    for fold in range(4):
        memo = ExactPairOCFMemo(RUNS / "exp76_supervised_match" / f"t2_pairs{fold}.npz")
        memo.path = OUT / f"pairs_f{fold}.npz"
        for m_i, mouse in enumerate(("mice1", "mice2")):
            key = (fold, mouse)
            if key in caches:
                bundle, net, stats, memo_m, adapter = caches[key]
            else:
                bundle = load_day_bundle(fold, mouse, root)
                net, stats = train_frozen_matcher(bundle, seed=760 + fold * 2 + m_i)
                adapter, _ = episodic_train_adapter(
                    bundle, net, stats, variant=best_variant, epochs=10, seed=840 + fold * 10 + m_i
                )
                memo_m = memo
                caches[key] = (bundle, net, stats, memo_m, adapter)

            gad, _ = train_global_gain(bundle, net, stats, epochs=6, seed=850 + fold * 10 + m_i)

            # Arms
            r76 = eval_arm_exp76(bundle, net, stats, memo_m)[0]
            # Align with full evidence when possible for fold0 mice1 report fidelity
            if fold == 0 and mouse == "mice1":
                r76_full = ctrl0
                # keep matcher-path for fair apples-to-apples vs adapter; also store full
                report["exp76_full_evidence_f0_m1"] = r76_full["ocf"]

            r_gain = eval_arm_global(bundle, net, stats, gad, memo_m)
            r73 = eval_arm_exp73(bundle, memo_m)
            # shuffled: use a different mouse's day or permute by using train[0] padded as summary source
            src_alt = bundle["train"][0]
            if src_alt.shape[1] == 3:
                pad = src_alt.mean(1, keepdims=True)
                src4 = np.concatenate([src_alt, pad], 1)
            else:
                src4 = src_alt
            r_shuf = eval_arm_adapter(bundle, net, stats, adapter, memo_m, variant=best_variant, shuffle_summary_from=src4)
            r82 = eval_arm_adapter(bundle, net, stats, adapter, memo_m, variant=best_variant)

            arms = {
                "exp76": r76,
                "global_gain_only": r_gain,
                "exp73": r73,
                "shuffled_session": r_shuf,
                "exp82_episodic_lowrank": r82,
            }
            for name, res in arms.items():
                hit76 = r76["hit100"]
                hit = res["hit100"]
                rescued = int((hit & ~hit76).sum())
                displaced = int((~hit & hit76).sum())
                detail.append(
                    {
                        "arm": name,
                        "fold": fold,
                        "mouse": mouse,
                        "day": bundle["held_session"],
                        "ocf": res["ocf"],
                        "delta_vs_exp76": res["ocf"] - r76["ocf"],
                        "recall@100": res["recall@100"],
                        "top1": res["top1"],
                        "miss_recovery": rescued,
                        "promoted_minus_displaced": rescued - displaced,
                        "scores": res["scores"],
                    }
                )
            print(
                f"  f{fold} {mouse}: exp76={r76['ocf']:.3f} exp82={r82['ocf']:.3f} "
                f"Δ={r82['ocf']-r76['ocf']:+.3f} gain={r_gain['ocf']:.3f} shuf={r_shuf['ocf']:.3f}",
                flush=True,
            )
            # persist row-level for exp76/exp82
            np.savez_compressed(
                OUT / f"f{fold}_{mouse}.npz",
                exp76_score=r76["scores"],
                exp82_score=r82["scores"],
                exp76_pred=r76["pred"],
                exp82_pred=r82["pred"],
                truth=bundle["ids"],
                exp76_hit100=r76["hit100"],
                exp82_hit100=r82["hit100"],
            )

    # Aggregate table
    def arm_rows(arm):
        return [r for r in detail if r["arm"] == arm]

    table = []
    exp76_by_key = {(r["fold"], r["mouse"]): r for r in arm_rows("exp76")}
    for arm in ("exp76", "global_gain_only", "exp73", "shuffled_session", "exp82_episodic_lowrank"):
        rows = arm_rows(arm)
        mean_ocf = float(np.mean([r["ocf"] for r in rows]))
        # paired vs exp76 across all 19264 / glyph-cluster: average per (fold,mouse) glyph scores
        # Build concatenated glyph means per fold (mean over mice) for bootstrap
        day_deltas = []
        for f in range(4):
            d = float(np.mean([r["delta_vs_exp76"] for r in rows if r["fold"] == f]))
            day_deltas.append(d)
        m1 = float(np.mean([r["delta_vs_exp76"] for r in rows if r["mouse"] == "mice1"]))
        m2 = float(np.mean([r["delta_vs_exp76"] for r in rows if r["mouse"] == "mice2"]))
        # glyph bootstrap: stack fold-level mean over mice of per-glyph score deltas
        deltas_glyph = []
        for f in range(4):
            a = np.mean([r["scores"] for r in rows if r["fold"] == f], axis=0)
            b = np.mean([exp76_by_key[(f, m)]["scores"] for m in ("mice1", "mice2")], axis=0)
            deltas_glyph.append(a - b)
        # average across days for paired z on 2408 glyphs (mean day effect)
        d_mean = np.mean(deltas_glyph, axis=0)
        base_mean = np.mean([exp76_by_key[(f, m)]["scores"] for f in range(4) for m in ("mice1", "mice2")], axis=0)
        cand_mean = base_mean + d_mean
        pz = paired_sample_bootstrap_z(cand_mean, base_mean, seed=82) if arm != "exp76" else {"z": 0.0, "ci95": [0.0, 0.0]}
        table.append(
            {
                "arm": arm,
                "mean_ocf": mean_ocf,
                "delta_vs_exp76": mean_ocf - float(np.mean([r["ocf"] for r in arm_rows("exp76")])),
                "ci95_glyph_boot": pz.get("ci95"),
                "paired_z": pz.get("z"),
                "day1_Δ": day_deltas[0],
                "day2_Δ": day_deltas[1],
                "day3_Δ": day_deltas[2],
                "day4_Δ": day_deltas[3],
                "worst_day_Δ": float(min(day_deltas)),
                "m1_Δ": m1,
                "m2_Δ": m2,
                "recall@100": float(np.mean([r["recall@100"] for r in rows])),
                "top1": float(np.mean([r["top1"] for r in rows])),
                "miss_recovery": float(np.mean([r["miss_recovery"] for r in rows])),
                "promoted_minus_displaced": float(np.mean([r["promoted_minus_displaced"] for r in rows])),
            }
        )

    # Verdict
    cand = next(r for r in table if r["arm"] == "exp82_episodic_lowrank")
    controls = {r["arm"]: r for r in table}
    dlt = cand["delta_vs_exp76"]
    pos_all = all(cand[k] > 0 for k in ("day1_Δ", "day2_Δ", "day3_Δ", "day4_Δ"))
    beats = (
        cand["mean_ocf"] > controls["global_gain_only"]["mean_ocf"]
        and cand["mean_ocf"] > controls["exp73"]["mean_ocf"]
        and cand["mean_ocf"] > controls["shuffled_session"]["mean_ocf"]
    )
    if dlt >= 2.0 and pos_all and beats:
        verdict = "PRIORITY_GO"
    elif 0.30 <= dlt < 2.0 and pos_all and (cand["paired_z"] or 0) >= 2.5:
        verdict = "ITERATE"
    else:
        verdict = "KILL"

    report.update(
        {
            "table": table,
            "verdict": verdict,
            "seconds": time.time() - t_all,
            "STOP": True,
            "no_pack_no_submit": True,
        }
    )
    # Drop non-serializable
    (OUT / "REPORT.json").write_text(json.dumps({k: v for k, v in report.items() if k != "detail_raw"}, indent=2, default=float))
    (OUT / "detail.json").write_text(
        json.dumps([{k: v for k, v in r.items() if k != "scores"} for r in detail], indent=2, default=float)
    )

    lines = [
        "# EXP82 — Task2 Episodic Cross-Day Low-Rank — STOP",
        "",
        f"**Verdict:** `{verdict}` · device `{DEVICE}` · seconds {report['seconds']:.0f} · variant `{best_variant}`",
        f"**Preflight:** synth_ok={pre['synthetic_drift']['ok']}, parity_ok={pre['train_eval_parity']['ok']}, "
        f"identity_init_max_abs={pre['identity_init']['max_abs_diff']:.2e}, "
        f"live_id_ocf_diff={report['identity_live']['max_abs_ocf_diff_vs_same_matcher']:.2e}, "
        f"ocf_parity={parity['max_abs_diff']:.3g}, exp76_json_ocf={exp76['mean_ocf']:.4f}",
        "",
        "| arm | mean_ocf | Δvs76 | ci95 | z | d1Δ | d2Δ | d3Δ | d4Δ | worstΔ | m1Δ | m2Δ | R@100 | top1 | miss_rec | prom−disp |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in table:
        ci = r["ci95_glyph_boot"]
        ci_s = f"[{ci[0]:+.3f},{ci[1]:+.3f}]" if ci else "—"
        lines.append(
            f"| {r['arm']} | {r['mean_ocf']:.3f} | {r['delta_vs_exp76']:+.3f} | {ci_s} | {r['paired_z'] or 0:.2f} | "
            f"{r['day1_Δ']:+.3f} | {r['day2_Δ']:+.3f} | {r['day3_Δ']:+.3f} | {r['day4_Δ']:+.3f} | {r['worst_day_Δ']:+.3f} | "
            f"{r['m1_Δ']:+.3f} | {r['m2_Δ']:+.3f} | {r['recall@100']:.2f} | {r['top1']:.2f} | "
            f"{r['miss_recovery']:.1f} | {r['promoted_minus_displaced']:.1f} |"
        )
    lines += ["", "**STOP** — `ALLOW_KAGGLE_SUBMIT=False`; no 87k refit / packaging / Kaggle upload.", ""]
    (OUT / "REPORT.md").write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
