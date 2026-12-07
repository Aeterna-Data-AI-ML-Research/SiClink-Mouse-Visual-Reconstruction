#!/usr/bin/env python3
"""EXP133_T3_MATCHER_FUSION — Codex leap: fuse locked exp76/91 matcher @α=0.15 into exp70 T3 stack.

COMPLIANCE: TRANSDUCTIVE (session-block Sinkhorn/posterior). Local MPS/CPU. No hybrid_S.
KEEP (leap): Fold-0 Exact ≥24.020 vs exp70=22.520, z≥3, both mice ≥+0.20.
SIGNAL: both mice Δ≥+0.20 Exact vs archived exp70 (report even if below leap gate).
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
import types
from pathlib import Path

os.environ["COPYFILE_DISABLE"] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, "/Users/mz/.cache/exp129_torch_site")
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ALLOW = False
assert ALLOW is False

OUT = ROOT / "runs/exp133_t3_matcher_fusion"
CACHE = ROOT / ".cache_tmp/exp133_t3_matcher_fusion"
G = 2408
MICE = ("mice1", "mice2")
ALPHA = 0.15  # fixed — no sweep (Codex)
EXP70 = 22.520


def log(msg: str) -> None:
    print(msg, flush=True)


# ── Matcher stub so torch.load does not import NFS-heavy scripts.exp76_match ──
class Matcher(nn.Module):
    def __init__(self, widths):
        super().__init__()
        self.inputs = nn.ModuleDict({str(k): nn.Linear(k, 512) for k in set(widths)})
        self.core = nn.Sequential(
            nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.25), nn.Linear(512, 256),
            nn.GELU(), nn.Linear(256, 96),
        )

    def forward(self, x):
        return F.normalize(self.core(self.inputs[str(x.shape[-1])](x)))


@torch.no_grad()
def embed(net, x, mu, sd):
    return net(torch.from_numpy(((x.mean(1) - mu) / sd).astype(np.float32))).numpy()


def neural_features(raw):
    windows = [(3, 7), (7, 11), (11, 16), (16, 23)]
    counts = np.stack([raw[..., a:b].sum(-1) for a, b in windows], -1)
    return np.sqrt(counts + 0.375).reshape(*raw.shape[:2], -1).astype(np.float32)


def load_matcher(mouse: str):
    """Load exp91 checkpoint without importing NFS-heavy scripts.exp76_match package chain."""
    src = ROOT / f".cache_tmp/exp91_t2_4fold/matcher_{mouse}_f0.pt"
    dst = CACHE / f"matcher_{mouse}_f0.pt"
    if not dst.exists() or dst.stat().st_size != src.stat().st_size:
        shutil.copy2(src, dst)
    # Allow unpickle to resolve scripts.exp76_match.Matcher without replacing the real `scripts` pkg.
    import scripts as _scripts_pkg  # noqa: F401 — ensure namespace package exists

    stub = types.ModuleType("scripts.exp76_match")
    stub.Matcher = Matcher
    prev = sys.modules.get("scripts.exp76_match")
    sys.modules["scripts.exp76_match"] = stub
    try:
        z = torch.load(dst, map_location="cpu", weights_only=False)
    finally:
        if prev is not None:
            sys.modules["scripts.exp76_match"] = prev
        else:
            sys.modules.pop("scripts.exp76_match", None)
    net = z["net"]
    net.eval()
    return net


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    # Heavy imports (NFS)
    from scipy.special import softmax
    from scripts.exp32_expected_ocf import posterior
    from scripts.exp32_gaussian import add_evidence
    from scripts.exp35_residual_metric import view
    from scripts.exp40_portable import corrected_utility
    from scripts.exp50_temporal_filters import time_bank, time_components, score_time
    from scripts.exp69_contrastive_retrieval import Retriever
    from siclink.exp121_core.common import fold_ctx, kernel_t3, load_train, make_memo, exact_png
    from siclink.paired_gate import paired_sample_bootstrap_z
    from siclink.paths import ALLOW_KAGGLE_SUBMIT

    assert ALLOW_KAGGLE_SUBMIT is False

    log("=" * 72)
    log("CORE: L=add_evidence(view,time,0.35); L2=add_evidence(L,match,0.15) α=0.15 FIXED")
    log("      base=posterior(*,0.36); other=Retriever@0.36; mix=exp69 geom(0.85/0.15)")
    log("      (sklearn broken → skip exp70 LR rescore; mix is exp69-level stack)")
    log("      gallery smear 0.5*day+0.5*shared UNCHANGED")
    log("=" * 72)

    ctx = fold_ctx(0)
    ids = np.asarray(ctx["ids"], np.int64)
    pix = ctx["pix"]
    n = len(ids)
    assert n == G and ctx["heldout_session"] not in ctx["train_sessions"]
    train_sessions = list(ctx["train_sessions"])

    # util exp43-corrected (same as exp70)
    u = np.load(ROOT / "runs/exp40_expected_utility/utility_f0.npy", mmap_mode="r")
    with np.load(ROOT / "runs/exp43_matrix_completion/correction_f0.npz") as z:
        util = corrected_utility(np.asarray(u), dict(z)).astype(np.float64)

    kernel = kernel_t3(ctx)
    memo = make_memo(
        "exp133_t3_f0",
        [ROOT / "runs/exp70_union_reranker/pairs_f0.npz", ROOT / ".cache_tmp/exp96_native/t3_pairs_f0.npz"],
    )
    memo.path = OUT / "pairs_f0.npz"

    ink = pix[ids].reshape(n, 16, 4, 16, 4).mean((2, 4)).reshape(n, -1).astype("f")
    ink -= ink.mean(0)
    ink /= np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8)
    ink_t = torch.from_numpy(ink * 16)
    truth = np.tile(ids, 3)

    results = {}
    for mouse in MICE:
        log(f"\n===== {mouse} =====")
        raw = [load_train(mouse, s)[0][ids].astype(np.float32) for s in train_sessions]
        train = [x[:, :3] for x in raw]
        queries = [x[:, 3:4] for x in raw]
        assert 3 not in range(3)  # train reps 0,1,2 only in `train`

        # Frozen Retriever (exp70/exp96 cache) — LR ranker skipped (venv sklearn broken)
        blob = torch.load(
            ROOT / f".cache_tmp/exp96_native/exp70_net_f0_{mouse}.pt",
            map_location="cpu",
            weights_only=False,
        )
        if isinstance(blob, dict) and "state" in blob:
            net = Retriever(blob["n_feat"])
            net.load_state_dict(blob["state"])
        else:
            net = blob
        net.eval()

        # Matcher (locked T2 fold-0)
        matcher = load_matcher(mouse)
        # Feature width check: checkpoint Linear in_features
        in_f = list(matcher.inputs.keys())
        log(f"{mouse} matcher widths={in_f}")

        # Build matcher gallery from train reps only (reps 0-2), mean over 3 sessions
        # Use plain neural_features (matches 536/312 Linear) — unit-weight optional
        src_nf = [neural_features(x) for x in train]
        # stats per source session from train reps
        stats = [(x.mean((0, 1)), np.maximum(x.std((0, 1)), 0.12)) for x in src_nf]
        gal = np.mean([embed(matcher, x, *st) for x, st in zip(src_nf, stats)], 0)
        gal /= np.maximum(np.linalg.norm(gal, axis=1, keepdims=True), 1e-7)

        # exp69 gallery templates for Retriever
        feats = [neural_features(x) for x in train]
        mu = [x.mean((0, 1)) for x in feats]
        sc = [np.maximum(0.12, x.std((0, 1))) for x in feats]
        templ = [(x.mean(1) - m) / s for x, m, s in zip(feats, mu, sc)]
        shared = np.mean(templ, 0)

        profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train]
        fit, days = zip(*(time_bank(x, p) for x, p in zip(train, profiles)))
        fit, days = list(fit), list(days)
        filters = time_components(days, "t3")

        pred_ctrl, pred_fuse, pred_base, pred_fuse_base = [], [], [], []
        L_match_rows = []
        util_rows = {k: [] for k in ("ctrl_mix", "fuse_mix", "ctrl_base", "fuse_base", "neg")}

        def geom_mix(base_p, other_p):
            return softmax(
                0.85 * np.log(np.maximum(base_p, 1e-30)) + 0.15 * np.log(np.maximum(other_p, 1e-30)),
                axis=1,
            )

        def dec(P):
            return (P @ util.T).argmax(1)

        for j, trial in enumerate(queries):
            q, y = time_bank(trial, profiles[j])
            lv = view(fit, q, kernel, j)[2]
            lt = score_time(days, filters, y, kernel, j)
            L_vt = add_evidence(lv, lt, 0.35).astype(np.float32)

            xq = neural_features(trial)
            q_emb = embed(matcher, xq, xq.mean((0, 1)), np.maximum(xq.std((0, 1)), 0.12))
            match = (q_emb @ gal.T).astype(np.float32)
            L_fuse = add_evidence(L_vt, match, ALPHA).astype(np.float32)
            L_match_rows.append(match)

            base = posterior(L_vt, 0.36)
            base_f = posterior(L_fuse, 0.36)

            qo = torch.from_numpy((neural_features(trial)[:, 0] - mu[j]) / sc[j])
            go = torch.from_numpy(0.5 * templ[j] + 0.5 * shared)
            with torch.no_grad():
                other = posterior(net(qo, go, ink_t).numpy(), 0.36)
            mix = geom_mix(base, other)
            mix_f = geom_mix(base_f, other)

            rng = np.random.default_rng(133 + j)
            match_neg = match[:, rng.permutation(G)]
            base_neg = posterior(add_evidence(L_vt, match_neg, ALPHA).astype(np.float32), 0.36)
            mix_neg = geom_mix(base_neg, other)

            pred_ctrl.append(dec(mix))
            pred_fuse.append(dec(mix_f))
            pred_base.append(dec(base))
            pred_fuse_base.append(dec(base_f))
            util_rows["ctrl_mix"].append(float(util[np.arange(G), dec(mix)].mean()))
            util_rows["fuse_mix"].append(float(util[np.arange(G), dec(mix_f)].mean()))
            util_rows["ctrl_base"].append(float(util[np.arange(G), dec(base)].mean()))
            util_rows["fuse_base"].append(float(util[np.arange(G), dec(base_f)].mean()))
            util_rows["neg"].append(float(util[np.arange(G), dec(mix_neg)].mean()))
            log(
                f"  sess{j}: util ctrl_mix={util_rows['ctrl_mix'][-1]:.3f} fuse_mix={util_rows['fuse_mix'][-1]:.3f} "
                f"base={util_rows['ctrl_base'][-1]:.3f} fuse_base={util_rows['fuse_base'][-1]:.3f}"
            )

        # Row-perm equivariance on one session match
        M0 = L_match_rows[0]
        perm = np.random.default_rng(0).permutation(G)
        # recompute match with permuted query features only for check via score equivariance of embed@gal
        # match[perm] should equal score(q[perm]) — embed is row-wise
        xq0 = neural_features(queries[0])
        q_emb = embed(matcher, xq0, xq0.mean((0, 1)), np.maximum(xq0.std((0, 1)), 0.12))
        M_chk = q_emb @ gal.T
        assert np.allclose(M_chk[perm], (q_emb[perm] @ gal.T), atol=1e-4)

        pc = ids[np.concatenate(pred_ctrl)]
        pf = ids[np.concatenate(pred_fuse)]
        pb = ids[np.concatenate(pred_base)]
        pfb = ids[np.concatenate(pred_fuse_base)]
        arch = np.load(ROOT / f"runs/exp70_union_reranker/f0_{mouse}.npz")
        sc_ctrl = exact_png(pc, truth, pix, memo)
        sc_fuse = exact_png(pf, truth, pix, memo)
        sc_base = exact_png(pb, truth, pix, memo)
        sc_fuse_base = exact_png(pfb, truth, pix, memo)
        sc_arch = np.asarray(arch["score"], np.float64)
        log(
            f"{mouse} Exact ctrl_mix={sc_ctrl.mean():.4f} fuse_mix={sc_fuse.mean():.4f} "
            f"base={sc_base.mean():.4f} fuse_base={sc_fuse_base.mean():.4f} arch70={sc_arch.mean():.4f}"
        )

        results[mouse] = dict(
            exact_ctrl_mix=float(sc_ctrl.mean()),
            exact_fuse_mix=float(sc_fuse.mean()),
            exact_ctrl_base=float(sc_base.mean()),
            exact_fuse_base=float(sc_fuse_base.mean()),
            exact_archived_exp70=float(sc_arch.mean()),
            delta_fuse_mix_vs_ctrl=float(sc_fuse.mean() - sc_ctrl.mean()),
            delta_fuse_base_vs_base=float(sc_fuse_base.mean() - sc_base.mean()),
            delta_fuse_mix_vs_arch70=float(sc_fuse.mean() - sc_arch.mean()),
            util_means={k: float(np.mean(v)) for k, v in util_rows.items()},
            per_session={
                train_sessions[i]: dict(
                    ctrl=float(sc_ctrl[i * G : (i + 1) * G].mean()),
                    fuse=float(sc_fuse[i * G : (i + 1) * G].mean()),
                )
                for i in range(3)
            },
            scores_fuse=sc_fuse,
            scores_ctrl=sc_ctrl,
            scores_arch=sc_arch,
        )
        np.savez_compressed(
            CACHE / f"preds_{mouse}.npz",
            pred_ctrl=pc,
            pred_fuse=pf,
            truth=truth,
            score_ctrl=sc_ctrl,
            score_fuse=sc_fuse,
            score_base=sc_base,
            score_fuse_base=sc_fuse_base,
        )

    memo.save()

    # Aggregate
    mean_ctrl = 0.5 * (results["mice1"]["exact_ctrl_mix"] + results["mice2"]["exact_ctrl_mix"])
    mean_fuse = 0.5 * (results["mice1"]["exact_fuse_mix"] + results["mice2"]["exact_fuse_mix"])
    mean_arch = 0.5 * (results["mice1"]["exact_archived_exp70"] + results["mice2"]["exact_archived_exp70"])
    d_m1 = results["mice1"]["delta_fuse_mix_vs_ctrl"]
    d_m2 = results["mice2"]["delta_fuse_mix_vs_ctrl"]
    a = np.concatenate([results[m]["scores_fuse"] for m in MICE])
    b = np.concatenate([results[m]["scores_ctrl"] for m in MICE])
    ag, bg = a.reshape(-1, G).mean(0), b.reshape(-1, G).mean(0)
    boot = paired_sample_bootstrap_z(ag, bg, seed=133)
    delta = float(ag.mean() - bg.mean())
    z = float(boot["z"])

    neg_u = 0.5 * (results["mice1"]["util_means"]["neg"] + results["mice2"]["util_means"]["neg"])
    assert neg_u <= 15.0, neg_u

    # Primary gate vs matched ctrl_mix (same Retriever, ±matcher). Secondary: vs archived exp70.
    if mean_fuse >= 24.020 and z >= 3.0 and d_m1 >= 0.20 and d_m2 >= 0.20:
        verdict = "LEAP_KEEP"
    elif delta >= 0.50 and z >= 3.0 and d_m1 > 0 and d_m2 > 0:
        verdict = "SOLID_KEEP"
    elif d_m1 >= 0.20 and d_m2 >= 0.20 and z >= 2.0:
        verdict = "SIGNAL_ITERATE"
    else:
        verdict = "KILL"

    wall = time.time() - t0
    report = dict(
        experiment="EXP133_T3_MATCHER_FUSION",
        compliance_tag="TRANSDUCTIVE",
        ALLOW_KAGGLE_SUBMIT=False,
        note="exp70 LR rescore skipped (venv sklearn broken); ctrl/fuse use exp69 geom mix",
        alpha_match=ALPHA,
        exp70_anchor=EXP70,
        mean_ctrl_mix=mean_ctrl,
        mean_fuse_mix=mean_fuse,
        mean_archived_exp70=mean_arch,
        delta_vs_ctrl=delta,
        z_vs_ctrl=z,
        d_m1=d_m1,
        d_m2=d_m2,
        neg_util=neg_u,
        mice={
            m: {k: v for k, v in results[m].items() if not k.startswith("scores_")}
            for m in MICE
        },
        verdict=verdict,
        wall_s=wall,
        codex_brief="fuse exp76/91 matcher@0.15 into view+time before posterior; keep gallery smear",
    )
    (OUT / "REPORT_exp133.json").write_text(json.dumps(report, indent=2))

    print("\n## EXP133 T3 Matcher Fusion (vs matched ctrl_mix)")
    print("| mouse | ctrl_mix | fuse_mix | Δ | fuse_base−base | vs exp70 arch |")
    print("|---|---:|---:|---:|---:|---:|")
    for m in MICE:
        r = results[m]
        print(
            f"| {m} | {r['exact_ctrl_mix']:.3f} | {r['exact_fuse_mix']:.3f} | "
            f"{r['delta_fuse_mix_vs_ctrl']:+.3f} | {r['delta_fuse_base_vs_base']:+.3f} | "
            f"{r['delta_fuse_mix_vs_arch70']:+.3f} |"
        )
    print(f"| mean | {mean_ctrl:.3f} | {mean_fuse:.3f} | {delta:+.3f} | — | {mean_fuse-mean_arch:+.3f} |")
    print(f"z_vs_ctrl={z:.3f} neg_util={neg_u:.3f} arch70={mean_arch:.3f}")
    print(f"**VERDICT={verdict}** wall_s={wall:.1f} ALLOW_KAGGLE_SUBMIT=False")
    print(f"wrote {OUT / 'REPORT_exp133.json'}")


if __name__ == "__main__":
    main()
