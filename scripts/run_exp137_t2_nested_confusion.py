#!/usr/bin/env python3
"""EXP137 Nested T2 confusion-set reranker.

T3 selection levers (133–136) killed. T2 has sharper identity (R@20≃0.5–0.7 on LDA;
T2_1 Exact 38.98), so a glyph↔glyph swap graph C should be informative.

Protocol: C from inner LODO T2_1 posteriors; LR trained nested on inner days;
apply to outer held-out session. Primary gate vs T2_1 Exact 38.982; secondary vs
EXP122B boosted_lda 40.276.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["COPYFILE_DISABLE"] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, "/Users/mz/.cache/exp129_torch_site")
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ALLOW_KAGGLE_SUBMIT = False
assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs/exp137_t2_nested_confusion"
CACHE = ROOT / ".cache_tmp/exp137_t2_nested_confusion"
MASTER = ROOT / ".cache_tmp/exp121_master"
G = 2408
MICE = ("mice1", "mice2")
TOPK = 20
NEG_FRAC = 0.07
MIX = 0.5
TAU_T21 = 0.17
T21_MEAN = 38.981589180785555
EXP122B_MEAN = 40.27561989891964
SEED = 137


def log(msg: str) -> None:
    print(msg, flush=True)


def top_idx(P, k):
    return np.argpartition(-P, kth=k - 1, axis=1)[:, :k]


def log_rank_of(P, ix):
    order = np.argsort(-P, axis=1)
    ranks = np.empty_like(order)
    rows = np.arange(len(P))[:, None]
    ranks[rows, order] = np.arange(P.shape[1])[None, :]
    return np.log1p(ranks[rows, ix].astype(np.float64))


def shortlist(P, k=TOPK):
    return top_idx(P, k)


def pack_features(P, ix, C, map_idx):
    n, m = ix.shape
    rows = np.arange(n)[:, None]
    valid = ix >= 0
    ix_c = np.where(valid, ix, 0)
    lp = np.log(np.maximum(P[rows, ix_c], 1e-30))
    rr = log_rank_of(P, ix_c)
    map_b = np.broadcast_to(map_idx[:, None], ix_c.shape)
    c_c_map = np.log(np.maximum(C[ix_c, map_b], 1e-30))
    c_map_c = np.log(np.maximum(C[map_b, ix_c], 1e-30))
    c_diag = np.log(np.maximum(C[ix_c, ix_c], 1e-30))
    mean_cs = np.zeros((n, m), np.float64)
    for i in range(n):
        sl = ix[i][ix[i] >= 0]
        if len(sl) == 0:
            continue
        mean_cs[i] = np.log(np.maximum(C[ix_c[i]][:, sl], 1e-30)).mean(1)
    # also gap vs MAP logprob
    gap = lp - np.log(np.maximum(P[np.arange(n), map_idx], 1e-30))[:, None]
    x = np.stack([lp, rr, gap, c_c_map, c_map_c, c_diag, mean_cs], -1)
    return x, valid


def apply_mix(P, ix, valid, logits):
    new = P.copy()
    masked = np.full(ix.shape, -np.inf, np.float64)
    masked[valid] = logits[valid]
    w = softmax(masked, axis=1)
    for i in range(len(P)):
        sl = ix[i][valid[i]]
        if len(sl) == 0:
            continue
        mass = float(P[i, sl].sum())
        new[i, sl] = (1 - MIX) * P[i, sl] + MIX * (w[i][valid[i]] * mass)
    new = np.maximum(new, 0)
    new /= np.maximum(new.sum(1, keepdims=True), 1e-30)
    return new.astype(np.float32)


def fit_lr(X, y):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=400, random_state=SEED))
    m.fit(X, y)
    return m


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    from scripts.exp32_expected_ocf import posterior
    from siclink.exp121_core.common import fold_ctx, make_memo, exact_png, util_t2
    from siclink.paired_gate import paired_sample_bootstrap_z

    log("=" * 72)
    log("EXP137 Nested T2 confusion-set reranker")
    log("  C ← inner LODO T2_1 posteriors; LR nested on inner; apply outer")
    log("  Primary vs T2_1=38.982; secondary vs EXP122B=40.276")
    log("=" * 72)

    ctx = fold_ctx(0)
    ids = np.asarray(ctx["ids"], np.int64)
    pix = ctx["pix"]
    util = util_t2(0).astype(np.float64)
    memo = make_memo("exp137_t2_f0", [MASTER / "memo_t2_f0_run2b.npz", MASTER / "memo_t2_f0.npz"])
    memo.path = OUT / "pairs_f0.npz"

    report = {}
    scores_new, scores_ctrl, scores_arch = {}, {}, {}

    for mouse in MICE:
        log(f"\n===== {mouse} =====")
        # Outer T2_1 posterior
        L_base = np.load(MASTER / f"t2_f0_{mouse}.npz")["L_base"].astype(np.float32)
        P_out = posterior(L_base, TAU_T21)
        # Inner LODO T2_1 logits → posteriors → C holds
        P_in = []
        C_holds = []
        for v in range(3):
            Lv = np.load(MASTER / f"t2_inner_f0_{mouse}_v{v}.npy").astype(np.float32)
            Pv = posterior(Lv, TAU_T21)
            P_in.append(Pv)
            Ch = Pv.astype(np.float64) + 1.0 / G
            Ch /= Ch.sum(1, keepdims=True)
            C_holds.append(Ch.astype(np.float32))
            log(f"  inner v{v} diag_mean={float(np.mean(np.diag(Ch))):.4f} R@20={float((top_idx(Pv,20)==np.arange(G)[:,None]).any(1).mean()):.4f}")

        # Nested LR: each inner day uses C from the other two only (no double-count)
        rng = np.random.default_rng(SEED + int(mouse[-1]))
        feats_all, labels_all = [], []
        feats_sh, labels_sh = [], []
        perm = rng.permutation(G)
        for v in range(3):
            C = np.mean([C_holds[u] for u in range(3) if u != v], 0)
            C = C / C.sum(1, keepdims=True)
            ix = shortlist(P_in[v], TOPK)
            map_idx = P_in[v].argmax(1)
            x, valid = pack_features(P_in[v], ix, C, map_idx)
            y = ix == np.arange(G)[:, None]
            keep = valid & (y | (rng.random(y.shape) < NEG_FRAC))
            feats_all.append(x[keep])
            labels_all.append(y[keep].astype(np.int32))
            Csh = C[perm][:, perm]
            xsh, vsh = pack_features(P_in[v], ix, Csh, map_idx)
            keepsh = vsh & (y | (rng.random(y.shape) < NEG_FRAC))
            feats_sh.append(xsh[keepsh])
            labels_sh.append(y[keepsh].astype(np.int32))

        Xtr = np.concatenate(feats_all, 0)
        ytr = np.concatenate(labels_all, 0)
        ok = np.isfinite(Xtr).all(1)
        model = fit_lr(Xtr[ok], ytr[ok])
        model_ab = fit_lr(Xtr[ok][:, :3], ytr[ok])  # ablate C feats (keep lp,rank,gap)
        Xsh = np.concatenate(feats_sh, 0)
        ysh = np.concatenate(labels_sh, 0)
        oksh = np.isfinite(Xsh).all(1)
        model_sh = fit_lr(Xsh[oksh], ysh[oksh])

        # Apply to outer with full C
        C_full = np.mean(C_holds, 0)
        C_full = C_full / C_full.sum(1, keepdims=True)
        ix = shortlist(P_out, TOPK)
        map_idx = P_out.argmax(1)
        x, valid = pack_features(P_out, ix, C_full, map_idx)
        flat = x.reshape(-1, x.shape[-1])
        vflat = valid.reshape(-1)
        fin = np.isfinite(flat).all(1) & vflat
        lf = np.full(len(flat), -np.inf)
        lf[fin] = model.decision_function(flat[fin])
        P_new = apply_mix(P_out, ix, valid, lf.reshape(ix.shape))

        # shuffle / ablate on outer
        Csh = C_full[perm][:, perm]
        xsh, vsh = pack_features(P_out, ix, Csh, map_idx)
        flat = xsh.reshape(-1, xsh.shape[-1])
        fin = np.isfinite(flat).all(1) & vsh.reshape(-1)
        lf = np.full(len(flat), -np.inf)
        lf[fin] = model_sh.decision_function(flat[fin])
        P_sh = apply_mix(P_out, ix, vsh, lf.reshape(ix.shape))

        flat3 = x.reshape(-1, x.shape[-1])[:, :3]
        fin = np.isfinite(x.reshape(-1, x.shape[-1])).all(1) & valid.reshape(-1)
        lf = np.full(len(flat3), -np.inf)
        lf[fin] = model_ab.decision_function(flat3[fin])
        P_ab = apply_mix(P_out, ix, valid, lf.reshape(ix.shape))

        def dec(P):
            return ids[(P @ util.T).argmax(1)]

        pred_new, pred_ctrl = dec(P_new), dec(P_out)
        pred_sh, pred_ab = dec(P_sh), dec(P_ab)
        # archived EXP122B boosted_lda preds (local indices? global ids?)
        # archived preds are fold-local indices 0..G-1
        pred_122b = ids[np.load(ROOT / f".cache_tmp/exp122b_lda_fusion/f0/pred_T2_1_boosted_lda_{mouse}.npy").astype(np.int64)]
        pred_t21 = ids[np.load(ROOT / f".cache_tmp/exp122_t2_crossday/f0/pred_T2_1_anchor_alpha0_{mouse}.npy").astype(np.int64)]

        truth = ids
        sc_new = exact_png(pred_new, truth, pix, memo, n_workers=1)
        sc_ctrl = exact_png(pred_ctrl, truth, pix, memo, n_workers=1)
        sc_sh = exact_png(pred_sh, truth, pix, memo, n_workers=1)
        sc_ab = exact_png(pred_ab, truth, pix, memo, n_workers=1)
        sc_122b = exact_png(pred_122b, truth, pix, memo, n_workers=1)
        sc_t21a = exact_png(pred_t21, truth, pix, memo, n_workers=1)

        r20_out = float((top_idx(P_out, 20) == np.arange(G)[:, None]).any(1).mean())
        r20_new = float((top_idx(P_new, 20) == np.arange(G)[:, None]).any(1).mean())

        log(
            f"{mouse} Exact new={sc_new.mean():.4f} ctrl_T21={sc_ctrl.mean():.4f} "
            f"arch_T21={sc_t21a.mean():.4f} arch_122B={sc_122b.mean():.4f} "
            f"sh={sc_sh.mean():.4f} ab={sc_ab.mean():.4f} R@20 {r20_out:.3f}→{r20_new:.3f}"
        )
        # parity check ctrl vs archived T2_1
        log(f"  parity ctrl vs arch_T21 pred: {float(np.mean(pred_ctrl==pred_t21)):.4f}")

        report[mouse] = dict(
            exact_new=float(sc_new.mean()),
            exact_ctrl=float(sc_ctrl.mean()),
            exact_t21_arch=float(sc_t21a.mean()),
            exact_122b=float(sc_122b.mean()),
            exact_shuffle=float(sc_sh.mean()),
            exact_ablate=float(sc_ab.mean()),
            delta_vs_ctrl=float(sc_new.mean() - sc_ctrl.mean()),
            delta_vs_t21=float(sc_new.mean() - sc_t21a.mean()),
            delta_vs_122b=float(sc_new.mean() - sc_122b.mean()),
            delta_vs_ablate=float(sc_new.mean() - sc_ab.mean()),
            r20_out=r20_out,
            r20_new=r20_new,
            C_diag_mean=float(np.mean(np.diag(C_full))),
        )
        scores_new[mouse] = sc_new
        scores_ctrl[mouse] = sc_ctrl
        scores_arch[mouse] = sc_t21a
        np.savez_compressed(
            CACHE / f"{mouse}.npz",
            score=sc_new,
            ctrl=sc_ctrl,
            shuffle=sc_sh,
            ablate=sc_ab,
            t21=sc_t21a,
            b122=sc_122b,
            pred=pred_new,
        )

    memo.save()
    mean = lambda d: 0.5 * (d["mice1"] + d["mice2"]) if isinstance(d, dict) else 0.5 * (d["mice1"].mean() + d["mice2"].mean())
    mean_new = 0.5 * (report["mice1"]["exact_new"] + report["mice2"]["exact_new"])
    mean_ctrl = 0.5 * (report["mice1"]["exact_ctrl"] + report["mice2"]["exact_ctrl"])
    mean_t21 = 0.5 * (report["mice1"]["exact_t21_arch"] + report["mice2"]["exact_t21_arch"])
    mean_122b = 0.5 * (report["mice1"]["exact_122b"] + report["mice2"]["exact_122b"])
    mean_sh = 0.5 * (report["mice1"]["exact_shuffle"] + report["mice2"]["exact_shuffle"])
    mean_ab = 0.5 * (report["mice1"]["exact_ablate"] + report["mice2"]["exact_ablate"])
    d_m1 = report["mice1"]["delta_vs_t21"]
    d_m2 = report["mice2"]["delta_vs_t21"]

    a = np.stack([scores_new[m] for m in MICE]).mean(0)
    b = np.stack([scores_arch[m] for m in MICE]).mean(0)
    boot = paired_sample_bootstrap_z(a, b, seed=SEED)
    delta, z = float(a.mean() - b.mean()), float(boot["z"])

    # Primary KEEP vs T2_1; leap if also beats 122B
    gate_t21 = mean_new >= T21_MEAN + 1.0 and delta >= 1.0 and z >= 3.0 and d_m1 >= 0.2 and d_m2 >= 0.2
    gate_122b = mean_new >= EXP122B_MEAN + 0.5
    gate_sh = mean_sh <= mean_ctrl + 0.3
    gate_ab = (mean_new - mean_ab) >= 0.40

    if gate_t21 and gate_ab and gate_sh:
        verdict = "LEAP_KEEP" if gate_122b else "SOLID_KEEP"
    elif delta >= 0.5 and z >= 3 and d_m1 > 0 and d_m2 > 0 and gate_ab:
        verdict = "SIGNAL_ITERATE"
    else:
        verdict = "KILL"

    wall = time.time() - t0
    rep = dict(
        experiment="EXP137_T2_NESTED_CONFUSION",
        compliance_tag="TRANSDUCTIVE",
        ALLOW_KAGGLE_SUBMIT=False,
        prior_kills=["EXP133", "EXP134", "EXP135", "EXP136"],
        mean_new=mean_new,
        mean_ctrl=mean_ctrl,
        mean_t21_arch=mean_t21,
        mean_122b=mean_122b,
        mean_shuffle=mean_sh,
        mean_ablate=mean_ab,
        delta_vs_t21=delta,
        z=z,
        d_m1=d_m1,
        d_m2=d_m2,
        gates=dict(t21=gate_t21, vs122b=gate_122b, shuffle=gate_sh, ablate=gate_ab),
        mice=report,
        verdict=verdict,
        wall_s=wall,
    )
    (OUT / "REPORT_exp137.json").write_text(json.dumps(rep, indent=2, default=float))

    print("\n## EXP137 Nested T2 Confusion Reranker")
    print("| mouse | new | T2_1 | 122B | ΔT21 | shuffle | ablate |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for m in MICE:
        r = report[m]
        print(
            f"| {m} | {r['exact_new']:.3f} | {r['exact_t21_arch']:.3f} | {r['exact_122b']:.3f} | "
            f"{r['delta_vs_t21']:+.3f} | {r['exact_shuffle']:.3f} | {r['exact_ablate']:.3f} |"
        )
    print(
        f"| mean | {mean_new:.3f} | {mean_t21:.3f} | {mean_122b:.3f} | {delta:+.3f} | "
        f"{mean_sh:.3f} | {mean_ab:.3f} |"
    )
    print(f"**VERDICT={verdict}** z={z:.2f} gates={rep['gates']} wall_s={wall:.1f}")
    print(f"wrote {OUT / 'REPORT_exp137.json'}")


if __name__ == "__main__":
    main()
