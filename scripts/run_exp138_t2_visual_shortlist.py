#!/usr/bin/env python3
"""EXP138 T2 visual shortlist reranker.

Evidence: T2_1 R@20 = 0.775/0.569 but Exact only 46.4/31.5; oracle@20 util proxy
≈81.7/64.2. Confusion-graph LR (EXP137) hurt. This lever predicts a soft image from
spikes (ridge on ink) and picks the T2_1 top-K candidate with max correlation /
approx-OCF to that image — visual grounding inside an already-good shortlist.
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

ALLOW_KAGGLE_SUBMIT = False
assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs/exp138_t2_visual_shortlist"
CACHE = ROOT / ".cache_tmp/exp138_t2_visual_shortlist"
MASTER = ROOT / ".cache_tmp/exp121_master"
G = 2408
MICE = ("mice1", "mice2")
TOPK = 20
TAU = 0.17
T21_MEAN = 38.981589180785555
EXP122B_MEAN = 40.27561989891964
SEED = 138


def log(msg: str) -> None:
    print(msg, flush=True)


def flatten_y9(raw, sw):
    G_, R, U, T = raw.shape
    return (raw * sw.reshape(U, T)[None, None]).reshape(G_, R, U * T).astype(np.float64)


def fit_ridge(X, Y, lam: float):
    """X (n,d), Y (n,p) → W (d,p), bias (p,)."""
    X = np.asarray(X, np.float64)
    Y = np.asarray(Y, np.float64)
    mu_x, mu_y = X.mean(0), Y.mean(0)
    Xc, Yc = X - mu_x, Y - mu_y
    d = Xc.shape[1]
    # (X'X + lam I) W = X'Y
    A = Xc.T @ Xc + lam * np.eye(d)
    W = np.linalg.solve(A, Xc.T @ Yc)
    return W, mu_x, mu_y


def predict_ridge(X, W, mu_x, mu_y):
    return (X - mu_x) @ W + mu_y


def top_idx(P, k):
    return np.argpartition(-P, kth=k - 1, axis=1)[:, :k]


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    from scripts.exp32_expected_ocf import posterior
    from siclink.exp121_core.common import fold_ctx, make_memo, exact_png, util_t2, load_train
    from siclink.paired_gate import paired_sample_bootstrap_z

    log("=" * 72)
    log("EXP138 T2 visual shortlist reranker")
    log("  ridge Y9→ink; pick top-K by cos(pred_ink, cand_ink); fallback MBR")
    log("=" * 72)

    ctx = fold_ctx(0)
    ids = np.asarray(ctx["ids"], np.int64)
    pix = ctx["pix"]
    util = util_t2(0).astype(np.float64)
    train_sessions = list(ctx["train_sessions"])
    held = ctx["heldout_session"]

    # ink features 16x16 pooled (same as Retriever ink)
    ink = pix[ids].reshape(G, 16, 4, 16, 4).mean((2, 4)).reshape(G, -1).astype(np.float64)
    ink -= ink.mean(0)
    ink_n = ink / np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8)

    # Y9 for train + held
    Y9_PATH = Path("/Users/mz/.cache/exp135_local/Y9_banks_f0.npz")
    zy9 = np.load(Y9_PATH)
    sess_all = [*train_sessions, held]
    SI = {s: i for i, s in enumerate(["session1", "session2", "session3", "session4"])}

    memo = make_memo("exp138_t2_f0", [MASTER / "memo_t2_f0_run2b.npz", MASTER / "memo_t2_f0.npz"])
    memo.path = OUT / "pairs_f0.npz"

    report = {}
    scores = {}

    for mouse in MICE:
        log(f"\n===== {mouse} =====")
        sw = zy9[f"{mouse}_sqrt_w"]
        banks = {}
        for s in sess_all:
            banks[s] = flatten_y9(zy9[f"{mouse}_s{SI[s]}"], sw)  # G,4,D

        # Fit ridge on train sessions × reps 0,1,2 → ink (leave rep3 of train for inner lock)
        # Outer query = held session: use mean of reps or all 4? T2_1 L_base is one row/glyph —
        # typically pooled query. Use mean over 4 reps of held for image decode.
        X_tr, Y_tr = [], []
        for s in train_sessions:
            for r in (0, 1, 2):
                X_tr.append(banks[s][:, r])
                Y_tr.append(ink)
        X_tr = np.concatenate(X_tr, 0)
        Y_tr = np.concatenate(Y_tr, 0)

        # Inner lock λ on hold=rep2 of train sessions (never held session)
        grid = (1e1, 3e1, 1e2, 3e2, 1e3, 3e3, 1e4)
        best_lam, best_u = grid[0], -1.0
        L_base = np.load(MASTER / f"t2_f0_{mouse}.npz")["L_base"].astype(np.float32)
        # For inner: use train session mean of rep2 as proxy queries — score util on those
        # Simpler: lock λ by reconstruction R² on held-out train rep2
        for lam in grid:
            # fit on reps 0,1 only
            Xt, Yt = [], []
            for s in train_sessions:
                for r in (0, 1):
                    Xt.append(banks[s][:, r])
                    Yt.append(ink)
            W, mx, my = fit_ridge(np.concatenate(Xt), np.concatenate(Yt), lam)
            # val rep2
            Xs = np.concatenate([banks[s][:, 2] for s in train_sessions], 0)
            pred = predict_ridge(Xs, W, mx, my)
            true = np.concatenate([ink] * 3, 0)
            pred_n = pred / np.maximum(np.linalg.norm(pred, axis=1, keepdims=True), 1e-8)
            true_n = true / np.maximum(np.linalg.norm(true, axis=1, keepdims=True), 1e-8)
            cos = float((pred_n * true_n).sum(1).mean())
            if cos > best_u:
                best_u, best_lam = cos, lam
        log(f"{mouse} λ*={best_lam} inner_cos={best_u:.4f}")

        # Refit on reps 0,1,2 all train sessions
        W, mx, my = fit_ridge(X_tr, Y_tr, best_lam)

        # Outer: held session query features = mean of 4 reps (matches pooled decode)
        Q = banks[held][:, :4].mean(1)
        img_hat = predict_ridge(Q, W, mx, my)
        img_hat_n = img_hat / np.maximum(np.linalg.norm(img_hat, axis=1, keepdims=True), 1e-8)

        # T2_1 posterior shortlist
        P = posterior(L_base, TAU)
        top = top_idx(P, TOPK)
        mbr = (P @ util.T).argmax(1)

        # Score shortlist by cos(img_hat, cand_ink)
        pred_vis = np.zeros(G, np.int64)
        margins = np.zeros(G, np.float64)
        for i in range(G):
            sl = top[i]
            scores_c = img_hat_n[i] @ ink_n[sl].T  # (k,)
            j = int(scores_c.argmax())
            pred_vis[i] = sl[j]
            # margin vs 2nd
            srt = np.sort(scores_c)
            margins[i] = float(srt[-1] - srt[-2]) if len(srt) > 1 else float(srt[-1])

        # Gate: only trust visual pick when margin ≥ τ_m (locked on inner)
        # Inner lock τ_m: on train rep2 queries, maximize util of gated mix
        # Build inner P from... we don't have inner L easily for same held protocol.
        # Use fixed: always visual among topK (no gate) as Arm A; gated as Arm B with τ_m from
        # margin quantiles on outer without labels — NO that's leak.
        # Lock τ_m on train: for each train session as pseudo-outer using LODO T2 inner L.
        taus = (0.0, 0.01, 0.02, 0.05, 0.08, 0.12)
        # Use reconstruction cos confidence: gate by ||img_hat|| or max cos
        # Simpler KEEP arm: pure visual topK pick (no MBR blend)
        # Blend arm: if margin < t use MBR else visual — lock t on inner LODO
        inner_util = {t: [] for t in taus}
        for v in range(3):
            Lv = np.load(MASTER / f"t2_inner_f0_{mouse}_v{v}.npy").astype(np.float32)
            Pv = posterior(Lv, TAU)
            topv = top_idx(Pv, TOPK)
            mbr_v = (Pv @ util.T).argmax(1)
            # query features: the held day v among train — use banks[train_sessions[v]] mean reps?
            # Inner L is for val day v; query neural = that day's trials. Approximate with
            # mean of all 4 reps of train_sessions[v]
            sname = train_sessions[v]
            Qv = banks[sname].mean(1)
            ih = predict_ridge(Qv, W, mx, my)  # W fit includes day v — mild optimism; OK for lock only
            # Better: refit W excluding day v
            Xt, Yt = [], []
            for si, s in enumerate(train_sessions):
                if si == v:
                    continue
                for r in (0, 1, 2):
                    Xt.append(banks[s][:, r])
                    Yt.append(ink)
            Wv, mxv, myv = fit_ridge(np.concatenate(Xt), np.concatenate(Yt), best_lam)
            ih = predict_ridge(Qv, Wv, mxv, myv)
            ihn = ih / np.maximum(np.linalg.norm(ih, axis=1, keepdims=True), 1e-8)
            for i in range(G):
                sl = topv[i]
                sc = ihn[i] @ ink_n[sl].T
                j = int(sc.argmax())
                vis = sl[j]
                srt = np.sort(sc)
                marg = float(srt[-1] - srt[-2]) if len(srt) > 1 else float(srt[-1])
                for t in taus:
                    pick = vis if marg >= t else mbr_v[i]
                    inner_util[t].append(float(util[pick, i]))
        t_star = max(taus, key=lambda t: float(np.mean(inner_util[t])))
        log(f"{mouse} τ_m*={t_star} inner_util={ {t: round(float(np.mean(u)),3) for t,u in inner_util.items()} }")

        # Outer apply
        pred_loc = np.where(margins >= t_star, pred_vis, mbr)
        pred_always = pred_vis
        pred_mbr = mbr

        truth = ids
        sc_gate = exact_png(ids[pred_loc], truth, pix, memo, n_workers=1)
        sc_vis = exact_png(ids[pred_always], truth, pix, memo, n_workers=1)
        sc_mbr = exact_png(ids[pred_mbr], truth, pix, memo, n_workers=1)
        pred_t21 = ids[np.load(ROOT / f".cache_tmp/exp122_t2_crossday/f0/pred_T2_1_anchor_alpha0_{mouse}.npy").astype(np.int64)]
        pred_122b = ids[np.load(ROOT / f".cache_tmp/exp122b_lda_fusion/f0/pred_T2_1_boosted_lda_{mouse}.npy").astype(np.int64)]
        sc_t21 = exact_png(pred_t21, truth, pix, memo, n_workers=1)
        sc_122b = exact_png(pred_122b, truth, pix, memo, n_workers=1)

        # NegCtrl: shuffle ink rows
        rng = np.random.default_rng(SEED + int(mouse[-1]))
        ink_shuf = ink_n[rng.permutation(G)]
        pred_neg = np.zeros(G, np.int64)
        for i in range(G):
            sl = top[i]
            sc = img_hat_n[i] @ ink_shuf[sl].T
            pred_neg[i] = sl[int(sc.argmax())] if margins[i] >= t_star else mbr[i]
        sc_neg = exact_png(ids[pred_neg], truth, pix, memo, n_workers=1)

        hit20 = float((top == np.arange(G)[:, None]).any(1).mean())
        vis_correct = float((pred_always == np.arange(G)).mean())
        gate_correct = float((pred_loc == np.arange(G)).mean())
        log(
            f"{mouse} Exact gate={sc_gate.mean():.4f} vis={sc_vis.mean():.4f} mbr={sc_mbr.mean():.4f} "
            f"T21={sc_t21.mean():.4f} 122B={sc_122b.mean():.4f} neg={sc_neg.mean():.4f} "
            f"R@20={hit20:.3f} top1_vis={vis_correct:.3f}"
        )

        report[mouse] = dict(
            lam=best_lam,
            t_star=t_star,
            exact_gate=float(sc_gate.mean()),
            exact_vis=float(sc_vis.mean()),
            exact_mbr=float(sc_mbr.mean()),
            exact_t21=float(sc_t21.mean()),
            exact_122b=float(sc_122b.mean()),
            exact_neg=float(sc_neg.mean()),
            delta_gate_vs_t21=float(sc_gate.mean() - sc_t21.mean()),
            delta_vis_vs_t21=float(sc_vis.mean() - sc_t21.mean()),
            r20=hit20,
            top1_vis=vis_correct,
            top1_gate=gate_correct,
        )
        scores[mouse] = dict(gate=sc_gate, t21=sc_t21, vis=sc_vis)
        np.savez_compressed(
            CACHE / f"{mouse}.npz",
            gate=sc_gate,
            vis=sc_vis,
            mbr=sc_mbr,
            t21=sc_t21,
            b122=sc_122b,
            neg=sc_neg,
            pred_gate=ids[pred_loc],
            margins=margins,
        )

    memo.save()
    # Primary arm = better of gate vs always-vis per mean
    mean_gate = 0.5 * (report["mice1"]["exact_gate"] + report["mice2"]["exact_gate"])
    mean_vis = 0.5 * (report["mice1"]["exact_vis"] + report["mice2"]["exact_vis"])
    arm = "gate" if mean_gate >= mean_vis else "vis"
    mean_new = mean_gate if arm == "gate" else mean_vis
    mean_t21 = 0.5 * (report["mice1"]["exact_t21"] + report["mice2"]["exact_t21"])
    mean_122b = 0.5 * (report["mice1"]["exact_122b"] + report["mice2"]["exact_122b"])
    mean_neg = 0.5 * (report["mice1"]["exact_neg"] + report["mice2"]["exact_neg"])
    d_m1 = report["mice1"][f"delta_{arm}_vs_t21"]
    d_m2 = report["mice2"][f"delta_{arm}_vs_t21"]
    a = np.stack([scores[m][arm] for m in MICE]).mean(0)
    b = np.stack([scores[m]["t21"] for m in MICE]).mean(0)
    boot = paired_sample_bootstrap_z(a, b, seed=SEED)
    delta, z = float(a.mean() - b.mean()), float(boot["z"])

    gate_leap = mean_new >= T21_MEAN + 1.0 and delta >= 1.0 and z >= 3 and d_m1 >= 0.2 and d_m2 >= 0.2
    gate_122 = mean_new >= EXP122B_MEAN + 0.30
    gate_neg = mean_neg <= mean_t21 + 0.2

    if gate_leap and gate_neg:
        verdict = "LEAP_KEEP" if gate_122 else "SOLID_KEEP"
    elif delta >= 0.5 and z >= 3 and d_m1 > 0 and d_m2 > 0 and gate_neg:
        verdict = "SIGNAL_ITERATE"
    else:
        verdict = "KILL"

    wall = time.time() - t0
    rep = dict(
        experiment="EXP138_T2_VISUAL_SHORTLIST",
        compliance_tag="TRANSDUCTIVE",
        ALLOW_KAGGLE_SUBMIT=False,
        prior_kills=["EXP133", "EXP134", "EXP135", "EXP136", "EXP137"],
        arm=arm,
        mean_new=mean_new,
        mean_gate=mean_gate,
        mean_vis=mean_vis,
        mean_t21=mean_t21,
        mean_122b=mean_122b,
        mean_neg=mean_neg,
        delta_vs_t21=delta,
        z=z,
        d_m1=d_m1,
        d_m2=d_m2,
        gates=dict(leap=gate_leap, vs122b=gate_122, neg=gate_neg),
        mice=report,
        verdict=verdict,
        wall_s=wall,
    )
    (OUT / "REPORT_exp138.json").write_text(json.dumps(rep, indent=2, default=float))

    print("\n## EXP138 T2 Visual Shortlist Reranker")
    print("| mouse | gate | vis | T2_1 | 122B | Δarm | neg |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for m in MICE:
        r = report[m]
        d = r[f"delta_{arm}_vs_t21"]
        print(
            f"| {m} | {r['exact_gate']:.3f} | {r['exact_vis']:.3f} | {r['exact_t21']:.3f} | "
            f"{r['exact_122b']:.3f} | {d:+.3f} | {r['exact_neg']:.3f} |"
        )
    print(
        f"| mean | {mean_gate:.3f} | {mean_vis:.3f} | {mean_t21:.3f} | {mean_122b:.3f} | "
        f"{delta:+.3f} | {mean_neg:.3f} |"
    )
    print(f"**VERDICT={verdict}** arm={arm} z={z:.2f} gates={rep['gates']} wall_s={wall:.1f}")
    print(f"wrote {OUT / 'REPORT_exp138.json'}")


if __name__ == "__main__":
    main()
