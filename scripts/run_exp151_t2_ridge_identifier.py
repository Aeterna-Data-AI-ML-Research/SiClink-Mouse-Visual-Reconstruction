"""EXP151 — T2 multiclass ridge identifier fused into the shipped EXP122B stack (fold 0, locked protocol).

Consult: .cache_tmp/exp150_consult/answer.md (Astra medium), technique 1 from
reports/identification_survey_2026-12-06.md. Steps:
  1. Ridge identifier: per mouse, regress one-hot glyph targets on the shipped X10 neural features
     (averaged over repeats, standardized with TRAINING rows only). Lambda = trace(C)/F.
     Inner: train on two source days, score the third. Outer: train on the three source days, score the held-out day.
  2. Fusion: L = L_shipped + alpha * add_evidence(L_base, R, None), decode at the shipped tau 0.24.
     L_shipped = EXP122B boosted-LDA logits (g1 0.35, g2 0.50). alpha in {0, 0.1, 0.25, 0.5}.
  3. Select ONE shared alpha on the six inner cells (3 days x 2 mice) by mean paired exact PNG OCF gain over alpha=0.
     Ties go to the smaller alpha. If alpha=0 wins, stop before the outer day.
  4. Preflight: alpha=0 must reproduce pred_T2_1_boosted_lda_{mouse}.npy (0 mismatches) and the anchor must reproduce
     pred_T2_1_anchor_alpha0_{mouse}.npy at tau 0.17.
  5. Outer (once): PASS only if the fold mean gain is >= +0.30 AND each mouse >= -0.15.

Usage: FOLD=0 python scripts/run_exp151_t2_ridge_identifier.py
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("FOLD", "0")
import scripts.run_exp122_t2_crossday as r122  # noqa: E402
from scripts.exp32_expected_ocf import posterior  # noqa: E402
from scripts.exp32_gaussian import add_evidence  # noqa: E402
from scripts.run_exp122b_lda_fusion import fuse_np  # noqa: E402
from siclink.exp121_core.common import (MASTER, MICE, ROOT as PROOT, RUNS, build_x10, exact_png, fold_ctx,  # noqa: E402
                                        make_memo, util_t2)
from siclink.exp121_core.metric import DEV, Metric  # noqa: E402

FOLD = int(os.environ.get("FOLD", "0"))
assert int(r122.FOLD) == FOLD
G = 2408
TAU_SHIP = 0.24
TAU_ANCHOR = 0.17
G1, G2 = 0.35, 0.50
ALPHAS = (0.0, 0.1, 0.25, 0.5)
PASS_MEAN, PASS_FLOOR = 0.30, -0.15
OUT = RUNS / "exp151_t2_ridge_identifier" / f"f{FOLD}"
CACHE_B = PROOT / f".cache_tmp/exp122b_lda_fusion/f{FOLD}"

tens, zrow, Cfg, posterior_t = r122.tens, r122.zrow, r122.Cfg, r122.posterior_t


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e151] {msg}", flush=True)


def fuse_t(L, z1, z2, g1, g2):
    return L + (g1 * z1 + g2 * z2) * L.std(1, keepdim=True)


def build():
    ctx = fold_ctx(FOLD)
    ids, pix, held, train_sessions = ctx["ids"], ctx["pix"], ctx["heldout_session"], ctx["train_sessions"]
    assert held not in train_sessions and len(train_sessions) == 3
    U2 = util_t2(FOLD)
    Ut = tens(U2)
    memo = make_memo(f"t2_f{FOLD}_run2b", [MASTER / f"memo_t2_f{FOLD}_run2.npz"])
    from siclink.exp121_core.common import kernel_t2  # noqa: E402
    kernel = kernel_t2(FOLD)
    H = tens((kernel["K_tt"] @ kernel["K_inv"]).astype(np.float32))
    from siclink.exp95_s1.hooks import split_half_reliability, unit_w_dead  # noqa: E402
    from siclink.exp121_core.common import load_train  # noqa: E402
    ink = pix[ids].reshape(G, 16, 4, 16, 4).mean((2, 4)).reshape(G, -1).astype(np.float32)
    ink -= ink.mean(0)
    ink = tens(16 * ink / np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8))
    D, ZO, ZL, ZIN, ZLIN, LIN, LB = {}, {}, {}, {}, {}, {}, {}
    for mouse in MICE:
        X, _ = build_x10(mouse, ctx, [0, 1, 2, 3], "r0123")
        X = [x.reshape(G, 4, -1) for x in X]
        sd = [x.std((0, 1)) for x in X]
        ref = np.mean(sd[:3], 0)
        Xs = [tens((x / np.maximum(s, 1e-6) * ref).astype(np.float32)) for x, s in zip(X, sd)]
        Uu = Xs[0].shape[-1] // 10
        uw = [unit_w_dead(split_half_reliability(load_train(mouse, s)[0][ids].astype(np.float32)), 0.25)
              for s in [*train_sessions, held]]
        zl = []
        for v in range(3):
            a, b = [d for d in range(3) if d != v]
            zl.append(Cfg(Xs, uw[v], v, [a, b], [a, b], H).lz())
        ZLIN[mouse] = torch.stack(zl)
        ZIN[mouse] = torch.load(r122.CACHE / f"inner_{mouse}.pt", map_location="cpu", weights_only=False)["Z"].to(DEV)
        LIN[mouse] = torch.stack([tens(np.load(MASTER / f"t2_inner_f{FOLD}_{mouse}_v{v}.npy")) for v in range(3)])
        ct = Cfg(Xs, uw[3], 3, [0, 1, 2], [0, 1, 2], H)
        S = []
        for seed in r122.SEEDS:
            net = Metric(Uu, p_unit=r122.HP["p_unit"], gain_sd=r122.HP["gain_sd"], width=r122.HP["width"],
                         p_res=r122.HP["p_res"]).to(DEV)
            net.load_state_dict(torch.load(r122.CACHE / f"outer_{mouse}_s{seed}.pt", map_location="cpu",
                                           weights_only=False)["state"])
            net.eval()
            S.append(r122.resid(net, ct, ink))
        ZO[mouse] = zrow(torch.stack(S).mean(0)).cpu().numpy()
        ZL[mouse] = ct.lz().cpu().numpy()
        LB[mouse] = np.load(MASTER / f"t2_f{FOLD}_{mouse}.npz")["L_base"]
        # Per-session, repeat-averaged features for the ridge (shipped transform, label-free).
        D[mouse] = [x.mean(1).astype(np.float64) for x in [s.cpu().numpy() if hasattr(s, "cpu") else s for s in Xs]]
        log(f"built {mouse}: features per session {D[mouse][0].shape}")
    return dict(ids=ids, pix=pix, memo=memo, U2=U2, Ut=Ut, D=D, ZO=ZO, ZL=ZL, ZIN=ZIN, ZLIN=ZLIN, LIN=LIN, LB=LB)


def ridge_scores(train_feats, query_feat):
    """Multiclass ridge: one-hot glyph targets, features standardized on training rows, lambda = tr(C)/F."""
    Xtr = np.concatenate(train_feats)
    Y = np.tile(np.eye(G, dtype=np.float64), (len(train_feats), 1))
    mu = Xtr.mean(0)
    sd = np.maximum(Xtr.std(0), 1e-3)
    Z = (Xtr - mu) / sd
    Zq = (query_feat - mu) / sd
    C = Z.T @ Z
    lam = np.trace(C) / C.shape[0]
    W = np.linalg.solve(C + lam * np.eye(C.shape[0]), Z.T @ Y)
    R = (Zq @ W).astype(np.float32)
    assert R.shape == (G, G)
    return R


def main():
    t0 = time.time()
    torch.set_num_threads(4)
    rep_b = json.loads((RUNS / "exp122_t2_crossday" / f"REPORT_B_f{FOLD}.json").read_text())
    il = rep_b["inner_lock"]
    assert abs(il["gamma_star"] - G1) < 1e-9 and abs(il["gamma2_star"] - G2) < 1e-9 and abs(il["tau_star"] - TAU_SHIP) < 1e-9
    C = build()
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"fold": FOLD, "alphas": list(ALPHAS), "inner": {}, "outer": {}}

    # ---- Inner: ridge trained on two source days, scored on the third.
    inner_cells = {}
    for m in MICE:
        D = C["D"][m]
        for v in range(3):
            a, b = [d for d in range(3) if d != v]
            R = ridge_scores([D[a], D[b]], D[v])
            inner_cells[(m, v)] = R
            top1 = float((R.argmax(1) == np.arange(G)).mean() * 100)
            log(f"inner {m} v{v}: ridge standalone top1 {top1:.2f}")
    alpha_scores = {a: {} for a in ALPHAS}
    for m in MICE:
        for v in range(3):
            Lship = fuse_t(C["LIN"][m][v], C["ZIN"][m][v], C["ZLIN"][m][v], G1, G2).detach().cpu().numpy().astype(np.float32)
            Lb = C["LIN"][m][v].detach().cpu().numpy().astype(np.float32)
            R = inner_cells[(m, v)]
            base_ocf = None
            for alpha in ALPHAS:
                L = Lship if alpha == 0 else Lship + alpha * add_evidence(Lb, R, None)
                pred = (posterior(L.astype(np.float32), TAU_SHIP) @ C["U2"].T).argmax(1)
                ocf = exact_png(C["ids"][pred], C["ids"], C["pix"], C["memo"]).mean()
                alpha_scores[alpha][(m, v)] = float(ocf)
                if alpha == 0:
                    base_ocf = ocf
            log(f"inner {m} v{v}: alpha=0 OCF {base_ocf:.3f}")
    gains = {}
    for alpha in ALPHAS:
        cells = [alpha_scores[alpha][k] - alpha_scores[0.0][k] for k in alpha_scores[alpha]]
        gains[alpha] = float(np.mean(cells))
    best = max(ALPHAS, key=lambda a: (round(gains[a], 9), -a))
    report["inner"] = dict(mean_gain_over_alpha0={str(a): gains[a] for a in ALPHAS}, alpha_star=best,
                           cells={f"{m}_v{v}": {str(a): alpha_scores[a][(m, v)] for a in ALPHAS} for m in MICE for v in range(3)})
    log(f"inner mean gain by alpha {gains}; alpha*={best}")

    if best == 0.0:
        report["verdict"] = "KILL_INNER_ALPHA0"
        (OUT / "REPORT.json").write_text(json.dumps(report, indent=2, default=float))
        log("alpha*=0 -> stop before outer day")
        return

    # ---- Preflight on the outer day (0 mismatches vs cached predictions).
    outer_R, outer_pred, outer_ship_pred, outer_ocf = {}, {}, {}, {}
    for m in MICE:
        D = C["D"][m]
        R_out = ridge_scores([D[0], D[1], D[2]], D[3])
        outer_R[m] = R_out
        L_ship = fuse_np(C["LB"][m], C["ZO"][m], C["ZL"][m], G1, G2)
        pred0 = (posterior(L_ship, TAU_SHIP) @ C["U2"].T).argmax(1)
        ref = np.load(CACHE_B / f"pred_T2_1_boosted_lda_{m}.npy")
        mism = int((pred0 != ref).sum())
        log(f"{m}: outer shipped preflight mismatches = {mism}")
        assert mism == 0, f"outer preflight failed {m}"
        L_anchor = C["LB"][m]
        pa = (posterior(L_anchor.astype(np.float32), TAU_ANCHOR) @ C["U2"].T).argmax(1)
        refa = np.load(CACHE_B / f"pred_T2_1_anchor_alpha0_{m}.npy")
        mism_a = int((pa != refa).sum())
        log(f"{m}: anchor preflight mismatches = {mism_a}")
        assert mism_a == 0, f"anchor preflight failed {m}"
        outer_ship_pred[m] = pred0

    # ---- Outer: the single locked alpha, scored once.
    per = {}
    gains_m = []
    for m in MICE:
        L_ship = fuse_np(C["LB"][m], C["ZO"][m], C["ZL"][m], G1, G2)
        L = L_ship + best * add_evidence(C["LB"][m], outer_R[m], None)
        pred = (posterior(L.astype(np.float32), TAU_SHIP) @ C["U2"].T).argmax(1)
        s_ship = exact_png(C["ids"][outer_ship_pred[m]], C["ids"], C["pix"], C["memo"])
        s_cand = exact_png(C["ids"][pred], C["ids"], C["pix"], C["memo"])
        g = float((s_cand - s_ship).mean())
        gains_m.append(g)
        per[m] = dict(ocf_ship=float(s_ship.mean()), ocf_cand=float(s_cand.mean()), gain=g,
                      pred_changes=int((pred != outer_ship_pred[m]).sum()))
        log(f"outer {m}: shipped {s_ship.mean():.4f} candidate {s_cand.mean():.4f} gain {g:+.4f}")
    mean_gain = float(np.mean(gains_m))
    passed = bool(mean_gain >= PASS_MEAN and min(gains_m) >= PASS_FLOOR)
    report["outer"] = dict(alpha=best, per_mouse=per, mean_gain=mean_gain, floor_ok=bool(min(gains_m) >= PASS_FLOOR))
    report["verdict"] = "PASS_TO_TWO_FOLD" if passed else "KILL"
    report["wall_s"] = time.time() - t0
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=2, default=float))
    log(json.dumps({"alpha": best, "mean_gain": mean_gain, "per": per, "verdict": report["verdict"]}, default=float))


if __name__ == "__main__":
    main()
