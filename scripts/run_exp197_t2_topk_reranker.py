"""EXP197 — learned T2 top-K reranker on top of the live EXP192 stack.

Tag: TRANSDUCTIVE (inherits EXP168/182 self-training and EXP192 window averaging); the reranker itself is
supervised on CV training days only.

Stage EXTRACT (FOLD=f, GPU/MPS, ~8 min/fold): for every T2 cell of the fold -- the six INNER cells
(mouse x source day v, the EXP121 inner models) and the two OUTER cells (mouse x held-out day) -- rebuild the
live EXP192 logits (EXP182 final logits averaged over window shifts k -2..2), keep the components, and write
the top-50 candidates per row (by shipped expected utility E = posterior(L192, tau) @ U.T) with features:
  e, e_gap, e_rank | logp192, l192_z, l192_rank | l182_k z for k -2..2 | base_z, metric_z, lda_z, ship_z,
  live168_z (k=0 components) | agree_top1, agree_top5 (over the 5 shift variants + 5 components) |
  colmass (sum_rows P), hub (rows with this glyph in their top-50) | sim_topk (mean utility to the other 49) |
  ink (glyph pixel mass) | margin_top1 (l192 z gap to the row's best)
Asserts: k=0 views equal the cached fold features; the cell's argmax E equals the EXP192 decode reference.

Stage RANK (no FOLD; CPU, minutes): pointwise gradient-boosted ranker (sklearn HistGradientBoostingClassifier,
target = candidate is the true glyph), arms:
  rr_K{20,50}_mbr      posterior q = softmax(rr logit) over the top-K, MBR argmax_g sum_j q_j U[g, c_j]
  rr_K{20,50}_a{.25,.5,1,2}  fused: L' = L192 + a * median_row_std(L192) * z(rr logit) on the top-K (others at the
                       row's top-K minimum), then the shipped Sinkhorn/MBR decode
Inner = leave-one-source-day-out over the inner cells of the fold (train on the other two days, both mice);
maxmin selection vs the EXP192 decode of the same cell (advance: pooled > 0, both mice >= 0).
Outer = ranker trained on all six inner cells, read once on the two outer cells; paired glyph bootstrap.
Rule 1 pooled over folds 0 and 1. Logs exact-hit rate and top-K recall.

Usage (siclink-bci venv):
  FOLD=0 STAGE=extract python scripts/run_exp197_t2_topk_reranker.py   (then FOLD=1)
  STAGE=rank FOLDS=0,1 python scripts/run_exp197_t2_topk_reranker.py
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("FOLD", "0")

STAGE = os.environ.get("STAGE", "extract")
K_MAX = 50
SHIFTS = [-2, -1, 0, 1, 2]
FEATS = (["e", "e_gap", "e_rank", "logp192", "l192_z", "l192_rank"] + [f"l182_k{k}_z" for k in SHIFTS]
         + ["base_z", "metric_z", "lda_z", "ship_z", "live168_z", "agree_top1", "agree_top5", "colmass", "hub",
            "sim_topk", "ink", "margin_top1"])
OUT_NAME = "exp197_t2_topk_reranker"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e197] {msg}", flush=True)


def rowz(L):
    L = L.astype(np.float32)
    return (L - L.mean(1, keepdims=True)) / np.maximum(L.std(1, keepdims=True), 1e-8)


def rank_of(L, cand):
    """Rank (0 = best) of each candidate within its row of L."""
    v = np.take_along_axis(L, cand, 1)
    return (L[:, None, :] > v[:, :, None]).sum(-1).astype(np.float32) if L.shape[1] <= 64 else \
        np.stack([(L[i][None, :] > v[i][:, None]).sum(1) for i in range(len(L))]).astype(np.float32)


# ----------------------------------------------------------------------------------------------- extract
def extract():
    import torch
    import scripts.run_exp192_t2_window_tta as p192
    import scripts.run_exp122_t2_crossday as r122
    from scripts.run_exp182_t2_lda_self_train import LdaDay, LIVE, MICE, G, e168, np_
    from scripts.exp32_gaussian import add_evidence
    from scripts.run_exp122b_lda_fusion import fuse_np
    from scripts.run_exp151_t2_ridge_identifier import Cfg, build, fuse_t, tens, zrow
    from scripts.run_exp152_t2_identifiers import FOLD
    from siclink.exp121_core.common import RUNS, fold_ctx, kernel_t2
    from siclink.exp121_core.metric import DEV, Metric

    t0 = time.time()
    C = build()
    ids, pix = C["ids"], C["pix"]
    U = np.asarray(C["U2"], np.float32)
    ctx = fold_ctx(FOLD)
    kernel = kernel_t2(FOLD)
    H = tens((kernel["K_tt"] @ kernel["K_inv"]).astype(np.float32))
    G1, G2 = e168.G1, e168.G2
    inkt = pix[ids].reshape(G, 16, 4, 16, 4).mean((2, 4)).reshape(G, -1).astype(np.float32)
    inkt -= inkt.mean(0)
    inkt = tens(16 * inkt / np.maximum(np.linalg.norm(inkt, axis=1, keepdims=True), 1e-8))
    ink_mass = (pix[ids] > 0).mean((1, 2)).astype(np.float32)
    out = RUNS / OUT_NAME / "cells" / f"f{FOLD}"
    out.mkdir(parents=True, exist_ok=True)
    ref = {}
    rp = RUNS / "exp192_t2_window_tta" / f"f{FOLD}" / "REPORT.json"
    if rp.exists():
        r = json.loads(rp.read_text())
        ref = {**{k: v for k, v in r["inner"]["scores"].items() if k.startswith("tta_shift5|")},
               **{f"outer|{m}": r["outer"]["per_arm"][f"tta_shift5|{m}"]["ocf"] for m in MICE}}

    def final_parts(day, L_ship, L_base, lday):
        L_live = e168.selftrain_L(day, L_ship, L_base, U, *LIVE[1:])
        P0, pred0 = e168.mbr(L_live, U)
        rows, labels = e168.pseudo(P0, pred0, p192.RHO)
        return L_live, L_live + p192.ALPHA * add_evidence(L_base, lday.z_st(rows, labels, p192.KAP), None)

    def write_cell(name, Ls, comps):
        L192 = np.mean([Ls[k] for k in SHIFTS], 0).astype(np.float32)
        P, pred = e168.mbr(L192, U)
        E = P @ U.T
        cand = np.argsort(-E, 1)[:, :K_MAX]
        truth = np.arange(G)
        e = np.take_along_axis(E, cand, 1)
        Lz = rowz(L192)
        z_at = lambda M: np.take_along_axis(rowz(M), cand, 1)
        views = [Ls[k] for k in SHIFTS] + list(comps.values())
        top1 = np.stack([v.argmax(1) for v in views], 1)                          # (G, 10)
        top5 = np.stack([np.argsort(-v, 1)[:, :5] for v in views], 1)               # (G, 10, 5)
        agree1 = (top1[:, None, :] == cand[:, :, None]).sum(-1)
        agree5 = (top5[:, None, :, :] == cand[:, :, None, None]).any(-1).sum(-1)
        colmass = P.sum(0)
        hub = np.bincount(cand.ravel(), minlength=G).astype(np.float32)
        Uc = U[cand[:, :, None], cand[:, None, :]]                                  # (G, K, K)
        sim = (Uc.sum(-1) - np.diagonal(Uc, axis1=1, axis2=2)) / (K_MAX - 1)
        lz = np.take_along_axis(Lz, cand, 1)
        F = [e, e - e[:, :1], np.broadcast_to(np.arange(K_MAX, dtype=np.float32), e.shape),
             np.log(np.maximum(np.take_along_axis(P, cand, 1), 1e-30)), lz, rank_of(L192, cand)]
        F += [z_at(Ls[k]) for k in SHIFTS] + [z_at(v) for v in comps.values()]
        F += [agree1, agree5, colmass[cand], hub[cand], sim, ink_mass[cand], lz.max(1, keepdims=True) - lz]
        X = np.stack([np.asarray(f, np.float32) for f in F], -1)
        assert X.shape == (G, K_MAX, len(FEATS))
        rec = {k: float((cand[:, :k] == truth[:, None]).any(1).mean()) for k in (1, 5, 20, 50)}
        np.savez_compressed(out / f"{name}.npz", cand=cand.astype(np.int16), X=X.astype(np.float16),
                            pred=pred.astype(np.int16), feats=np.array(FEATS))
        np.save(out / f"{name}_L192.npy", L192)
        log(f"f{FOLD} {name}: hit {100 * rec[1]:.2f}% recall@5 {100 * rec[5]:.1f} @20 {100 * rec[20]:.1f} "
            f"@50 {100 * rec[50]:.1f} (pred==argmaxE {bool((pred == cand[:, 0]).all())})")
        return pred

    for m in MICE:
        xb = p192.X10Builder(m, ctx)
        for v in range(3):
            src = [d for d in range(3) if d != v]
            L_base = C["LIN"][m][v].detach().cpu().numpy().astype(np.float32)
            Ls, comps = {}, {}
            for k in SHIFTS:
                cfg = Cfg(xb.xs(v, "shift", k), xb.uw[v], v, src, src, H)
                zl = cfg.lz()
                if k == 0:
                    np.testing.assert_allclose(np_(zl), np_(C["ZLIN"][m][v]), atol=2e-3)
                L_ship = fuse_t(C["LIN"][m][v], C["ZIN"][m][v], zl, G1, G2).detach().cpu().numpy().astype(np.float32)
                day = e168.Day(xb.counts(v, "shift", k), src, v, kernel)
                L_live, Ls[k] = final_parts(day, L_ship, L_base, LdaDay(cfg, kernel))
                if k == 0:
                    comps = dict(base=L_base, metric=np_(C["ZIN"][m][v]).astype(np.float32),
                                 lda=np_(zl).astype(np.float32), ship=L_ship, live168=L_live)
            write_cell(f"inner_{m}_v{v}", Ls, comps)
        nets = []
        for seed in r122.SEEDS:
            net = Metric(xb.X0[0].shape[-1] // 10, p_unit=r122.HP["p_unit"], gain_sd=r122.HP["gain_sd"],
                         width=r122.HP["width"], p_res=r122.HP["p_res"]).to(DEV)
            net.load_state_dict(torch.load(r122.CACHE / f"outer_{m}_s{seed}.pt", map_location="cpu",
                                           weights_only=False)["state"])
            nets.append(net.eval())
        L_base = C["LB"][m].astype(np.float32)
        Ls, comps = {}, {}
        for k in SHIFTS:
            ct = Cfg(xb.xs(3, "shift", k), xb.uw[3], 3, [0, 1, 2], [0, 1, 2], H)
            with torch.no_grad():
                ZO = zrow(torch.stack([r122.resid(n, ct, inkt) for n in nets]).mean(0)).cpu().numpy()
            ZL = ct.lz().cpu().numpy()
            if k == 0:
                np.testing.assert_allclose(ZL, np.asarray(C["ZL"][m]), atol=2e-3)
                np.testing.assert_allclose(ZO, np.asarray(C["ZO"][m]), atol=2e-3)
            L_ship = fuse_np(C["LB"][m], ZO, ZL, G1, G2)
            day = e168.Day(xb.counts(3, "shift", k), [0, 1, 2], 3, kernel)
            L_live, Ls[k] = final_parts(day, L_ship, L_base, LdaDay(ct, kernel))
            if k == 0:
                comps = dict(base=L_base, metric=ZO.astype(np.float32), lda=ZL.astype(np.float32), ship=L_ship,
                             live168=L_live)
        write_cell(f"outer_{m}", Ls, comps)
    (out / "ref192.json").write_text(json.dumps(ref, indent=1))
    log(f"f{FOLD} extract done ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    if STAGE == "extract":
        extract()
    else:
        from scripts.exp197_rank import rank_main
        rank_main()
