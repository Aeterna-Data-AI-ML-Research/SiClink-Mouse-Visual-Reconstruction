"""EXP199 — T3 listwise reranker v2 on top of the shipped exp69 + exp70 stack.

Stage EXTRACT (FOLD=f): CV blocks = mouse x train session (held-out repeat 4 queries, all 2,408 seen glyphs; the
EXP166/EXP186 harness). Control = shipped exp70 `revised` (EXP166 cache, asserted equal to the exp70 decode).
Top-50 candidates per row by shipped expected utility E = revised @ utility.T, with features:
  e, e_gap, e_rank | log revised (exp70), its row z and rank | exp69 KRR/view base posterior (log, z, rank) |
  exp69 Retriever posterior (log, z, rank; retrained with the shipped seed -- not bit-exact any more, used as a
  feature only) | EXP186 fine-time LL, EXP187 cross-mouse latent, EXP188 stroke LL (row z, rank) |
  agree_top1 / agree_top5 over the six evidence views | colmass (sum of revised over rows), hub, sim_topk
  (mean utility to the other 49), ink, margin to the row's best revised z.
Stage RANK: pointwise HistGradientBoostingClassifier (target = true glyph). Fold 0 = selection: leave one
session out (train on the other two sessions, both mice), arms as EXP197 (argmax / MBR over top-K / fused
log(revised) + a * z(rr) at K 20, 50); maxmin over mice vs control, advance if pooled > 0 and both mice >= 0.
Fold 1 = one read of the selected arm (leave-one-session-out again; all arms logged). Rule 1 over both folds.
Logs exact-hit rate and the truth-rank distribution.

Usage: FOLD=0 STAGE=extract python scripts/run_exp199_t3_reranker_v2.py (then FOLD=1); STAGE=rank ...
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

STAGE = os.environ.get("STAGE", "extract")
FOLD = int(os.environ.get("FOLD", "0"))
K_MAX = 50
VIEWS = ["rev", "base", "ret", "t186", "t187", "t188"]
FEATS = (["e", "e_gap", "e_rank"] + [f"{v}_{s}" for v in VIEWS for s in ("z", "rank")] + ["rev_log", "base_log", "ret_log"]
         + ["agree_top1", "agree_top5", "colmass", "hub", "sim_topk", "ink", "margin_top1"])
OUT_NAME = "exp199_t3_reranker_v2"
G_SRC = os.environ.get("G_SRC", "t188")          # t188 (EXP188 stroke LL) or smap (run_t3_stroke_map MLP)
M200 = int(os.environ.get("M200", "20"))
G_SUF = "_g200" if G_SRC == "t188" else f"_gmap{M200}"
FEATS200 = ["s_z", "s_rank", "s_gap", "rev_top1p", "rev_entropy", "rev_z", "rev_rank", "base_z", "ret_z", "ret_rank",
            "t186_z", "t187_z", "u_top5_mean", "u_top5_max", "ink", "hub"]
MICE = ("mice1", "mice2")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e199] {msg}", flush=True)


def rowz(L):
    L = L.astype(np.float32)
    return (L - L.mean(1, keepdims=True)) / np.maximum(L.std(1, keepdims=True), 1e-8)


def rank_of(L, cand):
    v = np.take_along_axis(L, cand, 1)
    return np.stack([(L[i][None, :] > v[i][:, None]).sum(1) for i in range(len(L))]).astype(np.float32)


def extract():
    import torch
    from scripts.run_exp166_t3_hungarian import (CACHE as C166, EXP70, N_SEEN, block_inputs, decode_mbr,
                                                 fold_context, mouse_raw, shipped_seed)
    from scripts.exp70_union_reranker import RUNS, posterior, train_model
    import scripts.run_exp186_t3_fine_time as t186
    import scripts.run_exp187_t3_cross_mouse as t187
    import scripts.run_exp188_t3_stroke_ll as t188

    t0 = time.time()
    ctx = fold_context(FOLD)
    n, ids, Ut = ctx["n"], ctx["ids"], ctx["utility"]
    assert n == N_SEEN
    ink = (ctx["pix"][ids] > 0).mean((1, 2)).astype(np.float32)
    out = RUNS / OUT_NAME / "cells" / f"f{FOLD}"
    out.mkdir(parents=True, exist_ok=True)
    for mouse in MICE:
        with np.load(C166 / f"revised_f{FOLD}_{mouse}.npz") as z:
            revised = z["revised"].astype(np.float32)
        raw, train = mouse_raw(ctx, mouse)
        net, _ = train_model(train, ctx["kernel"], ctx["ink"], shipped_seed(FOLD, mouse))
        bl = block_inputs(ctx, raw, train)
        terms = {"t186": t186.term_fn(ctx, mouse), "t187": t187.term_fn(ctx, mouse), "t188": t188.term_fn(ctx, mouse)}
        if G_SRC == "smap":
            import scripts.run_t3_stroke_map as sm
            maps = t188.components(ctx["pix"][ids]).astype(np.float32)
            smi, smq = sm.spike_inputs(*mouse_raw(ctx, mouse)[::-1])
            snet = sm.StrokeMap(smi[0].shape[-1])
            snet.load_state_dict(torch.load(sm.OUT / f"model_f{FOLD}_{mouse}.pt", map_location="cpu", weights_only=True)["model"])
            snet.eval()
            terms["smap"] = [np.log(np.maximum(sm.stroke_posterior(snet, smq[j], j, maps), 1e-30)) for j in range(3)]
        log(f"f{FOLD} {mouse}: terms ready ({time.time() - t0:.0f}s)")
        preds = []
        for j, (q, g, base) in enumerate(bl):
            with torch.no_grad():
                ret = posterior(net(q, g, ctx["ink"]).numpy(), .36)
            R = revised[j]
            E = R @ Ut.T
            pred = E.argmax(1)
            preds.append(pred)
            cand = np.argsort(-E, 1)[:, :K_MAX]
            e = np.take_along_axis(E, cand, 1)
            V = {"rev": np.log(np.maximum(R, 1e-30)), "base": np.log(np.maximum(base, 1e-30)),
                 "ret": np.log(np.maximum(ret, 1e-30)), **{k: terms[k][j] for k in terms}}
            F = [e, e - e[:, :1], np.broadcast_to(np.arange(K_MAX, dtype=np.float32), e.shape)]
            for v in VIEWS:
                F += [np.take_along_axis(rowz(V[v]), cand, 1), rank_of(V[v], cand)]
            F += [np.take_along_axis(V[v], cand, 1) for v in ("rev", "base", "ret")]
            top1 = np.stack([V[v].argmax(1) for v in VIEWS], 1)
            top5 = np.stack([np.argsort(-V[v], 1)[:, :5] for v in VIEWS], 1)
            agree1 = (top1[:, None, :] == cand[:, :, None]).sum(-1)
            agree5 = (top5[:, None, :, :] == cand[:, :, None, None]).any(-1).sum(-1)
            Uc = Ut[cand[:, :, None], cand[:, None, :]]
            sim = (Uc.sum(-1) - np.diagonal(Uc, axis1=1, axis2=2)) / (K_MAX - 1)
            rz = np.take_along_axis(rowz(V["rev"]), cand, 1)
            F += [agree1, agree5, R.sum(0)[cand], np.bincount(cand.ravel(), minlength=n)[cand].astype(np.float32),
                  sim, ink[cand], rz.max(1, keepdims=True) - rz]
            X = np.stack([np.asarray(x, np.float32) for x in F], -1)
            assert X.shape == (n, K_MAX, len(FEATS)), X.shape
            truth = np.arange(n)
            rec = {k: float((cand[:, :k] == truth[:, None]).any(1).mean()) for k in (1, 5, 20, 50)}
            # ---- EXP200 gate candidates: stroke (EXP188) top glyphs outside exp70's top 100 (by revised)
            in100 = np.zeros((n, n), bool)
            in100[np.arange(n)[:, None], np.argsort(-R, 1)[:, :100]] = True
            sorder = np.argsort(-V[G_SRC], 1)[:, :100 + M200]
            keep = ~np.take_along_axis(in100, sorder, 1)
            c200 = np.stack([row[k][:M200] for row, k in zip(sorder, keep)])
            assert c200.shape == (n, M200)
            sz = rowz(V[G_SRC])
            s_at = np.take_along_axis(sz, c200, 1)
            assert s_at.shape == (n, M200)
            top5 = np.argsort(-R, 1)[:, :5]
            U5 = Ut[c200[:, :, None], top5[:, None, :]]                            # (n, M, 5)
            Rp = np.maximum(R, 1e-30)
            ent = -(Rp * np.log(Rp)).sum(1, keepdims=True)
            G2 = [s_at, rank_of(V[G_SRC], c200), sz.max(1, keepdims=True) - s_at,
                  np.broadcast_to(R.max(1, keepdims=True), s_at.shape), np.broadcast_to(ent, s_at.shape),
                  np.take_along_axis(rowz(V["rev"]), c200, 1), rank_of(V["rev"], c200),
                  np.take_along_axis(rowz(V["base"]), c200, 1), np.take_along_axis(rowz(V["ret"]), c200, 1),
                  rank_of(V["ret"], c200), np.take_along_axis(rowz(V["t186"]), c200, 1),
                  np.take_along_axis(rowz(V["t187"]), c200, 1) if G_SRC == "t188" else np.take_along_axis(rowz(V["t188"]), c200, 1), U5.mean(-1), U5.max(-1), ink[c200],
                  np.bincount(c200.ravel(), minlength=n)[c200].astype(np.float32)]
            X200 = np.stack([np.asarray(x, np.float32) for x in G2], -1)
            assert X200.shape == (n, M200, len(FEATS200))
            ceil = float((c200 == truth[:, None]).any(1).mean())
            out100 = float((~in100[truth, truth]).mean())
            np.savez_compressed(out / f"{mouse}_b{j}{G_SUF}.npz", cand=c200.astype(np.int16), X=X200.astype(np.float16),
                                feats=np.array(FEATS200))
            log(f"f{FOLD} {mouse} block {j}: EXP200 truth outside exp70 top100 {100 * out100:.1f}%, "
                f"of all rows caught by stroke top-{M200} outside top100 {100 * ceil:.2f}%")
            if G_SRC == "t188":
              np.savez_compressed(out / f"{mouse}_b{j}.npz", cand=cand.astype(np.int16), X=X.astype(np.float16),
                                pred=pred.astype(np.int16), R=R.astype(np.float16), feats=np.array(FEATS))
            log(f"f{FOLD} {mouse} block {j}: hit {100 * rec[1]:.2f}% recall@5 {100 * rec[5]:.1f} @20 {100 * rec[20]:.1f} "
                f"@50 {100 * rec[50]:.1f}")
        with np.load(EXP70 / f"f{FOLD}_{mouse}.npz") as z:
            np.testing.assert_array_equal(ids[np.concatenate(preds)], z["pred"])
        log(f"f{FOLD} {mouse}: control == shipped exp70 decode ({time.time() - t0:.0f}s)")
    log(f"f{FOLD} extract done ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    if STAGE == "extract":
        extract()
    else:
        from scripts.exp199_rank import rank_main
        rank_main()
