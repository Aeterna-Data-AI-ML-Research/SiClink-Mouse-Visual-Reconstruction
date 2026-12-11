"""EXP198 — T2 view-model seed ensemble pushed through the full live EXP192 pipeline.

New evidence: more seeds of the EXP122 outer metric view nets (the T2_1 metric view; shipped = 5 seeds 0..4).
Extra seeds 5..14 are trained with the exact EXP122 recipe (same 3-day LODO configs over s1..s3, locked inner
epoch E*, same HP; held-out day never used) and cached in .cache_tmp/exp198_t2_seeds/f{FOLD}/.
ZO = zrow(mean resid over the seed set) -> EXP122B fuse -> EXP168 self-train -> EXP182 LDA self-train ->
EXP192 window TTA (mean over shifts -2..2) -> shipped Sinkhorn/MBR decode. Everything else frozen.

Pre-registered (no selection): primary arm s7 = seeds 0..6 (the coordinator's "2 extra seeds").
Diagnostic only (not gated): s15 = seeds 0..14.
Control = the same pipeline with seeds 0..4, asserted equal to the EXP192 outer report score per mouse.
There is no inner stage: the arm is fixed in advance, so there is nothing to select.
Gate (f0+f1): pooled delta > 0, z >= 1.5, worst mouse >= -0.5, each fold > 0. If it passes, confirm on f2/f3 with
the same fixed arm before calling it a win. Local only. ALLOW_KAGGLE_SUBMIT = False.
Usage: FOLD=0 python scripts/run_exp198_t2_seed_ensemble.py ; then STAGE=gate FOLDS=0,1 ...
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

STAGE = os.environ.get("STAGE", "run")
SHIFTS = [-2, -1, 0, 1, 2]
ARMS = {"ctrl": range(5), "s7": range(7), "s15": range(15)}
OUT_NAME = "exp198_t2_seed_ensemble"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e198] {msg}", flush=True)


def run():
    import torch
    import scripts.run_exp192_t2_window_tta as p192
    import scripts.run_exp122_t2_crossday as r122
    from scripts.run_exp182_t2_lda_self_train import LdaDay, LIVE, MICE, G, e168, np_  # noqa: F401
    from scripts.exp32_gaussian import add_evidence
    from scripts.run_exp122b_lda_fusion import fuse_np
    from scripts.run_exp151_t2_ridge_identifier import Cfg, build, tens, zrow
    from scripts.run_exp152_t2_identifiers import FOLD
    from siclink.exp121_core.common import (MASTER, RUNS, build_x10, exact_png, fold_ctx, kernel_t2, load_train,
                                            make_memo, util_t2)
    from siclink.exp121_core.metric import DEV, Metric, neighbour_targets
    from siclink.exp95_s1.hooks import split_half_reliability, unit_w_dead

    t0 = time.time()
    C = build()
    ids, pix = C["ids"], C["pix"]
    U = np.asarray(C["U2"], np.float32)
    ctx = fold_ctx(FOLD)
    kernel = kernel_t2(FOLD)
    H = tens((kernel["K_tt"] @ kernel["K_inv"]).astype(np.float32))
    nb = neighbour_targets(util_t2(FOLD))
    inkt = pix[ids].reshape(G, 16, 4, 16, 4).mean((2, 4)).reshape(G, -1).astype(np.float32)
    inkt -= inkt.mean(0)
    inkt = tens(16 * inkt / np.maximum(np.linalg.norm(inkt, axis=1, keepdims=True), 1e-8))
    memo = make_memo(f"t2_f{FOLD}_run2b", [MASTER / f"memo_t2_f{FOLD}_run2.npz"])
    ref = json.loads((RUNS / "exp192_t2_window_tta" / f"f{FOLD}" / "REPORT.json").read_text())
    ref = {m: ref["outer"]["per_arm"][f"tta_shift5|{m}"]["ocf"] for m in MICE}
    cache = ROOT / ".cache_tmp" / "exp198_t2_seeds" / f"f{FOLD}"
    cache.mkdir(parents=True, exist_ok=True)
    out = RUNS / OUT_NAME
    out.mkdir(parents=True, exist_ok=True)
    rep = dict(experiment="EXP198_T2_SEED_ENSEMBLE", fold=FOLD, arms={k: list(v) for k, v in ARMS.items()},
               primary="s7", ALLOW_KAGGLE_SUBMIT=False, mice={})
    vec = {}
    held = ctx["heldout_session"]
    for m in MICE:
        # ---- training inputs, exactly as EXP122 (scripts/run_exp122_t2_crossday.py)
        X, _ = build_x10(m, ctx, [0, 1, 2, 3], "r0123")
        X = [x.reshape(G, 4, -1) for x in X]
        sd = [x.std((0, 1)) for x in X]
        sref = np.mean(sd[:3], 0)
        X = [tens((x / np.maximum(s, 1e-6) * sref).astype(np.float32)) for x, s in zip(X, sd)]
        Uu = X[0].shape[-1] // 10
        uw = [unit_w_dead(split_half_reliability(load_train(m, s)[0][ids].astype(np.float32)), 0.25)
              for s in [*ctx["train_sessions"], held]]
        e_star = torch.load(r122.CACHE / f"inner_{m}.pt", map_location="cpu", weights_only=False)["e_star"]
        cfgs = [Cfg(X, uw[d], d, [s for s in range(3) if s != d], [0, 1, 2], H) for d in range(3)]
        assert all(3 not in c.sources and c.target != 3 for c in cfgs)
        nets, losses = [], {}
        for seed in range(15):
            ck = (r122.CACHE if seed < 5 else cache) / f"outer_{m}_s{seed}.pt"
            net = Metric(Uu, p_unit=r122.HP["p_unit"], gain_sd=r122.HP["gain_sd"], width=r122.HP["width"],
                         p_res=r122.HP["p_res"]).to(DEV)
            if ck.exists():
                blob = torch.load(ck, map_location="cpu", weights_only=False)
                net.load_state_dict(blob["state"])
                hist = blob["hist"]
            else:
                net, hist, _ = r122.train(cfgs, Uu, seed, e_star, inkt, nb)
                torch.save(dict(state=net.state_dict(), hist=hist), ck)
                log(f"f{FOLD} {m} seed {seed}: loss {hist[0]:.3f}->{hist[-1]:.3f} ({(time.time() - t0) / 60:.1f} min)")
            assert hist[-1] < hist[0]
            losses[seed] = [float(hist[0]), float(hist[-1])]
            nets.append(net.eval())
        n_par = sum(p.numel() for p in nets[0].parameters())
        assert n_par >= 300_000, n_par
        # ---- evaluation through the live EXP192 pipeline (as scripts/run_exp197_t2_topk_reranker.py outer)
        xb = p192.X10Builder(m, ctx)
        L_base = C["LB"][m].astype(np.float32)
        Ls = {a: {} for a in ARMS}
        for k in SHIFTS:
            ct = Cfg(xb.xs(3, "shift", k), xb.uw[3], 3, [0, 1, 2], [0, 1, 2], H)
            with torch.no_grad():
                R = torch.stack([r122.resid(n, ct, inkt) for n in nets])
            ZL = ct.lz().cpu().numpy()
            day = e168.Day(xb.counts(3, "shift", k), [0, 1, 2], 3, kernel)
            for a, seeds in ARMS.items():
                ZO = zrow(R[list(seeds)].mean(0)).cpu().numpy()
                if k == 0 and a == "ctrl":
                    np.testing.assert_allclose(ZO, np.asarray(C["ZO"][m]), atol=2e-3)
                L_ship = fuse_np(C["LB"][m], ZO, ZL, e168.G1, e168.G2)
                L_live = e168.selftrain_L(day, L_ship, L_base, U, *LIVE[1:])
                P0, pred0 = e168.mbr(L_live, U)
                rows, labels = e168.pseudo(P0, pred0, p192.RHO)
                Ls[a][k] = L_live + p192.ALPHA * add_evidence(L_base, LdaDay(ct, kernel).z_st(rows, labels, p192.KAP), None)
        res = {}
        for a in ARMS:
            pred = e168.mbr(np.mean([Ls[a][k] for k in SHIFTS], 0).astype(np.float32), U)[1]
            s = np.asarray(exact_png(ids[pred], ids, pix, memo, n_workers=3), np.float64)
            vec[(m, a)] = s
            res[a] = dict(ocf=float(s.mean()), hit=float((pred == np.arange(G)).mean()))
        assert abs(res["ctrl"]["ocf"] - ref[m]) < 1e-3, (m, res["ctrl"]["ocf"], ref[m])
        rep["mice"][m] = dict(res=res, losses=losses, params=n_par, e_star=e_star)
        log(f"f{FOLD} {m}: " + " ".join(f"{a} {res[a]['ocf']:.3f} ({res[a]['ocf'] - res['ctrl']['ocf']:+.3f})/hit "
                                        f"{100 * res[a]['hit']:.2f}%" for a in ARMS))
    np.savez_compressed(out / f"outer_f{FOLD}.npz", **{f"{m}_{a}": v for (m, a), v in vec.items()})
    rep["wall_min"] = round((time.time() - t0) / 60, 1)
    (out / f"REPORT_f{FOLD}.json").write_text(json.dumps(rep, indent=1))
    log(f"f{FOLD} done ({rep['wall_min']} min)")


def gate():
    from siclink.paired_gate import paired_sample_bootstrap_z
    folds = [int(x) for x in os.environ.get("FOLDS", "0,1").split(",")]
    out = ROOT / "runs" / OUT_NAME
    z = {f: np.load(out / f"outer_f{f}.npz") for f in folds}
    MICE = ("mice1", "mice2")
    res = {}
    for a in ("s7", "s15"):
        c = np.concatenate([z[f][f"{m}_{a}"] for f in folds for m in MICE])
        b = np.concatenate([z[f][f"{m}_ctrl"] for f in folds for m in MICE])
        per = {f"f{f}|{m}": float((z[f][f"{m}_{a}"] - z[f][f"{m}_ctrl"]).mean()) for f in folds for m in MICE}
        fold_d = {f: float(np.mean([per[f"f{f}|{m}"] for m in MICE])) for f in folds}
        pz = paired_sample_bootstrap_z(c, b, seed=198)
        res[a] = dict(pooled=float((c - b).mean()), z=pz.get("z"), per_cell=per, per_fold=fold_d)
        res[a]["pass"] = bool(res[a]["pooled"] > 0 and (pz.get("z") or 0) >= 1.5 and min(per.values()) >= -0.5
                              and min(fold_d.values()) > 0)
        log(f"gate {a} folds {folds}: {res[a]}")
    (out / f"GATE_f{''.join(map(str, folds))}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    run() if STAGE == "run" else gate()
