"""EXP148 — T2 per-mouse LDA-fusion weight and temperature (Codex H5, restricted, fold 0).

Protocol (post-consult .cache_tmp/exp148_consult/answer.md):
  * Metric weight g1 fixed at the shipped locked value; choose (g2, tau) PER MOUSE on the three
    INNER leave-one-day-out folds only (outer held-out day never read for selection).
  * Candidate grid: g2 in {0.35, 0.50, 0.75}, tau in {0.17, 0.24}. Ties -> shipped (g2*, tau*).
  * Preflight (must hold, else abort): inner pooled utility at the shipped setting reproduces the
    REPORT_B inner_fast_boosted value; outer predictions at the shipped setting reproduce
    .cache_tmp/exp122b_lda_fusion/f0/pred_T2_1_boosted_lda_{mouse}.npy with 0 mismatches.
  * Outer: exact PNG-parity OCF on all 2408 glyphs per mouse, paired against the shipped predictions.
    PASS only if mean gain >= +0.30 AND each mouse >= -0.15. Otherwise KILL (no second fold).

Usage: python scripts/run_exp148_t2_per_mouse_lda.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scripts.run_exp122_t2_crossday as r122  # noqa: E402
from scripts.exp32_expected_ocf import posterior  # noqa: E402
from scripts.run_exp122b_lda_fusion import fuse_np  # noqa: E402
from siclink.exp121_core.common import (MASTER, MICE, ROOT as PROOT, RUNS, build_x10, exact_png, fold_ctx,  # noqa: E402
                                        kernel_t2, load_train, make_memo, util_t2)
from siclink.exp121_core.metric import DEV, Metric  # noqa: E402
from siclink.exp95_s1.hooks import split_half_reliability, unit_w_dead  # noqa: E402

import os  # noqa: E402

# exp122 reads FOLD from the environment at import time; keep both in sync.
FOLD = int(os.environ.get("FOLD", "0"))
assert int(r122.FOLD) == FOLD, "FOLD env must match exp122 module fold"
G = 2408
OUT = RUNS / "exp148_t2_per_mouse_lda" / f"f{FOLD}"
CACHE = PROOT / f".cache_tmp/exp122b_lda_fusion/f{FOLD}"
G2_GRID = (0.35, 0.50, 0.75, 1.0)  # 1.0 added: fold-1 shipped g2 sits at the locked ceiling
TAU_GRID = (0.17, 0.24)
PASS_MEAN, PASS_FLOOR = 0.30, -0.15

tens, zrow, Cfg, posterior_t, fastu = r122.tens, r122.zrow, r122.Cfg, r122.posterior_t, r122.fastu


def fuse_t(L, z1, z2, g1, g2):
    return L + (g1 * z1 + g2 * z2) * L.std(1, keepdim=True)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e148] {msg}", flush=True)


def build():
    """Verbatim setup from run_exp122b_lda_fusion.main (no grid, no outer scoring)."""
    ctx = fold_ctx(FOLD)
    ids, pix, held, train_sessions = ctx["ids"], ctx["pix"], ctx["heldout_session"], ctx["train_sessions"]
    assert held not in train_sessions and len(train_sessions) == 3
    U2 = util_t2(FOLD)
    Ut = tens(U2)
    memo = make_memo(f"t2_f{FOLD}_run2b", [MASTER / f"memo_t2_f{FOLD}_run2.npz"])
    kernel = kernel_t2(FOLD)
    H = tens((kernel["K_tt"] @ kernel["K_inv"]).astype(np.float32))
    ink = pix[ids].reshape(G, 16, 4, 16, 4).mean((2, 4)).reshape(G, -1).astype(np.float32)
    ink -= ink.mean(0)
    ink = tens(16 * ink / np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8))
    ZO, ZL, ZIN, ZLIN, LIN, LB = {}, {}, {}, {}, {}, {}
    for mouse in MICE:
        X, _ = build_x10(mouse, ctx, [0, 1, 2, 3], "r0123")
        X = [x.reshape(G, 4, -1) for x in X]
        sd = [x.std((0, 1)) for x in X]
        ref = np.mean(sd[:3], 0)
        X = [tens((x / np.maximum(s, 1e-6) * ref).astype(np.float32)) for x, s in zip(X, sd)]
        Uu = X[0].shape[-1] // 10
        uw = [unit_w_dead(split_half_reliability(load_train(mouse, s)[0][ids].astype(np.float32)), 0.25)
              for s in [*train_sessions, held]]
        zl = []
        for v in range(3):
            a, b = [d for d in range(3) if d != v]
            zl.append(Cfg(X, uw[v], v, [a, b], [a, b], H).lz())
        ZLIN[mouse] = torch.stack(zl)
        ZIN[mouse] = torch.load(r122.CACHE / f"inner_{mouse}.pt", map_location="cpu", weights_only=False)["Z"].to(DEV)
        LIN[mouse] = torch.stack([tens(np.load(MASTER / f"t2_inner_f{FOLD}_{mouse}_v{v}.npy")) for v in range(3)])
        ct = Cfg(X, uw[3], 3, [0, 1, 2], [0, 1, 2], H)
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
        log(f"built {mouse}")
    return dict(ids=ids, pix=pix, memo=memo, U2=U2, Ut=Ut, ZO=ZO, ZL=ZL, ZIN=ZIN, ZLIN=ZLIN, LIN=LIN, LB=LB)


def inner_day_scores(C, mouse, g1, g2, t):
    out = []
    for v in range(3):
        L = fuse_t(C["LIN"][mouse][v], C["ZIN"][mouse][v], C["ZLIN"][mouse][v], g1, g2)
        out.append(float(fastu(C["Ut"], (posterior_t(L, t) @ C["Ut"].T).argmax(-1))))
    return out


def main():
    t0 = time.time()
    rb = json.loads((RUNS / "exp122_t2_crossday" / f"REPORT_B_f{FOLD}.json").read_text())
    il = rb["inner_lock"]
    g1, g2_ship, t_ship = il["gamma_star"], il["gamma2_star"], il["tau_star"]
    log(f"shipped locks: g1={g1} g2={g2_ship} tau={t_ship}")
    C = build()
    OUT.mkdir(parents=True, exist_ok=True)

    # Preflight 1: inner pooled utility at the shipped setting.
    pooled = float(np.mean([np.mean(inner_day_scores(C, m, g1, g2_ship, t_ship)) for m in MICE]))
    log(f"inner pooled shipped = {pooled:.5f} (report {il['inner_fast_boosted']:.5f})")
    assert abs(pooled - il["inner_fast_boosted"]) < 1e-3, "inner preflight failed"

    # Per-mouse selection on inner folds only.
    select = {}
    inner_table = {}
    for m in MICE:
        table = {}
        for g2 in G2_GRID:
            for t in TAU_GRID:
                days = inner_day_scores(C, m, g1, g2, t)
                table[(g2, t)] = days
        mean = {k: float(np.mean(v)) for k, v in table.items()}
        ship_key = (g2_ship, t_ship)
        best = max(mean, key=lambda k: (mean[k], k == ship_key))
        select[m] = best
        inner_table[m] = {f"g2={k[0]:g}_t={k[1]:g}": dict(mean=mean[k], days=table[k]) for k in table}
        log(f"{m}: inner best g2={best[0]} tau={best[1]} (mean {mean[best]:.3f}; shipped {mean[ship_key]:.3f})")

    # Preflight 2: outer reproduction of the shipped predictions (0 mismatches).
    ship_ref = {}
    for m in MICE:
        L = fuse_np(C["LB"][m], C["ZO"][m], C["ZL"][m], g1, g2_ship)
        pred = (posterior(L, t_ship) @ C["U2"].T).argmax(1)
        ref = np.load(CACHE / f"pred_T2_1_boosted_lda_{m}.npy")
        mism = int((pred != ref).sum())
        log(f"{m}: outer shipped reproduction mismatches = {mism}")
        assert mism == 0, f"outer preflight failed on {m}"
        ship_ref[m] = pred

    # Outer: candidate per-mouse settings, one evaluation, no reselection.
    result = dict(fold=FOLD, shipped=dict(g1=g1, g2=g2_ship, tau=t_ship), selected={m: dict(g2=select[m][0], tau=select[m][1]) for m in MICE},
                  inner=inner_table)
    gains, per = [], {}
    for m in MICE:
        g2c, tc = select[m]
        if (g2c, tc) == (g2_ship, t_ship):
            result.setdefault("note", {})[m] = "selected equals shipped; gain 0 by construction"
            per[m] = dict(ocf_ship=None, ocf_cand=None, gain=0.0)
            gains.append(0.0)
            continue
        L = fuse_np(C["LB"][m], C["ZO"][m], C["ZL"][m], g1, g2c)
        pred = (posterior(L, tc) @ C["U2"].T).argmax(1)
        s_ship = exact_png(C["ids"][ship_ref[m]], C["ids"], C["pix"], C["memo"])
        s_cand = exact_png(C["ids"][pred], C["ids"], C["pix"], C["memo"])
        gain = float((s_cand - s_ship).mean())
        per[m] = dict(ocf_ship=float(s_ship.mean()), ocf_cand=float(s_cand.mean()), gain=gain,
                      pred_changes=int((pred != ship_ref[m]).sum()))
        gains.append(gain)
        log(f"{m}: shipped {s_ship.mean():.4f} candidate {s_cand.mean():.4f} gain {gain:+.4f}")
    mean_gain = float(np.mean(gains))
    passed = bool(mean_gain >= PASS_MEAN and min(gains) >= PASS_FLOOR)
    result.update(per_mouse=per, mean_gain=mean_gain, floor_ok=bool(min(gains) >= PASS_FLOOR),
                  verdict="PASS_TO_TWO_FOLD" if passed else "KILL", wall_s=time.time() - t0)
    (OUT / "REPORT.json").write_text(json.dumps(result, indent=2, default=float))
    log(json.dumps({k: result[k] for k in ("selected", "per_mouse", "mean_gain", "verdict")}, default=float))


if __name__ == "__main__":
    main()
