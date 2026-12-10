"""EXP196 — pre-registered confirm of T2 tta_grid15 vs live EXP192 (tta_shift5) on folds 2 and 3.

Registration: reports/exp196_t2_grid15_confirm_2026-12-10.md (committed before this run).
One outer read per fold, no inner stage, no selection. Machinery: scripts/run_exp195b_t2_wide_tta.py outer path.
ctrl = k -2..2 (w 0); cand = k -2..2 x w -1..1; equal weights; shipped EXP168 -> EXP182 -> MBR decode.

Usage (siclink-bci venv): FOLD=2 python scripts/run_exp196_t2_grid15_confirm.py   (then FOLD=3; then SUMMARY=1)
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
os.environ.setdefault("FOLD", "2")

import scripts.run_exp195b_t2_wide_tta as b195  # noqa: E402
import scripts.run_exp192_t2_window_tta as p192  # noqa: E402
import scripts.run_exp122_t2_crossday as r122  # noqa: E402
from scripts.run_exp182_t2_lda_self_train import LdaDay, MICE, G, e168  # noqa: E402
from scripts.run_exp122b_lda_fusion import fuse_np  # noqa: E402
from scripts.run_exp151_t2_ridge_identifier import Cfg, build, tens, zrow  # noqa: E402
from scripts.run_exp152_t2_identifiers import FOLD  # noqa: E402
from siclink.exp121_core.common import RUNS, exact_png, fold_ctx, kernel_t2  # noqa: E402
from siclink.exp121_core.metric import DEV, Metric  # noqa: E402
from siclink.paired_gate import paired_sample_bootstrap_z  # noqa: E402

SH5, WID = [-2, -1, 0, 1, 2], [-1, 0, 1]
ARMS = {"exp182_k0": [(0, 0)], "ctrl": [(k, 0) for k in SH5], "cand": [(k, w) for k in SH5 for w in WID]}
VARIANTS = sorted({v for vs in ARMS.values() for v in vs})
OUT = RUNS / "exp196_t2_grid15_confirm"
N_WORKERS = int(os.environ.get("N_WORKERS", "3"))
SEED = 196


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e196] {msg}", flush=True)


def run_fold():
    assert FOLD in (2, 3), "EXP196 is registered on folds 2 and 3 only"
    t0 = time.time()
    C = build()
    ids, pix, memo = C["ids"], C["pix"], C["memo"]
    U = np.asarray(C["U2"], np.float32)
    ctx = fold_ctx(FOLD)
    kernel = kernel_t2(FOLD)
    H = tens((kernel["K_tt"] @ kernel["K_inv"]).astype(np.float32))
    G1, G2 = e168.G1, e168.G2
    ink = pix[ids].reshape(G, 16, 4, 16, 4).mean((2, 4)).reshape(G, -1).astype(np.float32)
    ink -= ink.mean(0)
    ink = tens(16 * ink / np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8))
    truth = np.arange(G)
    out = dict(fold=FOLD, heldout=ctx["heldout_session"], per_arm={}, variant_hit={})
    vec = {a: {} for a in ARMS}
    for m in MICE:
        xb = b195.Builder(m, ctx)
        L_base = C["LB"][m].astype(np.float32)
        nets = []
        for seed in r122.SEEDS:
            net = Metric(xb.X0[0].shape[-1] // 10, p_unit=r122.HP["p_unit"], gain_sd=r122.HP["gain_sd"],
                         width=r122.HP["width"], p_res=r122.HP["p_res"]).to(DEV)
            net.load_state_dict(torch.load(r122.CACHE / f"outer_{m}_s{seed}.pt", map_location="cpu",
                                           weights_only=False)["state"])
            nets.append(net.eval())
        Ls = {}
        for k, w in VARIANTS:
            ct = Cfg(xb.xsv(3, k, w), xb.uw[3], 3, [0, 1, 2], [0, 1, 2], H)
            with torch.no_grad():
                ZO = zrow(torch.stack([r122.resid(n, ct, ink) for n in nets]).mean(0)).cpu().numpy()
            ZL = ct.lz().cpu().numpy()
            if (k, w) == (0, 0):
                np.testing.assert_allclose(ZL, np.asarray(C["ZL"][m]), atol=2e-3)
                np.testing.assert_allclose(ZO, np.asarray(C["ZO"][m]), atol=2e-3)
            L_ship = fuse_np(C["LB"][m], ZO, ZL, G1, G2)
            day = e168.Day(xb.countsv(3, k, w), [0, 1, 2], 3, kernel)
            Ls[(k, w)] = p192.final_L(day, L_ship, L_base, LdaDay(ct, kernel), U)
            out["variant_hit"][f"k{k}w{w}|{m}"] = float((e168.mbr(Ls[(k, w)], U)[1] == truth).mean())
        for arm, vs in ARMS.items():
            p = e168.mbr(np.mean([Ls[v] for v in vs], 0).astype(np.float32), U)[1]
            s = np.asarray(exact_png(ids[p], ids, pix, memo, n_workers=N_WORKERS), np.float64)
            vec[arm][m] = s
            out["per_arm"][f"{arm}|{m}"] = dict(ocf=float(s.mean()), hit=float((p == truth).mean()))
        log(f"f{FOLD} {m}: " + " ".join(f"{a} {out['per_arm'][f'{a}|{m}']['ocf']:.4f}/hit "
                                        f"{100 * out['per_arm'][f'{a}|{m}']['hit']:.2f}%" for a in ARMS))
    d = {m: out["per_arm"][f"cand|{m}"]["ocf"] - out["per_arm"][f"ctrl|{m}"]["ocf"] for m in MICE}
    cat = lambda a: np.concatenate([vec[a][m] for m in MICE])
    out["cand_vs_ctrl"] = dict(per_mouse=d, both=float(np.mean(list(d.values()))),
                               **paired_sample_bootstrap_z(cat("cand"), cat("ctrl"), seed=SEED))
    out["wall_s"] = time.time() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"f{FOLD}.json").write_text(json.dumps(out, indent=2, default=float))
    np.savez_compressed(OUT / f"f{FOLD}_per_sample.npz", **{f"{a}_{m}": vec[a][m] for a in ARMS for m in MICE})
    log(f"f{FOLD} cand vs ctrl: {out['cand_vs_ctrl']['both']:+.4f} {d} z {out['cand_vs_ctrl'].get('z', 0):.2f} "
        f"({out['wall_s'] / 60:.1f} min)")


def summary():
    R = {f: json.loads((OUT / f"f{f}.json").read_text()) for f in (2, 3)}
    Z = {f: np.load(OUT / f"f{f}_per_sample.npz") for f in (2, 3)}
    cat = lambda a: np.concatenate([Z[f][f"{a}_{m}"] for f in (2, 3) for m in MICE])
    pooled = dict(delta=float((cat("cand") - cat("ctrl")).mean()),
                  **paired_sample_bootstrap_z(cat("cand"), cat("ctrl"), seed=SEED))
    worst = min(R[f]["cand_vs_ctrl"]["per_mouse"][m] for f in (2, 3) for m in MICE)
    folds = {f: R[f]["cand_vs_ctrl"]["both"] for f in (2, 3)}
    checks = dict(pooled_pos=pooled["delta"] > 0, z=(pooled.get("z") or 0) >= 1.5, worst_mouse=worst >= -0.5,
                  no_negative_fold=all(v > 0 for v in folds.values()))
    rep = dict(experiment="EXP196_T2_GRID15_CONFIRM", registration="reports/exp196_t2_grid15_confirm_2026-12-10.md",
               pooled=pooled, worst_mouse=worst, fold_delta=folds, checks=checks,
               verdict="PASS" if all(checks.values()) else "FAIL", folds=R, ALLOW_KAGGLE_SUBMIT=False)
    (OUT / "REPORT.json").write_text(json.dumps(rep, indent=2, default=float))
    log(f"pooled {pooled['delta']:+.4f} z {pooled.get('z', 0):.2f} worst mouse {worst:+.3f} folds {folds} "
        f"checks {checks} -> {rep['verdict']}")


if __name__ == "__main__":
    summary() if os.environ.get("SUMMARY") == "1" else run_fold()
