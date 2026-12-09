"""EXP164 — T2 multiscale temporal GEVP replacing/blending the stock time term.

Consult: .cache_tmp/overnight_deep_2026-12-08_consult/answer.md

Smooth counts at σ∈{0.8,1.65,3.3} (10 ms bins, 8 centers), concat → per-unit GEVP
rank ∈ {3,6}. Blend: l_time' = (1-α)·l_time + α·l_time_ms; L = add_evidence(view, l_time', 0.75)
then EXP122B fuse. Inner LODO (no matcher). α∈{0,.25,.5,1}; pick rank by inner.

Usage: FOLD=0 python scripts/run_exp164_t2_multiscale_gevp.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, solve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("FOLD", "0")
os.environ.setdefault("COPYFILE_DISABLE", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "4")

from scripts.exp32_expected_ocf import posterior  # noqa: E402
from scripts.exp32_gaussian import add_evidence, signed_templates  # noqa: E402
from scripts.exp32_latency import align  # noqa: E402
from scripts.exp50_temporal_filters import time_bank, time_components, project  # noqa: E402
from scripts.run_exp122b_lda_fusion import fuse_np  # noqa: E402
from scripts.run_exp151_t2_ridge_identifier import build, fuse_t  # noqa: E402
from siclink.exp121_core.common import MICE, RUNS, exact_png, fold_ctx, kernel_t2, load_train  # noqa: E402
from siclink.exp95_s1.hooks import (  # noqa: E402
    S1Hooks, score_time_gamma, split_half_reliability, unit_w_dead,
)
from siclink.exp95a_core.locked import corrected_counts, hooked_view, _within_cov  # noqa: E402
from siclink.paired_gate import paired_sample_bootstrap_z  # noqa: E402

FOLD = int(os.environ.get("FOLD", "0"))
SIGMAS = (0.8, 1.65, 3.3)
RANKS = (3, 6)
ALPHAS = (0.0, 0.25, 0.5, 1.0)
INNER_ADVANCE = 0.10
PASS_MEAN, PASS_FLOOR, PASS_Z = 0.30, -0.15, 2.5
TAU_ANCHOR = 0.17
CACHE = ROOT / ".cache_tmp" / "exp122b_lda_fusion" / f"f{FOLD}"
_LOCK = json.loads((RUNS / "exp122_t2_crossday" / f"REPORT_B_f{FOLD}.json").read_text())["inner_lock"]
TAU_SHIP = float(_LOCK["tau_star"])
G1, G2 = float(_LOCK["gamma_star"]), float(_LOCK["gamma2_star"])
BETA = json.loads((RUNS / "exp95_s1_core/REPORT_exp95_s1.json").read_text())["beta_star"]
OUT = RUNS / "exp164_t2_multiscale_gevp" / f"f{FOLD}"
CONSULT = ROOT / ".cache_tmp" / "overnight_deep_2026-12-08_consult" / "answer.md"
HB = OUT / "heartbeat.json"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e164] {msg}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        HB.write_text(json.dumps({"t": time.time(), "msg": msg[-200:]}))
    except Exception:
        pass


def decode(L, tau, U2):
    return (posterior(L.astype(np.float32), tau) @ U2.T).argmax(1)


def time_bank_multiscale(raw, profile, sigmas=SIGMAS):
    """Like time_bank but concatenate smooth responses across sigmas → (..., U, 8*|σ|)."""
    shape = raw.shape
    bins = raw.reshape(-1, *shape[-2:])
    regular, post = align(bins, profile)
    centers = np.arange(1, 25, 3)
    parts = []
    for sig in sigmas:
        smooth = np.exp(-0.5 * ((np.arange(25)[:, None] - centers) / sig) ** 2).astype("f")
        smooth /= smooth.sum(0)
        result = np.zeros((len(bins), shape[-2], len(centers)), dtype="f")
        for i, delta in enumerate(range(-2, 3)):
            mat = np.zeros_like(smooth)
            np.add.at(mat, np.clip(np.arange(25) + delta, 0, 24), smooth)
            result += (bins @ mat) * post[:, i, None, None]
        parts.append(result)
    multi = np.concatenate(parts, -1)
    return regular.reshape(*shape[:2], -1), multi.reshape(*shape[:3], -1)


def time_components_rank(days, task, rank):
    centered = [x - x.mean((0, 1)) for x in days]
    means = np.stack([x.mean(1) for x in centered])
    n, r, d, k = days[0].shape
    within = np.zeros((d, k, k), dtype="d")
    for x, m in zip(centered, means):
        e = (x - m[:, None]).transpose(2, 0, 1, 3).reshape(d, -1, k)
        within += e.transpose(0, 2, 1) @ e / (len(days) * n * (r - 1))
    mids = means.transpose(2, 0, 1, 3).reshape(d, -1, k)
    total = mids.transpose(0, 2, 1) @ mids / (len(days) * n)
    pooled = means.mean(0).transpose(1, 0, 2)
    aligned = (len(days) * (pooled.transpose(0, 2, 1) @ pooled) / n - total) / (len(days) - 1)
    signal = aligned if task == "t2" else 0.5 * aligned + 0.5 * (total - within / r)
    filt = []
    for s, w in zip(signal, within):
        reg = 0.85 * w + 0.15 * np.diag(w.diagonal()) + max(1e-6, 0.05 * np.trace(w) / k) * np.eye(k)
        val, vec = eigh((s + s.T) / 2, reg)
        filt.append(vec[:, -rank:] * np.sqrt(np.clip(val[-rank:], 0.006, 2)))
    return np.array(filt, dtype="f")


def build_view_time(train_w, trial_w, kernel, mouse, rank_ms):
    """Return l_view, l_time_stock, l_time_ms for one query day."""
    hooks = S1Hooks(beta_target_within=float(BETA[mouse]), gamma_krr=0.96)
    profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train_w]
    fit, days = map(list, zip(*(time_bank(x, p) for x, p in zip(train_w, profiles))))
    q, y = time_bank(trial_w, np.mean(profiles, 0))
    locked_q = corrected_counts(fit, q, "locked")
    z_q = 2 * np.sqrt(locked_q + 0.375)
    tw = _within_cov(z_q) if hooks.beta_target_within > 0 else None
    l_view = hooked_view(fit, locked_q, kernel, None, hooks, target_within=tw)[2]
    filt = time_components(days, "t2")
    tw_p = _within_cov(project(y, filt)) if hooks.beta_target_within > 0 else None
    l_time = score_time_gamma(days, filt, y, kernel, None, hooks, target_within_proj=tw_p)

    # multiscale
    fit_ms, days_ms = map(list, zip(*(time_bank_multiscale(x, p) for x, p in zip(train_w, profiles))))
    q_ms, y_ms = time_bank_multiscale(trial_w, np.mean(profiles, 0))
    # view unused from ms bank; time only
    filt_ms = time_components_rank(days_ms, "t2", rank_ms)
    tw_p_ms = _within_cov(project(y_ms, filt_ms)) if hooks.beta_target_within > 0 else None
    l_time_ms = score_time_gamma(days_ms, filt_ms, y_ms, kernel, None, hooks, target_within_proj=tw_p_ms)
    return l_view.astype(np.float32), l_time.astype(np.float32), l_time_ms.astype(np.float32)


def blend_L(l_view, l_time, l_time_ms, alpha):
    lt = (1.0 - alpha) * l_time + alpha * l_time_ms
    return add_evidence(l_view, lt, 0.75).astype(np.float32)


def main():
    assert CONSULT.exists()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    C = build()
    ids, pix, memo, U2 = C["ids"], C["pix"], C["memo"], C["U2"]
    ctx = fold_ctx(FOLD)
    sessions = list(ctx["train_sessions"])
    held = ctx["heldout_session"]
    kernel = kernel_t2(FOLD)
    log(f"fold={FOLD} held={held} tau={TAU_SHIP} g1={G1} g2={G2}")

    for m in MICE:
        Lship = fuse_np(C["LB"][m], C["ZO"][m], C["ZL"][m], G1, G2)
        mism = int((decode(Lship, TAU_SHIP, U2) != np.load(CACHE / f"pred_T2_1_boosted_lda_{m}.npy")).sum())
        mism_a = int((decode(C["LB"][m], TAU_ANCHOR, U2) != np.load(CACHE / f"pred_T2_1_anchor_alpha0_{m}.npy")).sum())
        log(f"preflight {m}: shipped {mism} anchor {mism_a}")
        assert mism == 0 and mism_a == 0

    # cache components per (mouse, val_day, rank)
    cells = {}
    for m in MICE:
        raws = [load_train(m, s)[0][ids].astype(np.float32) for s in sessions]
        for v in range(3):
            src = [i for i in range(3) if i != v]
            trial = raws[v]
            uw = unit_w_dead(split_half_reliability(trial), 0.25)
            wr = lambda x: x * uw[None, None, :, None]
            train_w = [wr(raws[i][:, :3]) for i in src]
            trial_w = wr(trial[:, :3])  # inner uses all reps of val day as in stock inner base
            # stock inner base uses full trial through time_bank of val day — match run_exp122_inner_base
            trial_w = wr(trial)
            comps = {}
            for rank in RANKS:
                log(f"build {m} v{v} rank{rank}")
                lv, lt, ltm = build_view_time(train_w, trial_w, kernel, m, rank)
                comps[rank] = (lv, lt, ltm)
            Zin = C["ZIN"][m][v]
            Zlin = C["ZLIN"][m][v]
            Lship = fuse_t(C["LIN"][m][v], Zin, Zlin, G1, G2).detach().cpu().numpy().astype(np.float32)
            cells[(m, v)] = dict(comps=comps, Zin=Zin, Zlin=Zlin, Lship=Lship)
            # verify stock α=0 rank3 ≈ LIN (view+time)
            L0 = blend_L(*comps[3][:2], comps[3][2], 0.0)
            # allow moderate rebuild drift vs cached LIN
            corr = np.corrcoef(L0.ravel(), C["LIN"][m][v].detach().cpu().numpy().ravel())[0, 1]
            log(f"stock rebuild corr vs LIN {m} v{v}: {corr:.4f}")

    base = {k: float(exact_png(ids[decode(c["Lship"], TAU_SHIP, U2)], ids, pix, memo).mean())
            for k, c in cells.items()}

    def mean_gain(alpha, rank):
        gains, per_m = [], {m: [] for m in MICE}
        for (m, v), c in cells.items():
            lv, lt, ltm = c["comps"][rank]
            Lb = blend_L(lv, lt, ltm, alpha)
            z1 = c["Zin"].detach().cpu().numpy().astype(np.float32)
            z2 = c["Zlin"].detach().cpu().numpy().astype(np.float32)
            L = fuse_np(Lb, z1, z2, G1, G2).astype(np.float32)
            s = float(exact_png(ids[decode(L, TAU_SHIP, U2)], ids, pix, memo).mean())
            g = s - base[(m, v)]
            gains.append(g)
            per_m[m].append(g)
        return float(np.mean(gains)), {m: float(np.mean(per_m[m])) for m in MICE}

    inner = {}
    for rank in RANKS:
        for a in ALPHAS:
            mg, pm = mean_gain(a, rank)
            inner[(a, rank)] = dict(mean=mg, per_mouse=pm)
            log(f"α={a} rank={rank}: mean {mg:+.4f} mice {pm}")

    # select: prefer higher mean, then smaller α, then smaller rank
    alpha_star, rank_star = max(
        [(a, r) for a in ALPHAS for r in RANKS],
        key=lambda ar: (round(inner[ar]["mean"], 9), -ar[0], -ar[1]),
    )
    advance = bool(
        alpha_star > 0
        and inner[(alpha_star, rank_star)]["mean"] >= INNER_ADVANCE
        and all(v >= PASS_FLOOR for v in inner[(alpha_star, rank_star)]["per_mouse"].values())
    )
    sel = dict(
        fold=FOLD, alpha_star=alpha_star, rank_star=rank_star, advance=advance,
        inner={f"a{a}_r{r}": v for (a, r), v in inner.items()},
        ALLOW_KAGGLE_SUBMIT=False,
    )
    (OUT / "SELECTION_LOCK.json").write_text(json.dumps(sel, indent=2, default=float))

    if not advance:
        report = {**sel, "verdict": "KILL_INNER_NO_ADVANCE", "wall_s": time.time() - t0}
        (OUT / "REPORT.json").write_text(json.dumps(report, indent=2, default=float))
        (OUT / "CLOSURE.md").write_text(
            f"# EXP164 f{FOLD}\n\nKILL_INNER_NO_ADVANCE α*={alpha_star} rank*={rank_star}\n"
        )
        log(f"KILL_INNER α*={alpha_star} rank*={rank_star}")
        return

    # OUTER: rebuild on 3 train days → held session; inject blended time into L_base via rebuild view+time
    # then add matcher by using: L_full ≈ LB + (L_vt_new - L_vt_stock_proxy)
    # Practical: compute new view+time on outer, estimate stock vt from α=0, delta = L_new - L_stock_vt,
    # apply to LB (which includes match).
    scores_c, scores_s, per_m = [], [], {}
    for m in MICE:
        raws_tr = [load_train(m, s)[0][ids].astype(np.float32) for s in sessions]
        raw_h, _ = load_train(m, held)
        raw_h = raw_h[ids].astype(np.float32)
        uw = unit_w_dead(split_half_reliability(raw_h), 0.25)
        wr = lambda x: x * uw[None, None, :, None]
        train_w = [wr(x[:, :3]) for x in raws_tr]
        trial_w = wr(raw_h)
        lv, lt, ltm = build_view_time(train_w, trial_w, kernel, m, rank_star)
        L_vt0 = blend_L(lv, lt, ltm, 0.0)
        L_vt = blend_L(lv, lt, ltm, alpha_star)
        # delta in vt space, add to shipped L_base (keeps matcher)
        delta = L_vt - L_vt0
        L = fuse_np(C["LB"][m] + delta, C["ZO"][m], C["ZL"][m], G1, G2)
        Lship = fuse_np(C["LB"][m], C["ZO"][m], C["ZL"][m], G1, G2)
        pc = ids[decode(L, TAU_SHIP, U2)]
        ps = ids[decode(Lship, TAU_SHIP, U2)]
        sc = exact_png(pc, ids, pix, memo)
        ss = exact_png(ps, ids, pix, memo)
        g = float((sc - ss).mean())
        per_m[m] = g
        scores_c.append(sc)
        scores_s.append(ss)
        log(f"OUTER {m}: {g:+.4f}")
        np.savez_compressed(OUT / f"outer_{m}.npz", pred_c=pc, pred_s=ps, score_c=sc, score_s=ss)

    mean_g = float(np.mean(list(per_m.values())))
    ca = np.stack(scores_c).mean(0)
    sa = np.stack(scores_s).mean(0)
    boot = paired_sample_bootstrap_z(ca, sa, seed=164 + FOLD)
    z = float(boot.get("z", boot.get("z_stat", 0.0)))
    passed = mean_g >= PASS_MEAN and all(v >= PASS_FLOOR for v in per_m.values()) and z >= PASS_Z
    report = {
        **sel,
        "outer": dict(mean_gain=mean_g, per_mouse=per_m, paired_bootstrap=boot),
        "verdict": "PASS_TO_FOLD1" if passed else "KILL_OUTER",
        "wall_s": time.time() - t0,
    }
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=2, default=float))
    (OUT / "CLOSURE.md").write_text(
        f"# EXP164 f{FOLD}\n\n{report['verdict']} α*={alpha_star} rank*={rank_star} "
        f"mean={mean_g:+.4f} z={z:.2f}\n"
    )
    log(json.dumps({k: report[k] for k in ("verdict", "alpha_star", "rank_star", "outer")}, default=float))


if __name__ == "__main__":
    main()
