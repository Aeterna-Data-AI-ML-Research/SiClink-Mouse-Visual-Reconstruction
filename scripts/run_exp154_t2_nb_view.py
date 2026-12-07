#!/usr/bin/env python3
"""EXP154 — T2 view term with a negative-binomial count likelihood (fold 0 first).

The T2_1 view term (siclink/exp95a_core/locked.py::hooked_view, session=None branch) is
    logits = add_evidence(gain_ll(counts, rates, w), gauss)
where gain_ll is the Poisson kernel with a per-candidate MLE gain. This script swaps only that
call (monkeypatch of the module-level name) for a negative-binomial kernel. Everything else
(rates, reliability w, gauss evidence, time term, matcher term, tau 0.17) is unchanged.

Stage 1 (preflight, mandatory): the Poisson arm rebuilt here must reproduce the cached T2_1
anchor predictions runs-cache `.cache_tmp/exp122b_lda_fusion/f0/pred_T2_1_anchor_alpha0_{mouse}.npy`
with 0 mismatches. Any mismatch stops the run.

Stage 2: NB arm, same decode and exact-OCF scorer. Gate (locked): fold-0 mean gain >= +0.30
and each mouse >= -0.15. Dispersion comes from TRAINING days only (no query data, no grid search).

ALLOW_KAGGLE_SUBMIT=False. Artifacts -> runs/exp154_t2_nb_view/
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("COPYFILE_DISABLE", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import scripts.run_exp121_phase0 as P  # noqa: E402  (main is guarded)
import siclink.exp95a_core.locked as LK  # noqa: E402

OUT = ROOT / "runs" / "exp154_t2_nb_view"
OUT.mkdir(parents=True, exist_ok=True)
CACHE_ANCHOR = ROOT / ".cache_tmp" / "exp122b_lda_fusion" / "f0"
GATE_FOLD = 0.30
GATE_MOUSE = -0.15
MICE = ("mice1", "mice2")

poisson_gain_ll = LK.gain_ll  # the locked kernel (per-candidate MLE gain)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e154] {msg}", flush=True)


def make_nb_gain_ll(r):
    """Negative-binomial kernel with per-candidate gain, chunked over queries.

    count: (Q, K), rate: (C, K), w: (K,), r: scalar or (K,) dispersion (training-only).
    ll[q,c] = sum_k w_k [ c_qk log mu_qck - (c_qk + r_k) log(r_k + mu_qck) ],
    mu_qck = g_qc * rate_ck (no w inside mu: this matches the locked Poisson profile
    sum_k w_k [c_qk log(g rate_ck) - g rate_ck] with g = sum_k c w / sum_k rate w).
    As r -> inf the kernel reduces to the Poisson gain_ll up to a candidate-independent constant
    (checked by self_check_nb_limit).
    """
    def nb_gain_ll(count, rate, w):
        rate = np.maximum(rate, 0.01).astype(np.float64)
        count = np.asarray(count, np.float64)
        w = np.asarray(w, np.float64).reshape(-1)
        rr = np.asarray(r, np.float64).reshape(1, 1, -1)
        denom = (rate * w).sum(1)                       # (C,)
        out = np.zeros((count.shape[0], rate.shape[0]), np.float64)
        for q in range(count.shape[0]):
            c = count[q]                                # (K,)
            g = (c * w).sum() / np.maximum(denom, 1e-12)  # (C,)
            mu = np.maximum(g[:, None] * rate, 1e-12)   # (C, K)
            # -(c+r) log(r+mu) = -(c+r) log r - (c+r) log1p(mu/r); the first piece is
            # candidate-independent and is dropped (it would otherwise be ~1e10 for large r and
            # destroy float32 precision in add_evidence). Stable for any r.
            term = c[None] * np.log(mu) - (c[None] + rr[0]) * np.log1p(mu / rr[0])
            out[q] = (term * w[None]).sum(1)
        return out.astype(np.float32)
    return nb_gain_ll


def self_check_nb_limit(seed=0):
    """Huge r must reproduce the locked Poisson gain_ll up to a candidate-independent constant."""
    rng = np.random.default_rng(seed)
    count = rng.poisson(3.0, size=(12, 40)).astype(np.float64)
    rate = rng.uniform(0.2, 5.0, size=(30, 40))
    w = rng.uniform(0.1, 1.0, size=40)
    pois = poisson_gain_ll(count, rate, w).astype(np.float64)
    nb = make_nb_gain_ll(1e8)(count, rate, w).astype(np.float64)
    diff = (nb - nb[:, :1]) - (pois - pois[:, :1])
    err = float(np.abs(diff).max())
    log(f"self-check NB(r=1e8) vs Poisson gain_ll: max |diff| after per-query offset = {err:.2e}")
    if err > 1e-3:
        raise SystemExit(f"NB kernel does not reduce to Poisson (max diff {err:.3e})")
    return err


def dispersion_from_training(train_counts):
    """Pooled method-of-moments dispersion r = mean^2 / (var - mean) over training cells.

    train_counts: list of arrays (glyphs, reps, cells) of training-day counts.
    Only the three training days are used. Clipped to [1, 1e4].
    """
    num, den = 0.0, 0.0
    for c in train_counts:
        c = c.astype(np.float64)
        m = c.mean(1)                                   # (glyphs, cells)
        v = c.var(1, ddof=1)
        excess = np.maximum(v - m, 0.0)
        num += float((m ** 2).sum())
        den += float(excess.sum())
    r = num / max(den, 1e-12)
    return float(np.clip(r, 1.0, 1e4))


def per_cell_dispersion(fit, reps_query, clip=(1.0, 1e4)):
    """Per-cell (unit x window) dispersion from TRAINING days only, in the view's cell space.

    fit: list of (glyph, reps_d, K) training arrays (same space as the view counts).
    Within-glyph rep variance is the noise (signal across glyphs is excluded). Per cell:
        mean m_k = mean over glyph, rep, day; excess e_k = mean_var_within_k - m_k (floored)
        per-rep r_k = m_k^2 / e_k, clipped.
    The view counts are sums over `reps_query` query reps; a sum of R iid NB(r) draws is
    NB(R*r), so the summed-count shape is R * r_k.
    """
    var_sum = None
    mean_sum = None
    n_days = 0
    for x in fit:
        x = x.astype(np.float64)
        v = x.var(1, ddof=1).mean(0)            # (K,) within-glyph rep variance, glyph-averaged
        m = x.mean((0, 1))                      # (K,)
        var_sum = v if var_sum is None else var_sum + v
        mean_sum = m if mean_sum is None else mean_sum + m
        n_days += 1
    v_bar, m_bar = var_sum / n_days, mean_sum / n_days
    excess = np.maximum(v_bar - m_bar, 1e-6)
    r_rep = np.clip(m_bar ** 2 / excess, *clip)
    return reps_query * r_rep


def t2_view_and_match(mouse, fold, kernel_fn=None):
    """Rebuild the T2_1 L_base components for one mouse, using the locked helpers."""
    ctx = P.fold_ctx(fold)
    ids = ctx["ids"]
    n = len(ids)
    pix = ctx["pix"]
    U2 = P.util_t2(fold)
    kernel = P.kernel_t2(fold)
    raws = [P.load_train(mouse, s)[0][ids].astype(np.float32) for s in [*ctx["train_sessions"], ctx["heldout_session"]]]
    train = [x[:, :3] for x in raws[:3]]
    trial = raws[3]
    uw = P.unit_w_dead(P.split_half_reliability(trial), 0.25)
    wr = lambda x: x * uw[None, None, :, None]
    train_w, trial_w = [wr(x) for x in train], wr(trial)
    profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train_w]
    fit, days = map(list, zip(*(P.time_bank(x, p) for x, p in zip(train_w, profiles))))
    q, y = P.time_bank(trial_w, np.mean(profiles, 0))
    beta_star = json.loads((ROOT / "runs/exp95_s1_core/REPORT_exp95_s1.json").read_text())["beta_star"]
    beta = float(beta_star[mouse])
    hk = lambda **kw: P.S1Hooks(beta_target_within=beta, gamma_krr=0.96, **kw)
    locked_q = P.corrected_counts(fit, q, "locked")
    z_q = 2 * np.sqrt(locked_q + 0.375)
    tw = P._within_cov(z_q) if beta > 0 else None
    l_view = P.hooked_view(fit, locked_q, kernel, None, hk(), target_within=tw)[2]
    filters = P.time_components(days, "t2")
    tw_p = P._within_cov(P.project(y, filters)) if beta > 0 else None
    l_time = P.score_time_gamma(days, filters, y, kernel, None, hk(), target_within_proj=tw_p)
    return dict(ids=ids, n=n, pix=pix, U2=U2, l_view=l_view, l_time=l_time, fit=fit,
                locked_q=locked_q, train_w=train_w, uw=uw, trial=trial, kernel=kernel,
                hk=hk, tw=tw, beta=beta)


def match_term(mouse, fold, ctx):
    from scripts.exp76_match import embed
    import torch
    ids, trial, uw = ctx["ids"], ctx["trial"], ctx["uw"]
    net = torch.load(ROOT / f".cache_tmp/exp91_t2_4fold/matcher_{mouse}_f{fold}.pt",
                     map_location="cpu", weights_only=False)["net"]
    net.eval()
    train = [x[:, :3] for x in [P.load_train(mouse, s)[0][ids].astype(np.float32)
                                 for s in P.fold_ctx(fold)["train_sessions"]]]
    src = [P.neural_features4(x, uw) for x in train]
    gal = np.mean([embed(net, x, x.mean((0, 1)), np.maximum(x.std((0, 1)), 0.12)) for x in src], 0)
    gal /= np.maximum(np.linalg.norm(gal, axis=1, keepdims=True), 1e-7)
    xq = P.neural_features4(trial, uw)
    return embed(net, xq, xq.mean((0, 1)), np.maximum(xq.std((0, 1)), 0.12)) @ gal.T


def decode_L(L):
    return np.argmax(P.posterior(L.astype(np.float32), 0.17) @ CTX_U2.T, 1)


def main():
    t0 = time.time()
    global CTX_U2
    fold = 0
    report = {"experiment": "EXP154_T2_NB_VIEW", "ALLOW_KAGGLE_SUBMIT": False, "fold": fold, "mice": {}}
    report["self_check_nb_limit_maxdiff"] = self_check_nb_limit()
    arms = {"poisson": poisson_gain_ll}
    scores = {"poisson": {}, "nb": {}}
    ctx_by = {}
    for mouse in MICE:
        ctx = t2_view_and_match(mouse, fold)
        CTX_U2 = ctx["U2"]
        match = match_term(mouse, fold, ctx)
        ctx_by[mouse] = (ctx, match)
        # Preflight: Poisson arm must reproduce the cached T2_1 anchor predictions
        L_pois = P.add_evidence(P.add_evidence(ctx["l_view"], ctx["l_time"], 0.75).astype(np.float32),
                                match, 0.15).astype(np.float32)
        pred_pois = decode_L(L_pois)
        ref = np.load(CACHE_ANCHOR / f"pred_T2_1_anchor_alpha0_{mouse}.npy").astype(np.int64)
        mism = int((pred_pois != ref).sum())
        log(f"{mouse} preflight Poisson vs cached T2_1 anchor: {mism} mismatches (of {len(ref)})")
        report["mice"].setdefault(mouse, {})["preflight_mismatches"] = mism
        if mism != 0:
            report["verdict"] = "PREFLIGHT_FAIL"
            (OUT / "REPORT.json").write_text(json.dumps(report, indent=2, default=float))
            raise SystemExit(f"preflight failed for {mouse}: {mism} mismatches")
        # Shapes and dispersion (training days only)
        train_counts = [x for x in ctx["train_w"]]
        log(f"{mouse} shapes: locked_q {ctx['locked_q'].shape}, l_view {ctx['l_view'].shape}, "
            f"train {train_counts[0].shape}")
        report["mice"][mouse]["shapes"] = {"locked_q": list(ctx["locked_q"].shape), "train": list(train_counts[0].shape)}

    # NB arm: dispersion estimated from training-day counts only (pooled MoM over glyph x cell).
    for mouse in MICE:
        ctx, match = ctx_by[mouse]
        # Variant A (pooled per-unit, first run): kept for the record, see REPORT_pooled_per_unit.json
        # Variant B (this run): per-cell (unit x window) dispersion in the view's cell space.
        r = per_cell_dispersion(ctx["fit"], ctx["locked_q"].shape[1])
        report["mice"][mouse]["nb_r_per_cell"] = {
            "min": float(r.min()), "median": float(np.median(r)), "max": float(r.max()),
            "reps_query": int(ctx["locked_q"].shape[1]), "K": int(r.shape[0])}
        log(f"{mouse} NB per-cell summed-count r: min {r.min():.2f} med {np.median(r):.2f} max {r.max():.2f}")
        LK.gain_ll = make_nb_gain_ll(r)
        try:
            lv_nb = P.hooked_view(ctx["fit"], ctx["locked_q"], ctx["kernel"], None,
                                  ctx["hk"](), target_within=ctx["tw"])[2]
        finally:
            LK.gain_ll = poisson_gain_ll
        L_nb = P.add_evidence(P.add_evidence(lv_nb, ctx["l_time"], 0.75).astype(np.float32),
                              match, 0.15).astype(np.float32)
        pred_nb = decode_L(L_nb)
        # Score both arms with the exact PNG scorer (same as exp121 part_t2)
        memo = P.make_memo(f"t2_f{fold}", [ROOT / f".cache_tmp/exp96_native/png_t2_f{fold}.npz"])
        n = ctx["n"]
        truth = np.arange(n)
        pred_pois = decode_L(P.add_evidence(P.add_evidence(ctx["l_view"], ctx["l_time"], 0.75).astype(np.float32),
                                            match, 0.15).astype(np.float32))
        ex_p = P.exact_png(ctx["ids"][pred_pois], ctx["ids"][truth], ctx["pix"], memo).mean()
        ex_n = P.exact_png(ctx["ids"][pred_nb], ctx["ids"][truth], ctx["pix"], memo).mean()
        scores["poisson"][mouse] = float(ex_p)
        scores["nb"][mouse] = float(ex_n)
        report["mice"][mouse].update({"poisson_exact": float(ex_p), "nb_exact": float(ex_n),
                                      "gain": float(ex_n - ex_p)})
        log(f"{mouse}: poisson={ex_p:.4f} nb={ex_n:.4f} gain={ex_n - ex_p:+.4f}")

    gain_mouse = {m: report["mice"][m]["gain"] for m in MICE}
    fold_gain = float(np.mean(list(gain_mouse.values())))
    ok = fold_gain >= GATE_FOLD and all(g >= GATE_MOUSE for g in gain_mouse.values())
    report["fold0_mean_gain"] = fold_gain
    report["gate"] = {"fold_min": GATE_FOLD, "mouse_min": GATE_MOUSE}
    report["verdict"] = "CONTINUE_TO_FOLD1" if ok else "KILL_FOLD0"
    report["wall_s"] = time.time() - t0
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=2, default=float))
    log(f"fold0 mean gain={fold_gain:+.4f} verdict={report['verdict']} wall={report['wall_s']:.1f}s")
    return report


if __name__ == "__main__":
    main()
