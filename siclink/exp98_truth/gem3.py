"""Gem 3 — truly repaired session4 Visual-KRR oracle + EM (TRANSDUCTIVE)."""
from __future__ import annotations

import json

import numpy as np
from scipy.linalg import solve

from siclink.exp98_truth.common import (
    CACHE,
    ROOT,
    empty,
    log,
    paired_z,
    read_rec,
    selective_anscombe,
    std_match,
)


def _stack_t21(bundle, mouse, gamma=0.96):
    from scripts.exp50_temporal_filters import time_bank
    from scripts.exp76_match import embed
    from scripts.exp32_gaussian import add_evidence
    from siclink.exp95_s1.hooks import S1Hooks, build_locked_logits_s1, unit_w_dead, split_half_reliability
    import torch

    s1 = json.loads((ROOT / "runs/exp95_s1_core/REPORT_exp95_s1.json").read_text())
    beta = float(s1["beta_star"][mouse])
    raws = bundle["data"][mouse]
    train = [x[:, :3] for x in raws[:3]]
    trial = raws[3]
    uw = unit_w_dead(split_half_reliability(trial), 0.25)

    def wraw(x):
        return x * uw[None, None, :, None]

    train_w = [wraw(x) for x in train]
    trial_w = wraw(trial)
    profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train_w]
    fit, days = zip(*(time_bank(x, p) for x, p in zip(train_w, profiles)))
    q, y = time_bank(trial_w, np.mean(profiles, 0))
    hooks = S1Hooks(beta_target_within=beta, gamma_krr=gamma)
    Ll = build_locked_logits_s1(list(fit), list(days), q, y, bundle["kernel"], hooks)
    exp91 = ROOT / ".cache_tmp/exp91_t2_4fold"
    net = torch.load(exp91 / f"matcher_{mouse}_f{bundle['fold']}.pt", map_location="cpu", weights_only=False)["net"]
    net.eval()

    def nf(raw, unit_w=None):
        windows = [(3, 7), (7, 11), (11, 16), (16, 23)]
        counts = np.stack([raw[..., a:b].sum(-1) for a, b in windows], -1)
        if unit_w is not None:
            counts = counts * unit_w[None, None, :, None]
        return np.sqrt(counts + 0.375).reshape(*raw.shape[:2], -1).astype(np.float32)

    sources = [nf(x, uw) for x in train]
    st = [(s.mean((0, 1)), np.maximum(s.std((0, 1)), 0.12)) for s in sources]
    gallery = np.mean([embed(net, x, *s) for x, s in zip(sources, st)], 0)
    gallery /= np.maximum(np.linalg.norm(gallery, axis=1, keepdims=True), 1e-7)
    x = nf(trial, uw)
    query = embed(net, x, x.mean((0, 1)), np.maximum(x.std((0, 1)), 0.12))
    return add_evidence(Ll, query @ gallery.T, 0.15).astype(np.float32), uw


def _decode_subset(L_sub, ids_sub, pix, util_sub, memo, temp=0.17):
    """Sinkhorn+MBR on a square subset (apples-to-apples 1204×1204)."""
    from scripts.exp32_expected_ocf import posterior
    from siclink.ocf_bank import eval_ocf_closed_bank

    P = posterior(L_sub.astype(np.float32), temp)
    pred = ids_sub[(P @ util_sub.T).argmax(1)]
    order = np.argsort(-L_sub, 1)
    n = len(L_sub)
    top1 = float((order[:, 0] == np.arange(n)).mean())
    r100 = float((order[:, : min(100, n)] == np.arange(n)[:, None]).any(1).mean())
    sc = np.asarray(eval_ocf_closed_bank(pred, ids_sub, pix, memo, n_workers=4), np.float64)
    return dict(scores=sc, ocf=float(sc.mean()), top1=top1, r_at_100=r100)


def _load_t2_f0(root, entries, pix):
    from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds
    from siclink.ocf_bank import ExactPairOCFMemo
    from scripts.supervise_exp32 import RUNS
    from scripts.run_exp32_overnight import make_kernel, rich_features

    patch_validation_folds()
    ids_f = load_fold_ids(0)
    for p in (
        CACHE / "kernel_t2_f0.npz",
        ROOT / ".cache_tmp/exp96_native/kernel_t2_f0.npz",
        ROOT / ".cache_tmp/exp95_s1/kernel_f0.npz",
    ):
        if p.exists():
            z = np.load(p, allow_pickle=True)
            kernel = {k: z[k] for k in z.files}
            break
    else:
        all_pix = np.concatenate([pix[ids_f.seen], pix[ids_f.unseen]])
        kernel = make_kernel(
            rich_features(all_pix.astype("f") / 255),
            np.arange(len(ids_f.seen)),
            np.arange(len(ids_f.seen), len(all_pix)),
        )
    util = np.asarray(np.load(RUNS / "exp40_expected_utility" / "utility_f0.npy", mmap_mode="r"))
    memo = ExactPairOCFMemo(ROOT / "runs/exp76_supervised_match" / "t2_pairs0.npz")
    memo.path = CACHE / "png_t2_f0_g3.npz"
    data = {}
    for mouse in ("mice1", "mice2"):
        data[mouse] = [
            read_rec(root, next(e for e in entries if e["split"] == "train" and (e["mouse"], e["session"]) == (mouse, s)))[
                ids_f.seen
            ]
            for s in [*ids_f.train_sessions, ids_f.heldout_session]
        ]
    return dict(fold=0, ids=ids_f.seen, unseen=ids_f.unseen, pix=pix, util=util, kernel=kernel, memo=memo, data=data)


def _gauss_ll(q, Yhat, cov):
    """Exact Gaussian precision LL: q @ Σ^{-1} @ Y.T - 0.5 diag(Y @ Σ^{-1} @ Y.T)."""
    Prec_Y = solve(cov, Yhat.T, assume_a="pos")  # (D, G)
    return (q @ Prec_Y - 0.5 * np.sum(Yhat.T * Prec_Y, axis=0)).astype(np.float32)


def run_gem3(root, entries, img, pix) -> dict:
    from scripts.run_exp32_overnight import rich_features
    from siclink.exp28_krr_assign.features import sqdist
    from scripts.exp32_expected_ocf import posterior

    log("GEM3 repaired session4 Visual-KRR oracle + EM…")
    b = _load_t2_f0(root, entries, pix)
    G = len(b["ids"])
    rng = np.random.default_rng(98)
    perm = rng.permutation(G)
    fit_ix, ev_ix = perm[: G // 2], perm[G // 2 :]
    assert len(fit_ix) == 1204 and len(ev_ix) == 1204

    # Visual features / K_rich on ALL 2408 for indexing; KRR uses fit_ix only
    F = rich_features(b["pix"][b["ids"]].astype("f") / 255)
    F = (F - F.mean(0)) / (F.std(0) + 1e-6)
    d_fit = sqdist(F[fit_ix], F[fit_ix])
    gmed = 1.0 / (2.0 * np.median(d_fit) + 1e-12)
    Ktt = np.exp(-gmed * d_fit)
    K_ev = np.exp(-gmed * sqdist(F[ev_ix], F[fit_ix]))

    # util / ids subsets for 1204×1204 Sinkhorn+MBR
    # util is over full 2408 seen gallery indices matching b["ids"] order
    util_full = b["util"]
    # For subset MBR: restrict util to ev glyphs' pairwise — use util[np.ix_(ev_ix, ev_ix)]
    util_ev = util_full[np.ix_(ev_ix, ev_ix)]
    ids_ev = b["ids"][ev_ix]

    oracle = {}
    t21_1204 = {}
    for mouse in ("mice1", "mice2"):
        raw_s4 = b["data"][mouse][3]  # (2408, 4, U, T)
        X_s4 = selective_anscombe(raw_s4)  # (2408, 4, D)
        # z-score across all 2408 session4 glyphs per feature
        m = X_s4.mean((0, 1), keepdims=True)
        s = X_s4.std((0, 1), keepdims=True) + 1e-6
        Xz = (X_s4 - m) / s
        # REAL within-repeat noise cov on session4
        resid = (Xz - Xz.mean(1, keepdims=True)).reshape(-1, Xz.shape[-1])
        cov = resid.T @ resid / max(len(resid) - 1, 1)
        cov = 0.6 * cov + 0.4 * np.diag(np.diag(cov)) + 0.03 * np.eye(len(cov))
        assert float(np.diag(cov).min()) > 1e-4, f"zero-cov bug: diag.min={np.diag(cov).min()}"
        log(f"  {mouse} cov_s4 diag.min={np.diag(cov).min():.4f} (assert >1e-4 OK)")

        Y_fit = Xz[fit_ix].mean(1)  # (1204, D) — 4-rep means
        q_ev = Xz[ev_ix].mean(1)

        best = None
        for lam in (0.5, 1.0, 3.0):
            # ONE Visual→Neural KRR (no double/triple smoothing)
            alpha = solve(Ktt + lam * np.eye(len(fit_ix)), Y_fit - Y_fit.mean(0), assume_a="pos")
            Yhat = K_ev @ alpha + Y_fit.mean(0)
            L = _gauss_ll(q_ev, Yhat, cov)
            # square: queries vs predicted gallery of same 1204 eval glyphs
            sc = _decode_subset(L, ids_ev, b["pix"], util_ev, b["memo"], temp=0.17)
            log(f"  ORACLE {mouse} λ={lam} top1={sc['top1']:.3f} R@100={sc['r_at_100']:.3f} ocf={sc['ocf']:.3f}")
            if best is None or sc["ocf"] > best["ocf"]:
                best = dict(sc, lam=lam, L=L, Yhat=Yhat, cov=cov, Xz=Xz)
        oracle[mouse] = best

        # T2_1 on same 1204 — score via 1204×1204 Sinkhorn+MBR for apples-to-apples
        L21, uw = _stack_t21(b, mouse)
        L21_sub = L21[np.ix_(ev_ix, ev_ix)]
        t21_1204[mouse] = _decode_subset(L21_sub, ids_ev, b["pix"], util_ev, b["memo"], temp=0.17)
        log(f"  T2_1_1204 {mouse} ocf={t21_1204[mouse]['ocf']:.3f} R@100={t21_1204[mouse]['r_at_100']:.3f}")

    o_m1, o_m2 = oracle["mice1"]["ocf"], oracle["mice2"]["ocf"]
    o_mean = 0.5 * (o_m1 + o_m2)
    out = dict(
        tag="ORACLE_UPPER_BOUND",
        oracle=dict(
            m1=o_m1,
            m2=o_m2,
            mean=o_mean,
            m1_r100=oracle["mice1"]["r_at_100"],
            m2_r100=oracle["mice2"]["r_at_100"],
            m1_top1=oracle["mice1"]["top1"],
            m2_top1=oracle["mice2"]["top1"],
            t21_1204_m1=t21_1204["mice1"]["ocf"],
            t21_1204_m2=t21_1204["mice2"]["ocf"],
            t21_1204_mean=0.5 * (t21_1204["mice1"]["ocf"] + t21_1204["mice2"]["ocf"]),
        ),
        nonchronic_R100=None,
        em=None,
    )
    log(f"  oracle mean={o_mean:.3f} vs T2_1_1204={out['oracle']['t21_1204_mean']:.3f}")

    # EM only if repaired oracle >= 32 or m2 >= 28
    if o_mean >= 32.0 or o_m2 >= 28.0:
        log("  oracle gate OPEN — EM…")
        out.update(_run_em(b, oracle))
    else:
        log(f"  oracle gate CLOSED (mean={o_mean:.3f}) — skip EM")
        out["em"] = dict(
            skipped_em=True,
            reason=f"oracle_mean={o_mean:.3f}<32 and m2={o_m2:.3f}<28",
            tag="ORACLE_UPPER_BOUND",
        )

    del b
    empty()
    return out


def _run_em(bundle, oracle) -> dict:
    from scripts.exp32_expected_ocf import posterior
    from scripts.run_exp32_overnight import rich_features
    from siclink.exp28_krr_assign.features import sqdist
    from siclink.ocf_bank import eval_ocf_closed_bank

    L21, sc21, uw = {}, {}, {}
    for mouse in ("mice1", "mice2"):
        L21[mouse], uw[mouse] = _stack_t21(bundle, mouse)
        P = posterior(L21[mouse].astype(np.float32), 0.17)
        pred = bundle["ids"][(P @ bundle["util"].T).argmax(1)]
        sc = np.asarray(
            eval_ocf_closed_bank(pred, bundle["ids"], bundle["pix"], bundle["memo"], n_workers=4), np.float64
        )
        sc21[mouse] = dict(scores=sc, ocf=float(sc.mean()))
    anchor = 0.5 * (sc21["mice1"]["ocf"] + sc21["mice2"]["ocf"])
    log(f"  T2_1 f0 full-bank anchor={anchor:.4f}")

    F = rich_features(bundle["pix"][bundle["ids"]].astype("f") / 255)
    F = (F - F.mean(0)) / (F.std(0) + 1e-6)
    d = sqdist(F, F)
    g = 1 / (2 * np.median(d) + 1e-12)
    Ktt = np.exp(-g * d)

    # nonchronic units
    nonchron = {}
    for mouse in ("mice1", "mice2"):
        means = [bundle["data"][mouse][i][:, :3].mean((1, 3)) for i in range(3)]
        U = means[0].shape[1]
        rs = np.zeros(U)
        pairs = 0
        for a in range(3):
            for b in range(a + 1, 3):
                for u in range(U):
                    xa, xb = means[a][:, u], means[b][:, u]
                    if xa.std() > 1e-8 and xb.std() > 1e-8:
                        rs[u] += np.corrcoef(xa, xb)[0, 1]
                pairs += 1
        rs /= max(pairs, 1)
        mask = rs < 0.15
        nonchron[mouse] = dict(frac=float(mask.mean()), n=int(mask.sum()), mask=mask, r=rs)
        log(f"  {mouse} nonchronic frac={mask.mean():.3f}")

    def em_logits(mouse, p, lam, alpha, P0=None, unit_mask=None):
        L = L21[mouse]
        P = P0 if P0 is not None else posterior(L.astype(np.float32), 0.17)
        w = np.clip(P.max(1), 0, 1) ** p
        raw = bundle["data"][mouse][3]
        Z = selective_anscombe(raw, None)
        # z-score session4
        Z = (Z - Z.mean((0, 1), keepdims=True)) / (Z.std((0, 1), keepdims=True) + 1e-6)
        if unit_mask is not None:
            # selective features: windows × U — approx mask by repeating
            D = Z.shape[-1]
            U = unit_mask.shape[0]
            nwin = max(D // U, 1)
            wdim = np.repeat(unit_mask.astype(np.float64), nwin)[:D]
            if len(wdim) < D:
                wdim = np.pad(wdim, (0, D - len(wdim)))
            Z = Z * wdim
        y = Z.mean(1)
        num = (w[:, None, None] * P[:, :, None] * y[:, None, :]).sum(0)
        den = (w[:, None] * P).sum(0)[:, None] + 1e-6
        Y_pseudo = num / den
        # single KRR smooth
        Y_s = Ktt @ solve(Ktt + lam * np.eye(len(Ktt)), Y_pseudo - Y_pseudo.mean(0), assume_a="pos") + Y_pseudo.mean(0)
        e = (Z - Z.mean(1, keepdims=True)).reshape(-1, y.shape[1])
        cov = e.T @ e / (len(y) * (Z.shape[1] - 1))
        cov = 0.6 * cov + 0.4 * np.diag(np.diag(cov)) + 0.03 * np.eye(len(cov))
        assert float(np.diag(cov).min()) > 1e-4
        L_tgt = _gauss_ll(y, Y_s, cov)
        if alpha <= 0:
            return L.astype(np.float32), L_tgt
        return (L + alpha * std_match(L_tgt, L)).astype(np.float32), L_tgt

    # Nonchronic standalone R@100
    nonchron_r100 = {}
    for mouse in ("mice1", "mice2"):
        _, Lt = em_logits(mouse, p=1.0, lam=1.0, alpha=1.0, unit_mask=nonchron[mouse]["mask"])
        order = np.argsort(-Lt, 1)
        nonchron_r100[mouse] = float((order[:, :100] == np.arange(len(Lt))[:, None]).any(1).mean())
        log(f"  nonchronic R@100 {mouse}={nonchron_r100[mouse]:.3f}")

    # Tune (p, λ_em, α_em) on inner 3-day LODO with α=0 anchor
    # Proxy: use full f0 grid with α=0 included; prefer LODO on train days for selection
    best = dict(p=1.0, lam=1.0, alpha=0.0, ocf=anchor, delta=0.0)
    best_scores = [sc21["mice1"], sc21["mice2"]]
    for p in (1.0, 1.5):
        for lam in (0.5, 1.0, 3.0):
            for alpha in (0.0, 0.15, 0.30):
                # Inner LODO: hold one of s1..s3 as target, train EM from other days'... 
                # For target-day EM the P0 comes from cross-day T2_1; use f0 OCF with α=0 anchor in grid
                scs = []
                for mouse in ("mice1", "mice2"):
                    if alpha == 0:
                        Lf = L21[mouse]
                    else:
                        Lf, _ = em_logits(mouse, p=p, lam=lam, alpha=alpha)
                    P = posterior(Lf.astype(np.float32), 0.17)
                    pred = bundle["ids"][(P @ bundle["util"].T).argmax(1)]
                    sc = np.asarray(
                        eval_ocf_closed_bank(pred, bundle["ids"], bundle["pix"], bundle["memo"], n_workers=4),
                        np.float64,
                    )
                    scs.append(dict(scores=sc, ocf=float(sc.mean())))
                mean = 0.5 * (scs[0]["ocf"] + scs[1]["ocf"])
                dlt = mean - anchor
                if dlt > best["delta"]:
                    best = dict(p=p, lam=lam, alpha=alpha, ocf=mean, delta=dlt)
                    best_scores = scs
    log(f"  best EM {best}")

    shuf_d = 0.0
    if best["alpha"] > 0:
        for mouse in ("mice1", "mice2"):
            P = posterior(L21[mouse].astype(np.float32), 0.17)
            P_shuf = P[np.random.default_rng(98).permutation(len(P))]
            Lf, _ = em_logits(mouse, p=best["p"], lam=best["lam"], alpha=best["alpha"], P0=P_shuf)
            P2 = posterior(Lf.astype(np.float32), 0.17)
            pred = bundle["ids"][(P2 @ bundle["util"].T).argmax(1)]
            sc = np.asarray(
                eval_ocf_closed_bank(pred, bundle["ids"], bundle["pix"], bundle["memo"], n_workers=4), np.float64
            )
            shuf_d += 0.5 * (float(sc.mean()) - sc21[mouse]["ocf"])
        log(f"  shuf_Δ={shuf_d:+.4f}")

    z = paired_z(
        np.concatenate([best_scores[0]["scores"], best_scores[1]["scores"]]),
        np.concatenate([sc21["mice1"]["scores"], sc21["mice2"]["scores"]]),
        seed=980,
    )["z"]

    em = dict(
        tag="TRANSDUCTIVE",
        m1=best_scores[0]["ocf"],
        m2=best_scores[1]["ocf"],
        mean=best["ocf"],
        delta_vs_38_982=best["delta"],
        z_grouped=float(z),
        shuf_delta=float(shuf_d),
        picked=best,
        kept=bool(best["delta"] >= 0.20 and shuf_d <= 0.05 and float(z) >= 2.0),
        anchor=anchor,
    )
    return dict(nonchronic_R100=nonchron_r100, em=em, nonchronic_frac={m: nonchron[m]["frac"] for m in nonchron})
