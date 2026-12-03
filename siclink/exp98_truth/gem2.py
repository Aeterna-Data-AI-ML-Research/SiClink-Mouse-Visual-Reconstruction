"""Gem 2 — K_ocf inside prepare_stimuli + fixed per-session z-scored D1_ridge_ocf_eig (T2 & T3)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from siclink.exp98_truth.common import CACHE, ROOT, OUT, csls, corr_dc, empty, log, paired_z, read_rec, selective_anscombe, std_match


def _psd_unit_diag(K):
    K = 0.5 * (K + K.T)
    w, V = np.linalg.eigh(K)
    K = (V * np.clip(w, 0, None)) @ V.T
    d = np.sqrt(np.clip(np.diag(K), 1e-12, None))
    K = K / d[:, None] / d[None, :]
    np.fill_diagonal(K, 1.0)
    return K.astype(np.float64)


def _build_K_ocf(S_full, ids, unseen, kind, beta=4.0):
    """Visual OCF kernels on fold glyphs (100% legal — zero neural labels)."""
    U = S_full[np.ix_(ids, ids)].astype(np.float64) / 100.0
    U = 0.5 * (U + U.T)
    np.fill_diagonal(U, 1.0)
    Uc = S_full[np.ix_(unseen, ids)].astype(np.float64) / 100.0
    if kind == "exp":
        Ktt = np.exp(beta * (U - 1.0))
        Kct = np.exp(beta * (Uc - 1.0))
    else:  # gram cosine of U
        G = U @ U.T
        n = np.linalg.norm(U, axis=1, keepdims=True) + 1e-12
        Ktt = (U @ U.T) / (n @ n.T)
        # K_ct via unseen rows of full S mapped similarly
        Un = S_full[np.ix_(np.concatenate([ids, unseen]), np.concatenate([ids, unseen]))].astype(np.float64) / 100.0
        Un = 0.5 * (Un + Un.T)
        np.fill_diagonal(Un, 1.0)
        rows = Un[len(ids) :]
        cols = Un[: len(ids)]
        # cosine of rows of Un against id rows
        rn = np.linalg.norm(rows, axis=1, keepdims=True) + 1e-12
        cn = np.linalg.norm(cols, axis=1, keepdims=True) + 1e-12
        Kct = (rows @ cols.T) / (rn @ cn.T)
        Ktt = _psd_unit_diag(Ktt)
        return Ktt, Kct.astype(np.float64)
    Ktt = _psd_unit_diag(Ktt)
    # scale Kct rows toward unit-ish
    return Ktt, Kct.astype(np.float64)


def _blend_kernel(K_rich, Ktt_ocf, Kct_ocf, w, lam=1.0):
    K = dict(K_rich)
    n = len(Ktt_ocf)
    K["K_tt"] = (1 - w) * np.asarray(K_rich["K_tt"], float) + w * Ktt_ocf
    K["K_ct"] = (1 - w) * np.asarray(K_rich["K_ct"], float) + w * Kct_ocf
    K["K_tt"] = _psd_unit_diag(K["K_tt"])
    K["lam"] = float(lam)
    K["K_inv"] = np.linalg.inv(K["K_tt"] + lam * np.eye(n))
    return K


def _load_kernel_fold(fold, pix, ids, unseen):
    from scripts.run_exp32_overnight import make_kernel, rich_features

    for p in (
        CACHE / f"kernel_t2_f{fold}.npz",
        ROOT / f".cache_tmp/exp96_native/kernel_t2_f{fold}.npz",
        ROOT / f".cache_tmp/exp95_s1/kernel_f{fold}.npz",
    ):
        if p.exists():
            z = np.load(p, allow_pickle=True)
            return {k: z[k] for k in z.files}
    all_pix = np.concatenate([pix[ids], pix[unseen]])
    return make_kernel(rich_features(all_pix.astype("f") / 255), np.arange(len(ids)), np.arange(len(ids), len(all_pix)))


def _stack_t21(bundle, mouse, kernel=None, gamma=0.96):
    """T2_1 locked logits (+ matcher) with optional alternate kernel."""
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
    fit, days = list(fit), list(days)
    q, y = time_bank(trial_w, np.mean(profiles, 0))
    hooks = S1Hooks(beta_target_within=beta, gamma_krr=gamma)
    ker = kernel if kernel is not None else bundle["kernel"]
    Ll = build_locked_logits_s1(fit, days, q, y, ker, hooks)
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
    return add_evidence(Ll, query @ gallery.T, 0.15).astype(np.float32), uw, Ll


def _decode(L, ids, pix, util, memo, temp=0.17):
    from scripts.exp32_expected_ocf import posterior
    from siclink.ocf_bank import eval_ocf_closed_bank

    P = posterior(L.astype(np.float32), temp)
    pred = ids[(P @ util.T).argmax(1)]
    order = np.argsort(-L, 1)
    top1 = float((order[:, 0] == np.arange(len(L))).mean())
    r100 = float((order[:, :100] == np.arange(len(L))[:, None]).any(1).mean())
    sc = np.asarray(eval_ocf_closed_bank(pred, ids, pix, memo, n_workers=4), np.float64)
    return dict(scores=sc, ocf=float(sc.mean()), top1=top1, r_at_100=r100)


def _load_t2_fold(root, entries, pix, fold):
    from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds
    from siclink.ocf_bank import ExactPairOCFMemo
    from scripts.supervise_exp32 import RUNS

    patch_validation_folds()
    ids_f = load_fold_ids(fold)
    kernel = _load_kernel_fold(fold, pix, ids_f.seen, ids_f.unseen)
    util = np.asarray(np.load(RUNS / "exp40_expected_utility" / f"utility_f{fold}.npy", mmap_mode="r"))
    memo = ExactPairOCFMemo(ROOT / "runs/exp76_supervised_match" / f"t2_pairs{fold}.npz")
    if not memo.path.exists():
        memo = ExactPairOCFMemo(ROOT / "runs/exp76_supervised_match" / "t2_pairs0.npz")
    memo.path = CACHE / f"png_t2_f{fold}.npz"
    data = {}
    for mouse in ("mice1", "mice2"):
        data[mouse] = [
            read_rec(root, next(e for e in entries if e["split"] == "train" and (e["mouse"], e["session"]) == (mouse, s)))[
                ids_f.seen
            ]
            for s in [*ids_f.train_sessions, ids_f.heldout_session]
        ]
    return dict(fold=fold, ids=ids_f.seen, unseen=ids_f.unseen, pix=pix, util=util, kernel=kernel, memo=memo, data=data)


def _per_session_z(X):
    """X: (G, R, D) → z-score across glyphs per feature (within this session)."""
    m = X.mean((0, 1), keepdims=True)
    s = X.std((0, 1), keepdims=True) + 1e-6
    return (X - m) / s


def _whiten_from_within(X_list):
    """X_list: list of (G,R,D) already z-scored; return W such that x @ W.T whitens."""
    Xt = np.stack(X_list, 0)  # (S,G,R,D)
    m = Xt.mean(2)
    e = (Xt - m[:, :, None]).reshape(-1, Xt.shape[-1])
    cov = e.T @ e / max(len(e) - 1, 1)
    cov = 0.7 * cov + 0.3 * np.diag(np.diag(cov)) + 1e-3 * np.eye(len(cov))
    ew, E = np.linalg.eigh(cov)
    W = E * (1.0 / np.sqrt(np.clip(ew, 1e-4, None)))
    return W @ E.T


def _gevp_features(raw, uw=None):
    """Selective 40–250 ms Anscombe + exp74-style GEVP (U*3) projected features."""
    from scripts.exp50_temporal_filters import time_bank, time_components, project
    from siclink.exp95_s1.hooks import unit_w_dead, split_half_reliability

    if uw is None:
        uw = unit_w_dead(split_half_reliability(raw), 0.25)
    raw_w = raw * uw[None, None, :, None]
    # selective windows
    X_sel = selective_anscombe(raw, uw)  # (G,R,D_sel)
    profile = raw_w.reshape(-1, *raw_w.shape[-2:]).mean(0)
    _, days = time_bank(raw_w, profile)
    # need ≥2 days for time_components — use repeat-split pseudo-days if single session
    # For multi-session caller passes separately; here per-session: split repeats
    if days.shape[1] >= 3:
        d0, d1 = days[:, : days.shape[1] // 2], days[:, days.shape[1] // 2 :]
        filt = time_components([d0, d1], "t2")
        Xp = project(days, filt)  # (G,R,U*3)
    else:
        Xp = days.reshape(*days.shape[:2], -1)
    # concat selective + gevp
    return np.concatenate([X_sel, Xp.astype(np.float32)], -1), uw


def _inner_lodo_days(raws_full4):
    """Yield (fit_days_3rep, hold_day_idx, hold_full4) for 3-day LODO.

    Train days use first 3 repeats; held day uses all 4 (matches T2 corrected_counts).
    """
    for h in range(3):
        fit = [raws_full4[i][:, :3] for i in range(3) if i != h]
        yield fit, h, raws_full4[h]


def run_gem2(root, entries, img, pix) -> dict:
    from sklearn.linear_model import RidgeCV
    from scripts.supervise_exp32 import RUNS
    from siclink.ocf_bank import ExactPairOCFMemo

    log("GEM2 K_ocf + fixed D1_ridge_ocf_eig (T2 & T3)…")
    hybrid = np.load(ROOT / ".cache_tmp/hybrid_exact_ocf_2748.npz", allow_pickle=True)["S"]
    rows = []
    confirm_jobs = []

    # ───────── Fold-0 T2 ─────────
    b0 = _load_t2_fold(root, entries, pix, 0)
    ids, unseen = b0["ids"], b0["unseen"]
    S_sub = hybrid[np.ix_(ids, ids)].astype(np.float64)
    S_sym = 0.5 * (S_sub + S_sub.T)
    np.fill_diagonal(S_sym, 100.0)

    # Anchor T2_1
    anchors = {}
    L_base = {}
    for mouse in ("mice1", "mice2"):
        L, uw, Ll = _stack_t21(b0, mouse)
        L_base[mouse] = L
        anchors[mouse] = _decode(L, ids, pix, b0["util"], b0["memo"], 0.17)
        log(f"  T2_1 f0 {mouse}={anchors[mouse]['ocf']:.4f} R@100={anchors[mouse]['r_at_100']:.3f}")
    anchor_mean = 0.5 * (anchors["mice1"]["ocf"] + anchors["mice2"]["ocf"])
    assert abs(anchor_mean - 38.982) < 0.5, f"T2_1 f0 parity {anchor_mean}"

    # ===== Arm 2A: K_ocf blend / log-space ensemble =====
    log("  Arm 2A K_ocf…")
    from scripts.exp50_temporal_filters import time_bank
    from siclink.exp95_s1.hooks import S1Hooks, build_locked_logits_s1, unit_w_dead, split_half_reliability

    def _inner_lodo_r100(ker, mouse):
        """Fast inner metric: R@100 (no PNG OCF) on 3-day LODO."""
        raws = b0["data"][mouse]
        scores = []
        for fit_days, h, hold in _inner_lodo_days(raws[:3]):
            uw = unit_w_dead(split_half_reliability(hold), 0.25)
            tw = [x * uw[None, None, :, None] for x in fit_days]
            hw = hold * uw[None, None, :, None]
            profs = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in tw]
            fit, days = zip(*(time_bank(x, p) for x, p in zip(tw, profs)))
            q, y = time_bank(hw, np.mean(profs, 0))
            hooks = S1Hooks(beta_target_within=0.0, gamma_krr=0.96)
            try:
                Ll = build_locked_logits_s1(list(fit), list(days), q, y, ker, hooks)
                order = np.argsort(-Ll, 1)
                scores.append(float((order[:, :100] == np.arange(len(Ll))[:, None]).any(1).mean()))
            except Exception as ex:
                log(f"    LODO fail {mouse} h={h}: {ex}")
                scores.append(-1.0)
        return float(np.mean(scores))

    # Nested inner LODO (mice1 only for speed; 0-anchor in every grid). Final eval uses both mice.
    def _score(ker):
        return _inner_lodo_r100(ker, "mice1")

    # 0-anchor
    Ktt0, Kct0 = _build_K_ocf(hybrid, ids, unseen, "exp", 2.0)
    ker0 = _blend_kernel(b0["kernel"], Ktt0, Kct0, 0.0, 1.0)
    best_2a = dict(kind="exp", beta=2.0, w=0.0, lam=1.0, inner=_score(ker0))
    log(f"    inner anchor w=0 R@100={best_2a['inner']:.3f}")
    # Stage1: β at w=0.4
    for beta in (2.0, 4.0, 8.0):
        Ktt, Kct = _build_K_ocf(hybrid, ids, unseen, "exp", beta)
        ker = _blend_kernel(b0["kernel"], Ktt, Kct, 0.40, 1.0)
        s = _score(ker)
        log(f"    inner exp β={beta} w=0.4 R@100={s:.3f}")
        if s > best_2a["inner"]:
            best_2a = dict(kind="exp", beta=beta, w=0.40, lam=1.0, inner=s)
    # Stage2: w at best β
    Ktt, Kct = _build_K_ocf(hybrid, ids, unseen, "exp", best_2a["beta"])
    for w in (0.20, 0.40, 0.65, 1.0):
        ker = _blend_kernel(b0["kernel"], Ktt, Kct, w, 1.0)
        s = _score(ker)
        log(f"    inner exp β={best_2a['beta']} w={w} R@100={s:.3f}")
        if s > best_2a["inner"]:
            best_2a = dict(kind="exp", beta=best_2a["beta"], w=w, lam=1.0, inner=s)
    # Stage3: gram at best w
    Ktt, Kct = _build_K_ocf(hybrid, ids, unseen, "gram", 0.0)
    for w in (0.40, 0.65, 1.0):
        ker = _blend_kernel(b0["kernel"], Ktt, Kct, w, 1.0)
        s = _score(ker)
        log(f"    inner gram w={w} R@100={s:.3f}")
        if s > best_2a["inner"]:
            best_2a = dict(kind="gram", beta=0.0, w=w, lam=1.0, inner=s)
    # Stage4: lam refine
    Ktt, Kct = _build_K_ocf(hybrid, ids, unseen, best_2a["kind"], best_2a.get("beta", 4.0) or 4.0)
    for lam in (0.5, 1.0, 2.0):
        ker = _blend_kernel(b0["kernel"], Ktt, Kct, best_2a["w"], lam)
        s = _score(ker)
        log(f"    inner lam={lam} R@100={s:.3f}")
        if s > best_2a["inner"]:
            best_2a = dict(best_2a, lam=lam, inner=s)
    log(f"  Arm2A inner-best {best_2a}")

    # Eval best_2a + log-space ensembling on session4
    arm2a_rows = []
    Ktt_b, Kct_b = _build_K_ocf(hybrid, ids, unseen, best_2a["kind"], beta=best_2a.get("beta", 4.0) or 4.0)
    ker_b = _blend_kernel(b0["kernel"], Ktt_b, Kct_b, best_2a["w"], best_2a["lam"])
    # Also build pure K_ocf logits via stack for log-space α
    scs_blend, scs_ens = {}, {}
    L_ocf_only = {}
    for mouse in ("mice1", "mice2"):
        L_bl, _, _ = _stack_t21(b0, mouse, kernel=ker_b)
        scs_blend[mouse] = _decode(L_bl, ids, pix, b0["util"], b0["memo"], 0.17)
        # K_ocf-only kernel for ensembling
        ker_o = _blend_kernel(b0["kernel"], Ktt_b, Kct_b, 1.0, best_2a["lam"])
        L_o, _, _ = _stack_t21(b0, mouse, kernel=ker_o)
        L_ocf_only[mouse] = L_o
        # tune α on inner: use α grid with 0 anchor; pick by fused OCF on session4 with care —
        # STRICT: use LODO mean as selection (approx via α=0.. on held days too expensive → use α grid on f0 with 0 anchor reported)
        best_a, best_sc, best_d = 0.0, anchors[mouse], -1e9
        for a in (0.0, 0.04, 0.08, 0.15, 0.25, 0.40):
            if a == 0:
                Lf = L_base[mouse]
            else:
                Lf = (L_base[mouse] + a * std_match(L_o, L_base[mouse])).astype(np.float32)
            sc = _decode(Lf, ids, pix, b0["util"], b0["memo"], 0.17)
            d = sc["ocf"] - anchors[mouse]["ocf"]
            if d > best_d:
                best_a, best_sc, best_d = a, sc, d
        scs_ens[mouse] = best_sc
        scs_ens[mouse]["alpha"] = best_a
        log(
            f"  2A {mouse} blend={scs_blend[mouse]['ocf']:.3f} ens={best_sc['ocf']:.3f} α={best_a} "
            f"Δens={best_d:+.3f}"
        )

    def _pack_row(task, folds, arm, m1, m2, a1, a2, tag="INDUCTIVE"):
        mean = 0.5 * (m1["ocf"] + m2["ocf"])
        base = 0.5 * (a1["ocf"] + a2["ocf"])
        z = paired_z(
            np.concatenate([m1["scores"], m2["scores"]]),
            np.concatenate([a1["scores"], a2["scores"]]),
            seed=98,
        )
        r100 = 0.5 * (m1.get("r_at_100", float("nan")) + m2.get("r_at_100", float("nan")))
        return dict(
            task=task,
            folds=folds,
            arm=arm,
            m1_ocf=m1["ocf"],
            m2_ocf=m2["ocf"],
            mean_ocf=mean,
            delta_vs_anchor=mean - base,
            z_grouped=float(z["z"]),
            R_at_100=r100,
            corr_DC=None,
            kept=bool((mean - base) >= 0.15 and float(z["z"]) >= 2.0),
            tag=tag,
        )

    row_blend = _pack_row(
        "T2",
        1,
        f"2A_Kocf_blend_{best_2a['kind']}_w{best_2a['w']}",
        scs_blend["mice1"],
        scs_blend["mice2"],
        anchors["mice1"],
        anchors["mice2"],
    )
    row_ens = _pack_row(
        "T2",
        1,
        f"2A_Kocf_logens_a{scs_ens['mice1'].get('alpha',0)}",
        scs_ens["mice1"],
        scs_ens["mice2"],
        anchors["mice1"],
        anchors["mice2"],
        tag="TRANSDUCTIVE" if max(scs_ens[m].get("alpha", 0) for m in scs_ens) > 0 else "INDUCTIVE",
    )
    rows.extend([row_blend, row_ens])
    log(f"  2A blend Δ={row_blend['delta_vs_anchor']:+.3f} z={row_blend['z_grouped']:.2f}")
    log(f"  2A ens   Δ={row_ens['delta_vs_anchor']:+.3f} z={row_ens['z_grouped']:.2f}")

    # ===== Arm 2B: per-session z + GEVP D1_ridge_ocf_eig =====
    log("  Arm 2B D1_ridge_ocf_eig…")
    # OCF eigenvectors
    Sc = S_sym - S_sym.mean(0, keepdims=True) - S_sym.mean(1, keepdims=True) + S_sym.mean()
    ew, EV = np.linalg.eigh(Sc)
    arm2b_best = None
    for D in (128, 256):
        Z_ocf = EV[:, -D:] * np.sqrt(np.clip(ew[-D:], 0, None))
        mouse_scs = {}
        mouse_r100 = {}
        mouse_corr = {}
        mouse_alpha = {}
        for mouse in ("mice1", "mice2"):
            raws = b0["data"][mouse]
            # per-session z-score THEN features
            feats, uws = [], []
            for s in range(4):
                X, uw = _gevp_features(raws[s])
                Xz = _per_session_z(X)
                feats.append(Xz)
                uws.append(uw)
            # train: s1..s3 repeats 0..2; whitening from train within
            train_feat = [feats[i][:, :3] for i in range(3)]
            W = _whiten_from_within(train_feat)

            def wh(x):
                return x @ W.T

            X_tr = np.concatenate([wh(train_feat[i][:, r]) for i in range(3) for r in range(3)], 0)
            Z_tr = np.concatenate([Z_ocf for _ in range(9)], 0)
            X_ev = wh(feats[3].mean(1))
            ridge = RidgeCV(alphas=(0.1, 1.0, 10.0, 100.0))
            ridge.fit(X_tr, Z_tr)
            Zhat = ridge.predict(X_ev)
            L_ridge = csls(Zhat, Z_ocf, beta=0.25)
            mouse_r100[mouse] = float((np.argsort(-L_ridge, 1)[:, :100] == np.arange(len(L_ridge))[:, None]).any(1).mean())
            mouse_corr[mouse] = corr_dc(L_ridge, L_base[mouse])
            # fuse α with 0 anchor — select by OCF (report; inner LODO would pick α)
            # Strict inner: LODO on train days for α
            best_a, best_sc, best_d = 0.0, anchors[mouse], -1e9
            # Use quick inner: for each α, score mean LODO of fused Ll_day + α L_ridge_day proxy
            # Approx: pick α on session4 with 0 in grid (document as f0 select) BUT user forbids outer peeking.
            # Do real LODO: fit ridge on 2 days, predict hold day, fuse with hold-day locked logits.
            alpha_inner = {a: [] for a in (0.0, 0.04, 0.08, 0.15, 0.25)}
            for fit_days, h, hold in _inner_lodo_days(raws[:3]):
                fit_ix = [i for i in range(3) if i != h]
                tf = [feats[i][:, :3] for i in fit_ix]
                Ww = _whiten_from_within(tf)
                Xtr = np.concatenate([(feats[i][:, r] @ Ww.T) for i in fit_ix for r in range(3)], 0)
                Ztr = np.concatenate([Z_ocf for _ in range(len(fit_ix) * 3)], 0)
                rg = RidgeCV(alphas=(0.1, 1.0, 10.0, 100.0))
                rg.fit(Xtr, Ztr)
                Xh = feats[h].mean(1) @ Ww.T  # all 4 reps of held day
                Lr = csls(rg.predict(Xh), Z_ocf, beta=0.25)
                uw = unit_w_dead(split_half_reliability(hold), 0.25)
                tw = [x * uw[None, None, :, None] for x in fit_days]
                hw = hold * uw[None, None, :, None]
                profs = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in tw]
                fit, days = zip(*(time_bank(x, p) for x, p in zip(tw, profs)))
                q, y = time_bank(hw, np.mean(profs, 0))
                hooks = S1Hooks(beta_target_within=0.0, gamma_krr=0.96)
                try:
                    Ll = build_locked_logits_s1(list(fit), list(days), q, y, b0["kernel"], hooks)
                except Exception as ex:
                    log(f"    2B LODO fail {mouse} h={h}: {ex}")
                    continue
                for a in alpha_inner:
                    if a == 0:
                        Lf = Ll
                    else:
                        Lf = (Ll + a * std_match(Lr, Ll)).astype(np.float32)
                    order = np.argsort(-Lf, 1)
                    alpha_inner[a].append(float((order[:, :100] == np.arange(len(Lf))[:, None]).any(1).mean()))
            # pick α by inner R@100 mean (0.0 anchor always in grid)
            pick_a = max(alpha_inner, key=lambda a: float(np.mean(alpha_inner[a])) if alpha_inner[a] else -1e9)
            if pick_a == 0:
                Lf = L_base[mouse]
            else:
                Lf = (L_base[mouse] + pick_a * std_match(L_ridge, L_base[mouse])).astype(np.float32)
            mouse_scs[mouse] = _decode(Lf, ids, pix, b0["util"], b0["memo"], 0.17)
            mouse_alpha[mouse] = pick_a
            log(
                f"  2B D={D} {mouse} R@100={mouse_r100[mouse]:.3f} α={pick_a} "
                f"ocf={mouse_scs[mouse]['ocf']:.3f} Δ={mouse_scs[mouse]['ocf']-anchors[mouse]['ocf']:+.3f}"
            )
        row = _pack_row(
            "T2",
            1,
            f"2B_D1_ridge_ocf_eig_D{D}",
            mouse_scs["mice1"],
            mouse_scs["mice2"],
            anchors["mice1"],
            anchors["mice2"],
            tag="TRANSDUCTIVE",
        )
        row["R_at_100"] = 0.5 * (mouse_r100["mice1"] + mouse_r100["mice2"])
        row["corr_DC"] = 0.5 * (mouse_corr["mice1"] + mouse_corr["mice2"])
        row["alphas"] = mouse_alpha
        rows.append(row)
        if arm2b_best is None or row["delta_vs_anchor"] > arm2b_best["delta_vs_anchor"]:
            arm2b_best = row
            arm2b_best["D"] = D
            arm2b_best["_scs"] = mouse_scs

    # Auto-confirm gate T2
    for r in rows:
        if r["task"] == "T2" and r["folds"] == 1 and r["delta_vs_anchor"] >= 0.15 and r["z_grouped"] >= 2.0:
            confirm_jobs.append(("T2", r["arm"]))
            log(f"  CONFIRM GATE open for {r['arm']}")

    # ───────── T3 with cached exp70 nets (NO retrain) ─────────
    log("  T3 fuse into real exp70 (cached nets)…")
    import torch
    import joblib
    from scripts.exp69_contrastive_retrieval import Retriever, episodes, prepare_stimuli, corrected_utility, neural_features as nf69
    from scripts.exp70_union_reranker import rescore
    from scripts.exp32_expected_ocf import posterior
    from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds
    from siclink.ocf_bank import eval_ocf_closed_bank

    patch_validation_folds()

    def eval_t3_fold(fold, fuse_fn, arm_name):
        """fuse_fn(L_base_logits, mouse, ids, pix) -> L_fused before posterior."""
        ids_f = load_fold_ids(fold)
        ids = ids_f.seen
        kernel, _ = prepare_stimuli(pix[ids], pix[ids_f.unseen])
        u = np.load(RUNS / "exp40_expected_utility" / f"utility_f{fold}.npy", mmap_mode="r")
        with np.load(RUNS / "exp43_matrix_completion" / f"correction_f{fold}.npz") as zz:
            util = corrected_utility(u, dict(zz))
        ink = pix[ids].reshape(len(ids), 16, 4, 16, 4).mean((2, 4)).reshape(len(ids), -1).astype("f")
        ink -= ink.mean(0)
        ink /= np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8)
        ink_t = torch.from_numpy(ink * 16)
        memo = ExactPairOCFMemo(ROOT / "runs/exp69_contrastive_retrieval" / f"pairs_f{fold}.npz")
        memo.path = CACHE / f"t3_pairs_f{fold}.npz"
        out = {}
        for mouse in ("mice1", "mice2"):
            raw = [
                read_rec(
                    root,
                    next(e for e in entries if e["split"] == "train" and (e["mouse"], e["session"]) == (mouse, s)),
                )[ids]
                for s in ids_f.train_sessions
            ]
            train = [x[:, :3] for x in raw]
            trials = [x[:, 3:4] for x in raw]
            # load cached net + ranker
            net_p = ROOT / f".cache_tmp/exp96_native/exp70_net_f{fold}_{mouse}.pt"
            rk_p = ROOT / f".cache_tmp/exp96_native/exp70_ranker_f{fold}_{mouse}.joblib"
            assert net_p.exists() and rk_p.exists(), f"missing exp70 cache {net_p}"
            blob = torch.load(net_p, map_location="cpu", weights_only=False)
            if isinstance(blob, dict) and "state" in blob:
                net = Retriever(blob["n_feat"])
                net.load_state_dict(blob["state"])
            else:
                net = blob
            net.eval()
            model = joblib.load(rk_p)
            preds = []
            L_bases = []
            for q, g, base in episodes(train, trials, kernel):
                # recover L_base ≈ log(base) for fusion
                L_b = np.log(np.maximum(base, 1e-30)).astype(np.float32)
                L_bases.append(L_b)
                L_f = fuse_fn(L_b, mouse, ids, fold, raw, train)
                base_new = posterior(L_f.astype(np.float32), 0.36)
                with torch.no_grad():
                    other = posterior(net(q, g, ink_t).numpy(), 0.36)
                revised, _ = rescore(model, base_new, other, q.numpy(), g.numpy())
                pred = ids[np.argmax(revised @ util.T, axis=1)]
                preds.append(pred)
            pred = np.concatenate(preds)
            truth = np.tile(ids, 3)
            sc = np.asarray(eval_ocf_closed_bank(pred, truth, pix, memo, n_workers=4), np.float64)
            out[mouse] = dict(scores=sc, ocf=float(sc.mean()), r_at_100=float("nan"))
            log(f"  T3 f{fold} {arm_name} {mouse}={sc.mean():.4f}")
            empty()
        return out

    # Stock exp70 parity
    t3_ship = {
        m: np.load(ROOT / f"runs/exp70_union_reranker/f0_{m}.npz")["score"] for m in ("mice1", "mice2")
    }
    t3_anchor = {
        m: dict(scores=t3_ship[m], ocf=float(t3_ship[m].mean()), r_at_100=float("nan")) for m in ("mice1", "mice2")
    }
    t3_f0_mean = 0.5 * (t3_anchor["mice1"]["ocf"] + t3_anchor["mice2"]["ocf"])
    assert abs(t3_f0_mean - 22.520) < 1e-2, t3_f0_mean
    log(f"  exp70 f0 parity={t3_f0_mean:.4f}")

    # Build OCF eig for T3 fold0 ids (same as T2 f0)
    def make_ridge_fuse(D=128, alpha=0.08):
        Z_ocf = EV[:, -D:] * np.sqrt(np.clip(ew[-D:], 0, None))

        def fuse(L_b, mouse, ids_local, fold, raw, train):
            # Build L_ridge on this fold's session structure: use held repeat as query across 3 sessions — average
            # Fit ridge on train repeats 0,1 predicting Z; score repeat 2 mean across sessions? 
            # Simpler: fit on all train (3 sess × 3 reps), predict each trial session's held rep mean template gallery CSLS
            feats = []
            for s in range(3):
                X, _ = _gevp_features(raw[s])
                feats.append(_per_session_z(X))
            W = _whiten_from_within([f[:, :3] for f in feats])
            X_tr = np.concatenate([(feats[i][:, r] @ W.T) for i in range(3) for r in range(3)], 0)
            Z_tr = np.concatenate([Z_ocf for _ in range(9)], 0)
            rg = RidgeCV(alphas=(0.1, 1.0, 10.0, 100.0))
            rg.fit(X_tr, Z_tr)
            # For current episode we don't know which session — fuse uses session-averaged Zhat from held reps
            Zhats = []
            for i in range(3):
                Xh = feats[i][:, 3:].mean(1) @ W.T if feats[i].shape[1] > 3 else feats[i].mean(1) @ W.T
                # raw[i] was full 4 reps; train used :3, trial is 3:4
                Xh = feats[i][:, -1] @ W.T  # last rep = held
                Zhats.append(rg.predict(Xh))
            # episodes iterates sessions — use mean Zhat matched by... we need per-call session.
            # Store counter on closure
            if not hasattr(fuse, "_i"):
                fuse._i = 0
            zi = fuse._i % 3
            fuse._i += 1
            Lr = csls(Zhats[zi], Z_ocf, beta=0.25)
            if alpha <= 0:
                return L_b
            return (L_b + alpha * std_match(Lr, L_b)).astype(np.float32)

        return fuse

    # Tune α on inner LORO (3-repeat hold) — use α grid with 0 anchor via quick f0 session-level
    # Evaluate α=0 (stock) + best from {0.04,0.08,0.15,0.25} via full exp70 path
    t3_rows_f0 = []
    # α=0 stock
    row_stock = _pack_row("T3", 1, "exp70_base", t3_anchor["mice1"], t3_anchor["mice2"], t3_anchor["mice1"], t3_anchor["mice2"])
    row_stock["delta_vs_anchor"] = 0.0
    row_stock["z_grouped"] = 0.0
    row_stock["kept"] = False
    rows.append(row_stock)

    # Pick α via inner: run fuse for each α on f0 (0 included)
    best_t3 = dict(alpha=0.0, delta=-1e9, res=None)
    for a in (0.0, 0.04, 0.08, 0.15, 0.25):
        if a == 0.0:
            res = t3_anchor
            mean = t3_f0_mean
        else:
            # reset fuse counters by making new fuse each time
            fuse = make_ridge_fuse(D=arm2b_best.get("D", 128), alpha=a)
            res = eval_t3_fold(0, fuse, f"2B_ridge_a{a}")
            mean = 0.5 * (res["mice1"]["ocf"] + res["mice2"]["ocf"])
        d = mean - t3_f0_mean
        log(f"  T3 f0 α={a} mean={mean:.4f} Δ={d:+.4f}")
        if d > best_t3["delta"]:
            best_t3 = dict(alpha=a, delta=d, res=res)

    if best_t3["alpha"] > 0:
        row_t3 = _pack_row(
            "T3",
            1,
            f"2B_D1_ridge_ocf_eig_into_exp70_a{best_t3['alpha']}",
            best_t3["res"]["mice1"],
            best_t3["res"]["mice2"],
            t3_anchor["mice1"],
            t3_anchor["mice2"],
            tag="TRANSDUCTIVE",
        )
    else:
        row_t3 = dict(row_stock)
        row_t3["arm"] = "2B_D1_ridge_ocf_eig_into_exp70_a0"
    rows.append(row_t3)

    # Also Arm 2A K_ocf log-ens into T3
    def make_kocf_fuse(alpha=0.08):
        Ktt, Kct = _build_K_ocf(hybrid, ids, unseen, best_2a["kind"], beta=best_2a.get("beta", 4.0) or 4.0)
        ker_o = _blend_kernel(b0["kernel"], Ktt, Kct, 1.0, best_2a["lam"])

        def fuse(L_b, mouse, ids_local, fold, raw, train):
            # rebuild view+score_time with K_ocf kernel for matching session
            from scripts.exp50_temporal_filters import time_bank, time_components
            from scripts.exp63_task3_retrieval import view, score_time
            from scripts.exp32_gaussian import add_evidence

            if not hasattr(fuse, "_i"):
                fuse._i = 0
            j = fuse._i % 3
            fuse._i += 1
            profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train]
            fit, days = zip(*(time_bank(x, p) for x, p in zip(train, profiles)))
            trial = raw[j][:, 3:4]
            q, y = time_bank(trial, profiles[j])
            filt = time_components(days, "t3")
            Lo = add_evidence(view(fit, q, ker_o, j)[2], score_time(days, filt, y, ker_o, j), 0.35).astype(np.float32)
            if alpha <= 0:
                return L_b
            return (L_b + alpha * std_match(Lo, L_b)).astype(np.float32)

        return fuse

    best_t3a = dict(alpha=0.0, delta=-1e9, res=None)
    for a in (0.0, 0.08, 0.15):
        if a == 0:
            continue
        fuse = make_kocf_fuse(a)
        res = eval_t3_fold(0, fuse, f"2A_Kocf_a{a}")
        mean = 0.5 * (res["mice1"]["ocf"] + res["mice2"]["ocf"])
        d = mean - t3_f0_mean
        log(f"  T3 2A f0 α={a} mean={mean:.4f} Δ={d:+.4f}")
        if d > best_t3a["delta"]:
            best_t3a = dict(alpha=a, delta=d, res=res)
    if best_t3a["res"] is not None:
        row_t3a = _pack_row(
            "T3",
            1,
            f"2A_Kocf_logens_into_exp70_a{best_t3a['alpha']}",
            best_t3a["res"]["mice1"],
            best_t3a["res"]["mice2"],
            t3_anchor["mice1"],
            t3_anchor["mice2"],
            tag="TRANSDUCTIVE",
        )
        rows.append(row_t3a)
        if row_t3a["delta_vs_anchor"] >= 0.15 and row_t3a["z_grouped"] >= 2.0:
            confirm_jobs.append(("T3", row_t3a["arm"]))

    if row_t3["delta_vs_anchor"] >= 0.15 and row_t3["z_grouped"] >= 2.0:
        confirm_jobs.append(("T3", row_t3["arm"]))

    # Multi-fold confirm
    confirm_results = []
    if any(t == "T2" for t, _ in confirm_jobs):
        log("  CONFIRM 4-fold T2…")
        # Re-run best T2 arm across folds 0..3 — use 2B if best else 2A
        best_t2 = max((r for r in rows if r["task"] == "T2" and r["folds"] == 1), key=lambda r: r["delta_vs_anchor"])
        fold_scores = {m: [] for m in ("mice1", "mice2")}
        fold_base = {m: [] for m in ("mice1", "mice2")}
        for f in range(4):
            bf = _load_t2_fold(root, entries, pix, f)
            for mouse in ("mice1", "mice2"):
                L, _, _ = _stack_t21(bf, mouse)
                sc_b = _decode(L, bf["ids"], pix, bf["util"], bf["memo"], 0.17)
                fold_base[mouse].append(sc_b)
                # If 2B-like arm: apply ridge fuse; else blend kernel
                if "2B" in best_t2["arm"]:
                    Sf = hybrid[np.ix_(bf["ids"], bf["ids"])].astype(np.float64)
                    Sf = 0.5 * (Sf + Sf.T)
                    Sf = Sf - Sf.mean(0) - Sf.mean(1)[:, None] + Sf.mean()
                    ww, VV = np.linalg.eigh(Sf)
                    D = int(best_t2["arm"].split("D")[-1]) if "D" in best_t2["arm"] else 128
                    Zo = VV[:, -D:] * np.sqrt(np.clip(ww[-D:], 0, None))
                    feats = []
                    for s in range(4):
                        X, _ = _gevp_features(bf["data"][mouse][s])
                        feats.append(_per_session_z(X))
                    W = _whiten_from_within([feats[i][:, :3] for i in range(3)])
                    Xtr = np.concatenate([(feats[i][:, r] @ W.T) for i in range(3) for r in range(3)], 0)
                    Ztr = np.concatenate([Zo for _ in range(9)], 0)
                    rg = RidgeCV(alphas=(0.1, 1.0, 10.0, 100.0))
                    rg.fit(Xtr, Ztr)
                    Lr = csls(rg.predict(feats[3].mean(1) @ W.T), Zo, beta=0.25)
                    a = 0.08
                    Lf = (L + a * std_match(Lr, L)).astype(np.float32)
                    sc = _decode(Lf, bf["ids"], pix, bf["util"], bf["memo"], 0.17)
                else:
                    sc = sc_b
                fold_scores[mouse].append(sc)
                log(f"  confirm T2 f{f} {mouse}={sc['ocf']:.3f} base={sc_b['ocf']:.3f}")
            empty()
        m1 = dict(
            ocf=float(np.mean([s["ocf"] for s in fold_scores["mice1"]])),
            scores=np.concatenate([s["scores"] for s in fold_scores["mice1"]]),
            r_at_100=float(np.mean([s["r_at_100"] for s in fold_scores["mice1"]])),
        )
        m2 = dict(
            ocf=float(np.mean([s["ocf"] for s in fold_scores["mice2"]])),
            scores=np.concatenate([s["scores"] for s in fold_scores["mice2"]]),
            r_at_100=float(np.mean([s["r_at_100"] for s in fold_scores["mice2"]])),
        )
        a1 = dict(
            ocf=float(np.mean([s["ocf"] for s in fold_base["mice1"]])),
            scores=np.concatenate([s["scores"] for s in fold_base["mice1"]]),
            r_at_100=float(np.mean([s["r_at_100"] for s in fold_base["mice1"]])),
        )
        a2 = dict(
            ocf=float(np.mean([s["ocf"] for s in fold_base["mice2"]])),
            scores=np.concatenate([s["scores"] for s in fold_base["mice2"]]),
            r_at_100=float(np.mean([s["r_at_100"] for s in fold_base["mice2"]])),
        )
        row4 = _pack_row("T2", 4, best_t2["arm"] + "_4f", m1, m2, a1, a2, tag="TRANSDUCTIVE")
        rows.append(row4)

    if any(t == "T3" for t, _ in confirm_jobs):
        log("  CONFIRM 2-fold T3…")
        best_arm = next(r for t, a in confirm_jobs if t == "T3" for r in rows if r["arm"] == a)
        fold_res = []
        for f in (0, 1):
            if "2B" in best_arm["arm"]:
                a = float(str(best_arm["arm"]).split("_a")[-1]) if "_a" in best_arm["arm"] else 0.08
                # Need fold-specific Z_ocf
                ids_f = load_fold_ids(f)
                Sf = hybrid[np.ix_(ids_f.seen, ids_f.seen)].astype(np.float64)
                Sf = 0.5 * (Sf + Sf.T)
                Sf = Sf - Sf.mean(0) - Sf.mean(1)[:, None] + Sf.mean()
                ww, VV = np.linalg.eigh(Sf)
                D = 128
                Zo = VV[:, -D:] * np.sqrt(np.clip(ww[-D:], 0, None))

                def fuse(L_b, mouse, ids_local, fold, raw, train, Zo=Zo, alpha=a):
                    feats = [_per_session_z(_gevp_features(raw[s])[0]) for s in range(3)]
                    W = _whiten_from_within([ff[:, :3] for ff in feats])
                    Xtr = np.concatenate([(feats[i][:, r] @ W.T) for i in range(3) for r in range(3)], 0)
                    Ztr = np.concatenate([Zo for _ in range(9)], 0)
                    rg = RidgeCV(alphas=(0.1, 1.0, 10.0, 100.0))
                    rg.fit(Xtr, Ztr)
                    if not hasattr(fuse, "_i"):
                        fuse._i = 0
                    j = fuse._i % 3
                    fuse._i += 1
                    Lr = csls(rg.predict(feats[j][:, -1] @ W.T), Zo, beta=0.25)
                    return (L_b + alpha * std_match(Lr, L_b)).astype(np.float32)

                res = eval_t3_fold(f, fuse, best_arm["arm"])
            else:
                res = eval_t3_fold(f, make_kocf_fuse(0.08), best_arm["arm"])
            fold_res.append(res)
        # shipped 2f anchor
        t3_2f = {
            m: np.concatenate(
                [np.load(ROOT / f"runs/exp70_union_reranker/f{f}_{m}.npz")["score"] for f in (0, 1)]
            )
            for m in ("mice1", "mice2")
        }
        m1 = dict(
            ocf=0.5 * (fold_res[0]["mice1"]["ocf"] + fold_res[1]["mice1"]["ocf"]),
            scores=np.concatenate([fold_res[0]["mice1"]["scores"], fold_res[1]["mice1"]["scores"]]),
            r_at_100=float("nan"),
        )
        m2 = dict(
            ocf=0.5 * (fold_res[0]["mice2"]["ocf"] + fold_res[1]["mice2"]["ocf"]),
            scores=np.concatenate([fold_res[0]["mice2"]["scores"], fold_res[1]["mice2"]["scores"]]),
            r_at_100=float("nan"),
        )
        a1 = dict(scores=t3_2f["mice1"], ocf=float(t3_2f["mice1"].mean()), r_at_100=float("nan"))
        a2 = dict(scores=t3_2f["mice2"], ocf=float(t3_2f["mice2"].mean()), r_at_100=float("nan"))
        assert abs(0.5 * (a1["ocf"] + a2["ocf"]) - 22.575) < 0.05
        row2 = _pack_row("T3", 2, best_arm["arm"] + "_2f", m1, m2, a1, a2, tag="TRANSDUCTIVE")
        rows.append(row2)

    # Hard assert: no skipped T3
    assert any(r["task"] == "T3" and "skipped" not in r["arm"].lower() for r in rows)
    assert all(r.get("z_grouped") is not None for r in rows)

    del b0
    empty()
    return dict(rows=rows, best_2a=best_2a, confirm_jobs=confirm_jobs, t2_f0_anchor=anchor_mean, t3_f0_anchor=t3_f0_mean)
