"""Gem 1 — bug-proof CAND_BITS / real L79 split-half + OOS gallery forensic."""
from __future__ import annotations

import numpy as np

from siclink.exp98_truth.common import CACHE, bbox_stats, empty, load_cand_bits, log, read_rec


def _sinkhorn_stats(L, temp=0.22):
    from scripts.exp32_expected_ocf import posterior

    L = np.asarray(L, np.float32)
    assert not np.allclose(L, L.T, atol=1e-5), "L is symmetric — self-gallery bug"
    P = posterior(L, temp)
    mx = P.max(1)
    s = np.sort(L, 1)
    return dict(maxP_p50=float(np.median(mx)), margin_p50=float(np.median(s[:, -1] - s[:, -2])))


def _l79_block(fit_raw, query_raw_list, kernel, ops, n_repeat):
    """Exact L79: latency_features → estimates → SpatialEvidence.score → refine_unseen."""
    from scripts.exp32_promoted import latency_features, refine_unseen
    from scripts.exp32_task1_agreement import estimates
    from scripts.exp39_spatial_evidence import SpatialEvidence

    profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in fit_raw]
    fit = [latency_features(x, p) for x, p in zip(fit_raw, profiles)]
    # query_raw_list: one cube per fit session (G, R_half, U, T)
    q = [latency_features(x, p) for x, p in zip(query_raw_list, profiles)]
    r, w, _ = estimates(fit, kernel, None)
    model = SpatialEvidence(fit, kernel, ops)
    aux = [model.score(x, i, w[i], True) for i, x in enumerate(q)]
    _, ls = refine_unseen([x.sum(1) for x in q], r, w, aux, n_repeat, True)
    L = np.mean(np.stack([np.asarray(x, np.float32) for x in ls], 0), 0)
    return L


def _kernel_ops(pix_seen, bank):
    from scripts.run_exp32_overnight import make_kernel, rich_features
    from scripts.exp39_spatial_evidence import spatial_operators

    xy = np.concatenate([pix_seen.astype("f") / 255, bank.astype("f") / 255])
    ids = np.arange(len(pix_seen))
    unknown = np.arange(len(pix_seen), len(xy))
    K = make_kernel(rich_features(xy), ids, unknown)
    ops = spatial_operators(xy, ids, unknown, K)
    return K, ops


def run_gem1(root, entries, img, pix) -> dict:
    from siclink.validation import make_fold_splits
    from siclink.exp28_krr_assign.baseline import load_block

    log("GEM1 real L79 split-half + OOS CAND forensic…")
    folds = make_fold_splits(img, seed=0)
    f0 = folds[0]
    H340 = f0.unseen_targets
    seen0 = f0.seen_targets
    # Fold-4 is the published-font Task1 gallery fold (not in make_fold_splits's 4 day-folds)
    from siclink.exp84_forward_v1_twin.v3_gallery import unseen_ids as gallery_unseen

    unseen4 = gallery_unseen(img, 4)
    seen4 = np.setdiff1d(np.arange(len(img)), unseen4)
    assert len(H340) == 340 and len(unseen4) == 340 and len(seen4) == 2408

    cand = load_cand_bits()
    geom = dict(cand=bbox_stats(cand), train=bbox_stats(pix))
    shift = float(
        np.linalg.norm(np.asarray(geom["cand"]["mean_centroid"]) - np.asarray(geom["train"]["mean_centroid"]))
    )
    scale = abs(geom["cand"]["mean_ink"] - geom["train"]["mean_ink"]) / max(geom["train"]["mean_ink"], 1e-6)
    geom.update(
        centroid_shift_px=shift,
        ink_rel_diff=float(scale),
        flag_shift=bool(shift >= 1.0),
        flag_scale=bool(scale >= 0.05),
    )
    log(f"  geometry shift={shift:.3f}px ink_rel={scale:.3f}")

    rows = {}
    for mouse in ("mice1", "mice2"):
        # ---- CV B_R16 on f4: per-session 4 reps → half A = first 2 / half B = last 2 (8v8) ----
        sess_names = ("session1", "session2", "session3", "session4")
        fit4 = [
            read_rec(root, next(e for e in entries if e["split"] == "train" and e["mouse"] == mouse and e["session"] == s))[
                seen4
            ]
            for s in sess_names
        ]
        q_sess = [
            read_rec(root, next(e for e in entries if e["split"] == "train" and e["mouse"] == mouse and e["session"] == s))[
                unseen4
            ]
            for s in sess_names
        ]
        # Also build literal 16-rep cube for documentation
        B = np.concatenate(q_sess, axis=1)
        assert B.shape[1] == 16
        K4, ops4 = _kernel_ops(pix[seen4], pix[unseen4])
        qA = [x[:, :2] for x in q_sess]  # 4×2 = 8 reps
        qB = [x[:, 2:] for x in q_sess]
        L_a = _l79_block(fit4, qA, K4, ops4, n_repeat=2)
        L_b = _l79_block(fit4, qB, K4, ops4, n_repeat=2)
        assert not np.allclose(L_a, L_a.T, atol=1e-5)
        assert not np.allclose(L_b, L_b.T, atol=1e-5)
        agree_cv = float((L_a.argmax(1) == L_b.argmax(1)).mean())
        assert agree_cv < 0.99, f"agree_B_R16_8v8={agree_cv} saturated — self-gallery?"
        # Sinkhorn on full-4-rep L79 (not 0.5*(A+B) shortcut for maxP — use all reps)
        L_full = _l79_block(fit4, q_sess, K4, ops4, n_repeat=4)
        sk_cv = _sinkhorn_stats(L_full)
        log(f"  {mouse} B_R16 8v8 agree={agree_cv:.3f} maxP50={sk_cv['maxP_p50']:.3f}")

        # ---- Public R20 session1 10v10 ----
        e1 = next(
            e
            for e in entries
            if e.get("split") == "test"
            and e["mouse"] == mouse
            and e["session"] == "session1"
            and "task1" in str(e.get("path"))
        )
        d = load_block(root / e1["path"], e1["n_units"], windows=[(i, i + 1) for i in range(25)])
        Pub = d["X"].reshape(340, 20, e1["n_units"], 25)
        fit_pub = [
            read_rec(root, next(e for e in entries if e["split"] == "train" and e["mouse"] == mouse and e["session"] == s))[
                seen0
            ]
            for s in sess_names
        ]
        Kp, ops_p = _kernel_ops(pix[seen0], cand)
        # Replicate single public query across 4 fit-session slots (standard open-set path)
        q0 = [Pub[:, :10]] * 4
        q1 = [Pub[:, 10:]] * 4
        L_p0 = _l79_block(fit_pub, q0, Kp, ops_p, n_repeat=10)
        L_p1 = _l79_block(fit_pub, q1, Kp, ops_p, n_repeat=10)
        assert not np.allclose(L_p0, L_p0.T, atol=1e-5)
        agree_pub = float((L_p0.argmax(1) == L_p1.argmax(1)).mean())
        assert agree_pub < 0.95, f"agree_pub_10v10={agree_pub} saturated"
        L_pub = _l79_block(fit_pub, [Pub] * 4, Kp, ops_p, n_repeat=20)
        assert not np.allclose(L_pub, L_pub.T, atol=1e-5)
        sk_pub = _sinkhorn_stats(L_pub)
        log(f"  {mouse} pub 10v10 agree={agree_pub:.3f} maxP50={sk_pub['maxP_p50']:.3f}")

        # ---- OOS CAND ∪ H340 (KRR fit on seen0 only; gallery 680) ----
        G680 = np.concatenate([cand, pix[H340]], 0)
        assert G680.shape == (680, 64, 64)
        K680, ops680 = _kernel_ops(pix[seen0], G680)
        L680 = _l79_block(fit_pub, [Pub] * 4, K680, ops680, n_repeat=20)
        assert L680.shape == (340, 680)
        top = L680.argmax(1)
        in_cand = float((top < 340).mean())
        in_h = float((top >= 340).mean())
        log(f"  {mouse} OOS Top1 in CAND={in_cand:.3f} in H340={in_h:.3f}")

        verdict = "HEALTHY_BANK" if in_cand >= 0.85 else ("WEAK_BANK" if in_cand >= 0.60 else "SUSPECT_BANK")
        if geom["flag_shift"] or geom["flag_scale"]:
            verdict += "+GEOM_FLAG"

        rows[mouse] = dict(
            real_L79_8v8_agree=agree_cv,
            real_L79_10v10_agree=agree_pub,
            real_L79_maxP_CV=sk_cv["maxP_p50"],
            real_L79_maxP_pub=sk_pub["maxP_p50"],
            real_L79_margin_CV=sk_cv["margin_p50"],
            real_L79_margin_pub=sk_pub["margin_p50"],
            OOS_pct_in_CAND=in_cand,
            OOS_pct_in_H340=in_h,
            bbox_shift_px=shift,
            verdict=verdict,
            exp88_ref_10v10={"mice1": 0.640, "mice2": 0.376}[mouse],
        )
        empty()

    return dict(per_mouse=rows, geometry=geom, H340_fold=0, B_R16_fold=4)
