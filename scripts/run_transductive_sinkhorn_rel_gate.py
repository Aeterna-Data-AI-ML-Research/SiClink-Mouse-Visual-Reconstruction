#!/usr/bin/env python3
"""TRANSDUCTIVE Sinkhorn (2408×2408) + Val-S2 unit-reliability mask on exp10 MT logits.

Full-fold Val-S2=2408, Val-S3=7224 (3×2408 session blocks). ALLOW_KAGGLE_SUBMIT=False.
Tag: TRANSDUCTIVE (docs/compliance.md).
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.update(
    MPLBACKEND="Agg",
    COPYFILE_DISABLE="1",
    PYTORCH_ENABLE_MPS_FALLBACK="1",
    PYTHONUNBUFFERED="1",
    PYTORCH_MPS_HIGH_WATERMARK_RATIO="0.0",
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from siclink.autoresearch.closed_set_cv import (
    CACHE,
    blend,
    explode,
    load_raw,
    pick_device,
    pool,
    soft_mbr,
)
from siclink.exp03_model import adapter_logits, soft_clip_np, train_residual_adapter
from siclink.features import load_pictures
from siclink.ocf_bank import ExactPairOCFMemo, csls_debias, eval_ocf_closed_bank, row_zscore
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root
from siclink.postprocess import binarize_glyphs
from siclink.validation import build_fold_protocol
from siclink.whitened_features import (
    contour_pca_targets,
    embed_whitened,
    fit_whitened_centroids,
    rank_gauss_block,
)

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "transductive_sinkhorn_rel"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
W_3VIEW = (0.45, 0.35, 0.20)
TAU_MBR, BETA, TOP_M = 0.75, 0.25, 32
N_REP, N_K4, N_K9 = 9, 3, 2
EPOCHS_CHAMP, EPOCHS_MT, SEED = 8, 6, 0
TAU_SK_GRID = (0.5, 0.75, 1.0, 1.5)
TAG = "TRANSDUCTIVE"


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_S(G: int = 2748) -> np.ndarray:
    z = np.load(HYBRID)
    S = z["S" if "S" in z.files else z.files[0]].astype(np.float32)
    np.fill_diagonal(S, 100.0)
    return S


def prepare_Zi(L: np.ndarray) -> np.ndarray:
    Zi0 = row_zscore(L)
    return csls_debias(Zi0, beta=BETA, hub_means=Zi0.mean(0))


def sinkhorn_knopp(L: np.ndarray, tau: float, n_iters: int = 20) -> np.ndarray:
    """Entropic Sinkhorn on row-zscored logits → doubly-ish stochastic P (rows sum 1)."""
    Lz = row_zscore(L)
    # stabilize
    M = Lz / float(tau)
    M = M - M.max(axis=1, keepdims=True)
    P = np.exp(M, dtype=np.float64)
    for _ in range(n_iters):
        P /= P.sum(axis=1, keepdims=True).clip(1e-12)
        P /= P.sum(axis=0, keepdims=True).clip(1e-12)
    P /= P.sum(axis=1, keepdims=True).clip(1e-12)
    return P.astype(np.float32)


def augment_rows(stack, classes, rng):
    C, R, D = stack.shape
    X1 = stack.reshape(C * R, D)
    y1 = np.repeat(classes, R)
    X4, y4 = [], []
    for gi in range(C):
        for _ in range(N_K4):
            pick = rng.choice(R, size=min(4, R), replace=False)
            X4.append(stack[gi, pick].mean(0))
            y4.append(classes[gi])
    X9, y9 = [], []
    for gi in range(C):
        for _ in range(N_K9):
            pick = rng.choice(R, size=min(8, R), replace=False)
            X9.append(stack[gi, pick].mean(0))
            y9.append(classes[gi])
    return (
        np.concatenate([X1, np.stack(X4), np.stack(X9)], 0),
        np.concatenate([y1, np.asarray(y4, np.int64), np.asarray(y9, np.int64)], 0),
    )


def build_pack(proto, mouse, targets, device):
    fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
    rg, cz = {}, {}
    for key, block in proto["blocks"].items():
        if not key.startswith(mouse + "/"):
            continue
        raw = load_raw(key, block)
        rg[key] = rank_gauss_block(raw)
        mu, sd = raw.mean(0), raw.std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        cz[key] = soft_clip_np((raw - mu) / sd)
    Xrg, y, _ = explode(rg, fit)
    Xcz, _, _ = explode(cz, fit)
    classes = np.array(sorted(np.unique(y)), np.int64)
    assert len(classes) == 2408, (mouse, len(classes))

    by_g: dict[int, list] = {}
    for it in fit:
        for m in it["members"]:
            by_g.setdefault(int(it["target"]), []).append(m)
    D = next(iter(rg.values())).shape[1]
    stack = np.zeros((len(classes), N_REP, D), np.float32)
    g2i = {int(g): i for i, g in enumerate(classes)}
    for g, mems in by_g.items():
        gi = g2i[g]
        reps = [rg[m.block_key][m.sample_index] for m in mems[:N_REP]]
        while len(reps) < N_REP:
            reps.append(reps[len(reps) % max(len(reps), 1)])
        stack[gi] = np.stack(reps[:N_REP], 0)

    st = fit_whitened_centroids(Xrg, y, pca_dim=256)
    st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)
    model_cz, _, p_cz = train_residual_adapter(
        embed_whitened(st_cz, Xcz), y, targets, device=device, epochs=max(6, EPOCHS_CHAMP // 2), seed=SEED
    )
    rng = np.random.default_rng(SEED)
    X_mt, y_mt = augment_rows(stack, classes, rng)
    model_mt, cls_mt, p_mt = train_residual_adapter(
        embed_whitened(st, X_mt), y_mt, targets, device=device, epochs=EPOCHS_MT, seed=SEED
    )
    assert np.array_equal(cls_mt, classes)
    # also T=1 RG arm for completeness — MT replace is exp10
    return {
        "rg": rg,
        "cz": cz,
        "st": st,
        "st_cz": st_cz,
        "model_mt": model_mt,
        "model_cz": model_cz,
        "p_mt": p_mt,
        "p_cz": p_cz,
        "classes": classes,
    }


def unit_feat_scale(unit_w: np.ndarray) -> np.ndarray:
    """Map per-unit weights → multiscale_v2 layout: fine(U×20)+coarse(U×6)+rate+burst."""
    U = int(len(unit_w))
    w = np.asarray(unit_w, np.float32)
    return np.concatenate([np.repeat(w, 20), np.repeat(w, 6), [1.0], [1.0]]).astype(np.float32)


def logits_for_items(pack, items, device, *, huber: bool, unit_w: np.ndarray | None = None):
    rg, cz = pack["rg"], pack["cz"]
    Xr = np.stack([pool(rg, it, huber=huber) for it in items]).astype(np.float32)
    Xc = np.stack([pool(cz, it, huber=huber) for it in items]).astype(np.float32)
    if unit_w is not None:
        fw = unit_feat_scale(unit_w)
        assert Xr.shape[1] == len(fw), (Xr.shape[1], len(fw))
        Xr = Xr * fw[None, :]
        Xc = Xc * fw[None, :]
    Zq = embed_whitened(pack["st"], Xr)
    Zqc = embed_whitened(pack["st_cz"], Xc)
    Lmt = adapter_logits(pack["model_mt"], Zq, pack["p_mt"], device)
    Lcz = adapter_logits(pack["model_cz"], Zqc, pack["p_cz"], device)
    Llda = Zq @ pack["st"]["centroids_n"].T
    L = blend([Lmt, Lcz, Llda], W_3VIEW)
    yt = np.array([int(it["target"]) for it in items], np.int64)
    return L, yt


def _unit_rates_from_multiscale_row(row: np.ndarray, U: int) -> np.ndarray:
    """Mean fine-bin rate per unit from multiscale_v2 row (first U×20 dims)."""
    return row[: U * 20].reshape(U, 20).mean(1)


def unit_reliability_s2(proto, mouse, items_s2) -> np.ndarray:
    """Transductive 2-vs-2 split-half reliability + extreme rate-drift mask on Val-S2."""
    key0 = items_s2[0]["members"][0].block_key
    block = proto["blocks"][key0]
    U = int(block.n_units)
    # cache raw blocks used by S2 members
    raw_cache: dict[str, np.ndarray] = {}
    rates = np.zeros((len(items_s2), 4, U), np.float32)
    for i, it in enumerate(items_s2):
        mems = it["members"][:4]
        for j, m in enumerate(mems):
            if m.block_key not in raw_cache:
                raw_cache[m.block_key] = load_raw(m.block_key, proto["blocks"][m.block_key])
            rates[i, j] = _unit_rates_from_multiscale_row(raw_cache[m.block_key][m.sample_index], U)
    a = rates[:, :2].mean(1)  # (N,U)
    b = rates[:, 2:].mean(1)
    rel = np.zeros(U, np.float32)
    for u in range(U):
        x, y = a[:, u], b[:, u]
        if x.std() < 1e-8 or y.std() < 1e-8:
            rel[u] = 0.0
        else:
            rel[u] = float(np.corrcoef(x, y)[0, 1])
    rel = np.nan_to_num(rel, nan=0.0).astype(np.float32)

    # Extreme rate drift: Val-S2 mean vs mean over train_fit blocks (same mouse)
    val_mu = rates.mean(axis=(0, 1))  # (U,)
    train_keys = {
        m.block_key
        for it in proto["train_fit"]
        if it["mouse"] == mouse
        for m in it["members"]
    }
    train_acc = np.zeros(U, np.float64)
    train_n = 0
    for key in sorted(train_keys):
        X = load_raw(key, proto["blocks"][key]) if key not in raw_cache else raw_cache[key]
        # subsample rows for speed
        step = max(1, len(X) // 256)
        ru = np.stack([_unit_rates_from_multiscale_row(X[i], U) for i in range(0, len(X), step)], 0)
        train_acc += ru.mean(0)
        train_n += 1
    if train_n > 0:
        train_mu = (train_acc / train_n).astype(np.float32)
        eps = 1e-6
        log_drift = np.abs(np.log((val_mu + eps) / (train_mu + eps)))
        # extreme: >2 nats ≈ rate ratio > e^2 ≈ 7.4×
        rel[log_drift > 2.0] = 0.0
    return rel


def score_L(L, classes, yt, S, bin_pics, memo, *, mode: str, tau_sk: float | None = None):
    if mode == "base":
        Zi = prepare_Zi(L)
        pred = soft_mbr(Zi, classes, S, tau=TAU_MBR, top_m=TOP_M, K=64)
    elif mode == "sinkhorn":
        P = sinkhorn_knopp(L, tau=float(tau_sk), n_iters=20)
        Zi = np.log(P + 1e-12).astype(np.float32)
        pred = soft_mbr(Zi, classes, S, tau=1.0, top_m=TOP_M, K=64)
    else:
        raise ValueError(mode)
    ocf = eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=2)
    return ocf.astype(np.float32), float(ocf.mean())


def main() -> int:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    log(f"{TAG} Sinkhorn+rel gate start ALLOW_KAGGLE_SUBMIT=False")

    device = pick_device()
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S()
    for (i, j), v in list(memo._dict.items()):
        if i < 2748 and j < 2748:
            S[i, j] = max(S[i, j], float(v))
    np.fill_diagonal(S, 100.0)
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)

    # per-fold records: list of per-sample ocf for paired z
    # structure: results[arm][slot][fold] = mean; vectors for z
    fold_means = defaultdict(lambda: defaultdict(dict))  # arm -> slot -> fold -> mean
    fold_vecs = defaultdict(lambda: defaultdict(dict))  # arm -> slot -> fold -> ocf vec
    best_tau_per_fold = {}

    for fold in (0, 1):
        log(f"=== FOLD {fold} ({TAG}) ===")
        proto = build_fold_protocol(root, fold=fold)
        log(f"  heldout={proto['heldout_session']}")
        # collect S2 sinkhorn deltas to pick tau later (fixed across folds = pick on fold0 only)
        for mouse in ("mice1", "mice2"):
            log(f"  TRAIN {mouse} exp10 MT arm_replace…")
            pack = build_pack(proto, mouse, targets, device)

            # --- Val-S2 ---
            items_s2 = [it for it in proto["val_s2"] if it["mouse"] == mouse]
            assert len(items_s2) == 2408
            L2, y2 = logits_for_items(pack, items_s2, device, huber=True)
            assert L2.shape == (2408, 2408)

            ocf_b, m_b = score_L(L2, pack["classes"], y2, S, bin_pics, memo, mode="base")
            fold_means["base"][f"S2/{mouse}"][fold] = m_b
            fold_vecs["base"][f"S2/{mouse}"][fold] = ocf_b
            log(f"    S2/{mouse} base OCF={m_b:.3f}")

            sk_scores = {}
            for tau in TAU_SK_GRID:
                ocf_s, m_s = score_L(L2, pack["classes"], y2, S, bin_pics, memo, mode="sinkhorn", tau_sk=tau)
                sk_scores[tau] = (ocf_s, m_s)
                log(f"    S2/{mouse} sinkhorn τ={tau} OCF={m_s:.3f} Δ={m_s-m_b:+.3f}")
            # store all taus temporarily
            fold_means["_sk_grid"][f"S2/{mouse}/f{fold}"] = {str(t): sk_scores[t][1] for t in TAU_SK_GRID}
            for tau in TAU_SK_GRID:
                fold_means[f"sinkhorn_tau{tau}"][f"S2/{mouse}"][fold] = sk_scores[tau][1]
                fold_vecs[f"sinkhorn_tau{tau}"][f"S2/{mouse}"][fold] = sk_scores[tau][0]

            # reliability mask
            rel = unit_reliability_s2(proto, mouse, items_s2)
            w = np.sqrt(np.clip(rel, 0.0, 1.0))
            w[rel < 0.05] = 0.0
            n_zero = int((w == 0).sum())
            log(f"    S2/{mouse} rel: zeroed {n_zero}/{len(rel)} units (rel<0.05)")
            L2r, y2r = logits_for_items(pack, items_s2, device, huber=True, unit_w=w)
            # use best tau from this mouse/fold for rel arm; finalize later
            for tau in TAU_SK_GRID:
                ocf_r, m_r = score_L(L2r, pack["classes"], y2r, S, bin_pics, memo, mode="sinkhorn", tau_sk=tau)
                fold_means[f"sinkhorn_rel_tau{tau}"][f"S2/{mouse}"][fold] = m_r
                fold_vecs[f"sinkhorn_rel_tau{tau}"][f"S2/{mouse}"][fold] = ocf_r

            # --- Val-S3: 3 session blocks of 2408 — NEVER mix ---
            items_s3 = [it for it in proto["val_s3"] if it["mouse"] == mouse]
            assert len(items_s3) == 7224
            by_sess: dict[str, list] = defaultdict(list)
            for it in items_s3:
                by_sess[it["session"]].append(it)
            assert len(by_sess) == 3
            # For S3, exp10 uses champ 3-view (T=1) — still MT-trained Lcz/Llda/Lmt but Task#7 sets L_replace=L_champ
            # Use blend without forcing; for T=1 MT≈less useful — match exp10 package which used MT on S1/S2 only.
            # Here for closed-set S3 use same L_replace path as train (blend MT) for consistency with "exp10 logits".
            ocf_s3_base = []
            ocf_s3_sk = {t: [] for t in TAU_SK_GRID}
            y_all = []
            for sess, its in sorted(by_sess.items()):
                assert len(its) == 2408, (sess, len(its))
                L, yt = logits_for_items(pack, its, device, huber=False)
                assert L.shape == (2408, 2408)
                o_b, m_b = score_L(L, pack["classes"], yt, S, bin_pics, memo, mode="base")
                ocf_s3_base.append(o_b)
                y_all.append(yt)
                for tau in TAU_SK_GRID:
                    o_s, m_s = score_L(L, pack["classes"], yt, S, bin_pics, memo, mode="sinkhorn", tau_sk=tau)
                    ocf_s3_sk[tau].append(o_s)
                log(f"    S3/{mouse}/{sess} base={m_b:.3f} sk0.75={ocf_s3_sk[0.75][-1].mean():.3f}")
            ocf_b = np.concatenate(ocf_s3_base)
            fold_means["base"][f"S3/{mouse}"][fold] = float(ocf_b.mean())
            fold_vecs["base"][f"S3/{mouse}"][fold] = ocf_b
            for tau in TAU_SK_GRID:
                o = np.concatenate(ocf_s3_sk[tau])
                fold_means[f"sinkhorn_tau{tau}"][f"S3/{mouse}"][fold] = float(o.mean())
                fold_vecs[f"sinkhorn_tau{tau}"][f"S3/{mouse}"][fold] = o
        memo.save()

    # Pick single tau_sk maximizing mean S2 delta on fold0 across mice (then freeze)
    def s2_delta_f0(tau):
        ds = []
        for mouse in ("mice1", "mice2"):
            b = fold_means["base"][f"S2/{mouse}"][0]
            c = fold_means[f"sinkhorn_tau{tau}"][f"S2/{mouse}"][0]
            ds.append(c - b)
        return float(np.mean(ds))

    best_tau = max(TAU_SK_GRID, key=s2_delta_f0)
    log(f"fixed tau_sk={best_tau} (chosen on Fold-0 mean S2 Δ)")

    def two_fold_row(arm_base, arm_cand, slot):
        b0 = fold_means[arm_base][slot][0]
        b1 = fold_means[arm_base][slot][1]
        c0 = fold_means[arm_cand][slot][0]
        c1 = fold_means[arm_cand][slot][1]
        base = 0.5 * (b0 + b1)
        cand = 0.5 * (c0 + c1)
        # paired z on concatenated folds
        vb = np.concatenate([fold_vecs[arm_base][slot][0], fold_vecs[arm_base][slot][1]])
        vc = np.concatenate([fold_vecs[arm_cand][slot][0], fold_vecs[arm_cand][slot][1]])
        z = float(paired_sample_bootstrap_z(vc, vb)["z"])
        # display arm names
        if arm_cand.startswith("sinkhorn_rel"):
            disp = "sinkhorn_plus_rel"
        elif arm_cand.startswith("sinkhorn_tau"):
            disp = "sinkhorn_only"
        else:
            disp = arm_cand
        return {
            "arm": disp,
            "slot": slot,
            "base_ocf": base,
            "cand_ocf": cand,
            "delta": cand - base,
            "paired_z": z,
            "f0_delta": c0 - b0,
            "f1_delta": c1 - b1,
            "tag": TAG,
        }

    sk_arm = f"sinkhorn_tau{best_tau}"
    rel_arm = f"sinkhorn_rel_tau{best_tau}"
    table = []
    for slot in ("S2/mice1", "S2/mice2", "S3/mice1", "S3/mice2"):
        table.append(two_fold_row("base", sk_arm, slot))
    for slot in ("S2/mice1", "S2/mice2"):
        table.append(two_fold_row("base", rel_arm, slot))

    # Implied EM lift if splice S2 (and optionally S3) onto exp10_mt_s2only
    # exp10_mt_s2only = exp05 T1+T3 + exp10 T2. Transductive S2 lift on CV ≈ LB S2 third.
    # Use mice-averaged S2 cand-base as Δ_S2; S3 similarly if positive.
    def mouse_avg(arm, task):
        return 0.5 * (
            0.5 * (fold_means[arm][f"{task}/mice1"][0] + fold_means[arm][f"{task}/mice1"][1])
            + 0.5 * (fold_means[arm][f"{task}/mice2"][0] + fold_means[arm][f"{task}/mice2"][1])
        )

    d_s2_sk = mouse_avg(sk_arm, "S2") - mouse_avg("base", "S2")
    d_s3_sk = mouse_avg(sk_arm, "S3") - mouse_avg("base", "S3")
    d_s2_rel = mouse_avg(rel_arm, "S2") - mouse_avg("base", "S2")
    # splice policy: take positive lifts only
    d_s2 = max(d_s2_sk, d_s2_rel, 0.0)
    d_s3 = max(d_s3_sk, 0.0)
    # EM = (S1+S2+S3)/3; S1 unchanged on s2only package → Δ_EM = (0 + ΔS2 + ΔS3)/3
    delta_em = (d_s2 + d_s3) / 3.0

    summary = {
        "tag": TAG,
        "allow_kaggle_submit": False,
        "best_tau_sk": best_tau,
        "table": table,
        "delta_s2_sinkhorn": d_s2_sk,
        "delta_s2_sinkhorn_rel": d_s2_rel,
        "delta_s3_sinkhorn": d_s3_sk,
        "implied_delta_em_if_splice_positive": delta_em,
        "note_splice": "Onto exp10_mt_s2only: S1/S3 stay exp05; only S2 (and S3 if ever promoted) would change",
        "elapsed_s": time.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    print(f"\n=== {TAG} 2-FOLD TABLE (tau_sk={best_tau} fixed) ===")
    print(f"{'arm':22s} | {'slot':10s} | base | cand | delta | z | f0Δ | f1Δ")
    for r in table:
        print(
            f"{r['arm']:22s} | {r['slot']:10s} | {r['base_ocf']:5.2f} | {r['cand_ocf']:5.2f} | "
            f"{r['delta']:+5.2f} | {r['paired_z']:5.2f} | {r['f0_delta']:+5.2f} | {r['f1_delta']:+5.2f}"
        )
    print(f"Implied Δ_EM if splice positive lifts onto exp10_mt_s2only: {delta_em:+.3f}")
    print("ALLOW_KAGGLE_SUBMIT=False — no packaging")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
