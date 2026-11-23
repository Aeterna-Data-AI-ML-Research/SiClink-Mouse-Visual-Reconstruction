#!/usr/bin/env python3
"""exp08 Forward-V1_v2 LORO CV (full fold, both mice) + champ fuse.

Anti-waste: MPS only, >=1.1M params, 0 val subsampling, ALLOW_KAGGLE_SUBMIT=False.
Full 87,936 refit / 30,200 package gated by AGENTS.md (Δ>=+0.30, z>=2.5 vs CHAMPION).
"""
from __future__ import annotations

import argparse, json, time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sources/participant_package_en"))

from siclink.exp08.forward_v1_v2 import (
    ForwardV1V2,
    build_glyph13,
    extract_fine_cube,
    fit_session_grand_mean_and_noise,
    predict_yhat,
    train_loro_fold,
    whiten_center,
)
from siclink.exp08.session_rg import rank_gauss_apply, rank_gauss_block_own, rank_gauss_fit
from siclink.ocf_approx import mbr_select
from siclink.ocf_bank import csls_debias, row_zscore
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root
from siclink.postprocess import binarize_glyphs
from siclink.validation import build_fold_protocol

assert ALLOW_KAGGLE_SUBMIT is False
OUT = ROOT / "runs/exp08_fwd_fuse"
HYBRID = ROOT / ".cache_tmp/hybrid_exact_ocf_2748.npz"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
T_BINS = 42
N_EPOCHS_LORO = 50  # per LORO fold; 3 folds × ~50 ≈ overnight-friendly on MPS
BS = 64


def stable_sinkhorn(Zi, eps, n_iter=60):
    Z = Zi.astype(np.float64) / max(eps, 1e-4)
    Z -= Z.max(axis=1, keepdims=True)
    P = np.exp(Z)
    P *= min(P.shape) / max(P.sum(), 1e-12)
    for _ in range(n_iter):
        P /= P.sum(1, keepdims=True).clip(1e-12)
        P /= P.sum(0, keepdims=True).clip(1e-12)
    return P.astype(np.float32)


def ocf_ids(S, pred, y):
    return float(S[np.asarray(pred, np.int64), np.asarray(y, np.int64)].mean())


def build_whitened_grouped(foldp, mouse, train_sess, seen, g2i, U):
    """Return Y_grouped (G,3,3,U,T) whitened, plus per-session RG fits & whiteners."""
    n_seen = len(seen)
    # collect raw fine cubes per (gi, si, r)
    raw = np.full((n_seen, 3, 3, U, T_BINS), np.nan, np.float32)
    sess_mats = {s: [] for s in train_sess}  # list of flat rows for RG fit
    sess_meta = {s: [] for s in train_sess}  # (gi, r, local_idx)

    for block in foldp["blocks"].values():
        if block.mouse != mouse or block.session not in train_sess or block.targets is None:
            continue
        si = train_sess.index(block.session)
        cube = extract_fine_cube(block)  # N,U,T
        flat = cube.reshape(len(cube), -1)
        base = len(sess_mats[block.session])
        sess_mats[block.session].append(flat)
        for it in foldp["train_fit"]:
            if it["mouse"] != mouse or it["session"] != block.session:
                continue
            gi = g2i.get(int(it["target"]))
            if gi is None:
                continue
            for r, m in enumerate(it["members"][:3]):
                raw[gi, si, r] = cube[m.sample_index]
                sess_meta[block.session].append((gi, r, base + m.sample_index))

    # fill missing reps
    for gi in range(n_seen):
        for si in range(3):
            good = [raw[gi, si, rr] for rr in range(3) if not np.isnan(raw[gi, si, rr]).any()]
            for r in range(3):
                if np.isnan(raw[gi, si, r]).any():
                    raw[gi, si, r] = good[0] if good else 0.0

    # Fit RankGauss per train session on ALL train-session trials (not just seen 2408×3)
    rg_fits = {}
    Yg = np.zeros_like(raw)
    whiteners = {}
    for si, s in enumerate(train_sess):
        mat = np.concatenate(sess_mats[s], 0) if sess_mats[s] else raw[:, si].reshape(-1, U * T_BINS)
        rg_fits[s] = rank_gauss_fit(mat)
        # apply RG to grouped cells
        flat_g = raw[:, si].reshape(-1, U * T_BINS)
        rg_g = rank_gauss_apply(flat_g, rg_fits[s]).reshape(n_seen, 3, U, T_BINS)
        Y_stack = rg_g.reshape(-1, U, T_BINS)
        gids = np.repeat(seen, 3)
        grand, prec, W = fit_session_grand_mean_and_noise(
            Y_stack, gids, n_units=U, t_bins=T_BINS
        )
        whiteners[s] = {"grand": grand, "W": W, "prec": prec}
        Yg[:, si] = whiten_center(Y_stack, grand, W).reshape(n_seen, 3, U, T_BINS)

    return Yg, rg_fits, whiteners


def residual_pca(Yg, U, T):
    resid = []
    for gi in range(Yg.shape[0]):
        a = Yg[gi].reshape(-1, U, T)
        resid.append(a - a.mean(0, keepdims=True))
    R = np.concatenate(resid, 0).reshape(-1, U * T)
    _, _, Vt = np.linalg.svd((R - R.mean(0)).astype(np.float64), full_matrices=False)
    return Vt[: min(512, Vt.shape[0])].T.astype(np.float32)


def logits_from(Q, Yhat, P):
    Qn = (Q - Q.mean(0)) / (Q.std(0) + 1e-6) * (Yhat.std(0) + 1e-6) + Yhat.mean(0)
    Qp = (Qn.reshape(len(Qn), -1) - Qn.reshape(len(Qn), -1).mean(0)) @ P
    Hp = (Yhat.reshape(len(Yhat), -1) - Yhat.reshape(len(Yhat), -1).mean(0)) @ P
    Qp /= np.linalg.norm(Qp, axis=1, keepdims=True) + 1e-8
    Hp /= np.linalg.norm(Hp, axis=1, keepdims=True) + 1e-8
    return (Qp @ Hp.T).astype(np.float32)


def query_features(foldp, mouse, items, train_sess, rg_fits, whiteners, U, cross_day_sessions):
    """Build whitened query cubes for val items."""
    sess_raw = {}
    for block in foldp["blocks"].values():
        if block.mouse != mouse or block.targets is None:
            continue
        sess_raw[block.session] = extract_fine_cube(block)

    Q, yt, sess_list = [], [], []
    for it in items:
        vecs = []
        for m in it["members"]:
            cube = sess_raw[m.session][m.sample_index]  # U,T
            flat = cube.reshape(1, -1)
            if m.session in cross_day_sessions or m.session not in rg_fits:
                # unseen cross-day: block-own RG then whiten with mean train whitener
                # apply block-own on full session then take row
                full = sess_raw[m.session].reshape(len(sess_raw[m.session]), -1)
                rg_full = rank_gauss_block_own(full).reshape(len(sess_raw[m.session]), U, T_BINS)
                row3 = rg_full[m.sample_index : m.sample_index + 1]
                W = np.mean([whiteners[s]["W"] for s in train_sess], 0)
                grand = np.mean([whiteners[s]["grand"] for s in train_sess], 0)
                vecs.append(whiten_center(row3, grand, W).reshape(U, T_BINS))
            else:
                row3 = rank_gauss_apply(flat, rg_fits[m.session]).reshape(1, U, T_BINS)
                w = whiteners[m.session]
                vecs.append(whiten_center(row3, w["grand"], w["W"]).reshape(U, T_BINS))
        Q.append(np.stack(vecs).mean(0))
        yt.append(int(it["target"]))
        sess_list.append(it.get("session") or it["members"][0].session)
    return np.stack(Q).astype(np.float32), np.asarray(yt, np.int64), sess_list


def sta_init_xy(Yg, bin_pics, seen, U):
    """Crude STA peaks from mean |rate| × glyph ink → xy in [-1,1]."""
    from PIL import Image

    rate = np.abs(Yg.mean(axis=(1, 2)).mean(-1))  # G,U
    small = np.stack(
        [np.array(Image.fromarray(p).resize((16, 16), Image.BILINEAR)) for p in bin_pics[seen]]
    )
    small = (small >= 128).astype(np.float32)
    xy = np.zeros((U, 2), np.float32)
    for u in range(U):
        w = rate[:, u]
        if w.sum() < 1e-8:
            xy[u] = 0.0
            continue
        sta = (w[:, None, None] * small).sum(0) / (w.sum() + 1e-8)
        yy, xx = np.unravel_index(int(sta.argmax()), sta.shape)
        xy[u, 0] = 2 * yy / 15.0 - 1.0
        xy[u, 1] = 2 * xx / 15.0 - 1.0
    return xy


def run_one(mouse: str, fold: int, n_loro: int = 3) -> dict:
    t0 = time.perf_counter()
    out_dir = OUT / f"v2_fold{fold}_{mouse}"
    out_dir.mkdir(parents=True, exist_ok=True)
    data = resolve_official_root(cache_tmp=True)
    foldp = build_fold_protocol(data, fold=fold, seed=0)
    bin_pics = binarize_glyphs(foldp["pictures"])
    S = np.load(HYBRID)["S"].astype(np.float32)
    np.fill_diagonal(S, 100.0)

    train_sess = sorted(foldp["train_sessions"])
    held = foldp["heldout_session"]
    cross_day = {held}
    seen = np.array(sorted({int(it["target"]) for it in foldp["val_s2"] if it["mouse"] == mouse}), np.int64)
    n_seen = len(seen)
    g2i = {int(g): i for i, g in enumerate(seen)}
    U = foldp["blocks"][f"{mouse}/{train_sess[0]}"].n_units
    print(f"\n=== exp08_v2 {mouse} fold{fold} seen={n_seen} U={U} held={held} ===", flush=True)

    Yg, rg_fits, whiteners = build_whitened_grouped(foldp, mouse, train_sess, seen, g2i, U)
    g13 = build_glyph13(bin_pics, DEVICE)
    X_glyph = torch.from_numpy(g13[seen]).half()
    Y_grouped = torch.from_numpy(Yg).half()
    del g13

    xy0 = sta_init_xy(Yg, bin_pics, seen, U)
    # LORO bagging
    models, loro_losses = [], []
    for hold in range(n_loro):
        print(f"  LORO hold_repeat={hold}/{n_loro}", flush=True)
        m = ForwardV1V2(n_units=U, n_sess=3, t_bins=T_BINS, width=64).to(DEVICE)
        nparam = sum(p.numel() for p in m.parameters() if p.requires_grad)
        assert nparam >= 1_100_000, nparam
        m.init_sta(xy0)
        losses = train_loro_fold(
            m, X_glyph, Y_grouped, hold_repeat=hold,
            n_epochs=N_EPOCHS_LORO, bs=BS, device=DEVICE,
        )
        models.append(m)
        loro_losses.append(losses)
        torch.save({"model": m.state_dict(), "losses": losses, "nparam": nparam, "hold": hold},
                   out_dir / f"loro{hold}.pt")

    nparam = sum(p.numel() for p in models[0].parameters() if p.requires_grad)
    # ensemble Yhat
    Yhats = [predict_yhat(m, X_glyph, device=DEVICE) for m in models]
    Yhat = np.mean(Yhats, 0).astype(np.float32)
    P = residual_pca(Yg, U, T_BINS)

    expected = {"S1": 340, "S2": n_seen, "S3": n_seen * 3}
    c2i = {int(g): i for i, g in enumerate(seen)}
    results = {
        "mouse": mouse, "fold": fold, "nparam": nparam, "n_seen": n_seen,
        "n_loro": n_loro, "device": str(DEVICE), "allow_kaggle_submit": False,
        "heldout_session": held, "train_sessions": train_sess,
        "fwd_standalone": {}, "fusion_inductive": {}, "fusion_transductive": {},
    }

    z_dir = ROOT / ".cache_tmp" / "exp08_oof_z"
    z_dir.mkdir(parents=True, exist_ok=True)

    for task, key in (("val_s1", "S1"), ("val_s2", "S2"), ("val_s3", "S3")):
        items = [it for it in foldp[task] if it["mouse"] == mouse]
        Q, yt, sess_list = query_features(
            foldp, mouse, items, train_sess, rg_fits, whiteners, U, cross_day
        )
        assert len(Q) == expected[key], (key, len(Q), expected[key])
        L = logits_from(Q, Yhat, P)
        np.savez_compressed(z_dir / f"fold{fold}__{mouse}__{key}_fwd_v2.npz",
                            Z=L.astype(np.float16), y=yt, classes=seen)

        yt_i = np.array([c2i.get(int(t), -1) for t in yt])
        top1 = float(np.mean([(yt_i[i] >= 0) and (yt_i[i] == L[i].argmax()) for i in range(len(yt))]))
        top5 = float(np.mean([
            (yt_i[i] >= 0) and (yt_i[i] in np.argpartition(-L[i], 5)[:5]) for i in range(len(yt))
        ]))
        top20 = float(np.mean([
            (yt_i[i] >= 0) and (yt_i[i] in np.argpartition(-L[i], 20)[:20]) for i in range(len(yt))
        ]))
        pred_top = seen[L.argmax(1)]
        pred_mbr = mbr_select(row_zscore(L), S, gallery_ids=seen, tau=0.75 if key == "S1" else 0.5, top_m=32)
        stand = {
            "tag": "inductive", "n": len(Q),
            "top1": top1, "top5": top5, "top20": top20,
            "ocf_top1": ocf_ids(S, pred_top, yt),
            "ocf_mbr": ocf_ids(S, pred_mbr, yt),
        }
        results["fwd_standalone"][key] = stand
        print(f"  FWD_v2 {key} top1={top1:.4f} top20={top20:.4f} ocf_mbr={stand['ocf_mbr']:.3f}", flush=True)

        # fuse with exp03
        zc_path = ROOT / f".cache_tmp/exp03_oof_cache/fold{fold}__{mouse}__{key}.npz"
        if not zc_path.exists():
            print(f"  WARN no champ cache {zc_path}", flush=True)
            continue
        zc = np.load(zc_path)
        Z_champ = zc["Z_exp03"].astype(np.float32)
        classes = zc["classes"].astype(np.int64)
        assert np.array_equal(classes, seen)
        assert Z_champ.shape == L.shape
        Zc, Zf = row_zscore(Z_champ), row_zscore(L)
        hub = Z_champ.mean(0)
        tau = 0.75 if key == "S1" else 0.5
        ind = {}
        for w in (0.25, 0.35):
            Zi = row_zscore(csls_debias((1 - w) * Zc + w * Zf, beta=0.25, hub_means=hub))
            pred_m = mbr_select(Zi, S, gallery_ids=seen, tau=tau, top_m=32)
            ind[f"w={w}"] = {
                "tag": "inductive", "w": w,
                "ocf_mbr": ocf_ids(S, pred_m, yt),
                "ocf_top1": ocf_ids(S, seen[Zi.argmax(1)], yt),
                "top1": float(np.mean([(yt_i[i] >= 0) and (yt_i[i] == Zi[i].argmax()) for i in range(len(yt))])),
                "w_note": "fixed; LORO OOF weight tuning deferred to full pipeline",
            }
            print(f"  FUSE IND {key} w={w} ocf_mbr={ind[f'w={w}']['ocf_mbr']:.3f}", flush=True)
        results["fusion_inductive"][key] = ind

        td = {}
        if key == "S2":
            Zi = row_zscore(0.65 * Zc + 0.35 * Zf)
            for eps in (0.04, 0.08, 0.15):
                Post = stable_sinkhorn(Zi, eps=eps)
                pred_m = mbr_select(np.log(Post.clip(1e-12)), S, gallery_ids=seen, tau=1.0, top_m=32)
                td[f"eps={eps}"] = {
                    "tag": "transductive", "eps": eps, "w": 0.35,
                    "ocf_mbr": ocf_ids(S, pred_m, yt),
                    "shape": f"{n_seen}x{n_seen}",
                }
        elif key == "S3":
            Zi = row_zscore(0.65 * Zc + 0.35 * Zf)
            by = defaultdict(list)
            for i, s in enumerate(sess_list):
                by[s].append(i)
            for eps in (0.04, 0.08, 0.15):
                preds_m = np.zeros(len(yt), np.int64)
                for s, idxs in by.items():
                    idxs = np.asarray(idxs, np.int64)
                    assert len(idxs) == n_seen
                    Post = stable_sinkhorn(Zi[idxs], eps=eps)
                    preds_m[idxs] = mbr_select(np.log(Post.clip(1e-12)), S, gallery_ids=seen, tau=1.0, top_m=32)
                td[f"eps={eps}"] = {
                    "tag": "transductive", "eps": eps, "w": 0.35,
                    "ocf_mbr": ocf_ids(S, preds_m, yt),
                    "shape": f"3x[{n_seen}x{n_seen}]",
                }
        else:
            td = {"note": "S1 rectangular — square Sinkhorn N/A"}
        results["fusion_transductive"][key] = td
        if key in ("S2", "S3"):
            for k, v in td.items():
                print(f"  FUSE TD {key} {k} ocf_mbr={v['ocf_mbr']:.3f}", flush=True)

    if all(k in results["fusion_inductive"] for k in ("S1", "S2", "S3")):
        for w in (0.25, 0.35):
            em = float(np.mean([
                results["fusion_inductive"][k][f"w={w}"]["ocf_mbr"] for k in ("S1", "S2", "S3")
            ]))
            results[f"equal_mean_inductive_w{w}"] = em
            print(f"  EQUAL_MEAN inductive w={w}: {em:.3f}", flush=True)

    results["elapsed_sec"] = time.perf_counter() - t0
    results["v1_baseline_mice1_fold0_S2_top1"] = 0.0133
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {out_dir / 'results.json'}", flush=True)
    return results


def main():
    global N_EPOCHS_LORO
    ap = argparse.ArgumentParser()
    ap.add_argument("--mouse", default="mice1")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--epochs", type=int, default=N_EPOCHS_LORO)
    args = ap.parse_args()
    N_EPOCHS_LORO = args.epochs
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [("mice1", 0), ("mice1", 1), ("mice2", 0), ("mice2", 1)] if args.all else [(args.mouse, args.fold)]
    summary = {
        "allow_kaggle_submit": False, "cloud_usd_per_hr": 0,
        "dead_ends_banned": ["DDPM", "STA-ResUNet", "Pop2Stroke", "linear_proxies", "val_subsample"],
        "refit_gate": {"delta": 0.30, "z": 2.5, "source": "AGENTS.md anti-waste"},
        "jobs": [],
    }
    # log synergy dead-end
    syn = ROOT / "runs/solo_s1_ddpm/synergy_val_s1.json"
    if syn.exists():
        summary["synergy_val_s1_dead_end"] = json.loads(syn.read_text())["val_s1_synergy"]
        print("SYNERGY (dead-end DDPM):", json.dumps(summary["synergy_val_s1_dead_end"], indent=2), flush=True)

    for mouse, fold in jobs:
        summary["jobs"].append(run_one(mouse, fold))
    (OUT / "v2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== EXP08_v2 SUMMARY ===", flush=True)
    print(json.dumps({
        "synergy": summary.get("synergy_val_s1_dead_end"),
        "equal_means": [
            {k: j.get(k) for k in j if "equal_mean" in k or k in ("mouse", "fold")}
            for j in summary["jobs"]
        ],
        "fwd_S2_top1": [
            {"mouse": j["mouse"], "fold": j["fold"],
             "top1": j.get("fwd_standalone", {}).get("S2", {}).get("top1")}
            for j in summary["jobs"]
        ],
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
