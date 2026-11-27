#!/usr/bin/env python3
"""Exp23 (Codex #7 + #review_01 GO_WITH_FIXES): measured cross-session shift aug on RG.

Shift bank: median same-glyph session-mean diffs in whitened RG (train_fit only), ±v.
Train: canonical ResidualAdapter recipe (cos+CE, cosine LR, clip) with optional per-epoch
Bernoulli-p shift injection. Inference unaugmented. Decoder = Exp17c PIN1.
Pilot: Fold-0 mice2 Val-S2; continue only if Δ≥+0.30 vs matched ctl AND archived PIN1.
ALLOW_KAGGLE_SUBMIT=False. Local MPS/CPU. No submit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.update(MPLBACKEND="Agg", PYTHONUNBUFFERED="1", COPYFILE_DISABLE="1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from run_exp17_t2_sk_rank_support import (
    ALPHA,
    EPOCHS,
    N_S1,
    N_S2,
    N_S3,
    PIN0_SHA,
    SEED as PACK_SEED,
    W_3VIEW,
    build_view_pack,
    load_rc5,
    logits_for,
    mbr_from_support,
    prepare_Zi,
    sinkhorn_knopp,
)
from run_exp22_t2_session_input_residual import explode_with_session, pick_device
from siclink.autoresearch.closed_set_cv import CACHE, blend, load_raw, pool
from siclink.exp03_model import ResidualAdapter, adapter_logits, _seed_all
from siclink.features import load_pictures
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root
from siclink.postprocess import binarize_glyphs
from siclink.validation import build_fold_protocol
from siclink.whitened_features import contour_pca_targets, embed_whitened

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "exp23_t2_session_shift_aug"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
PIN1_DIR = ROOT / "runs" / "exp17c_softcol_p_support"
# Codex freeze: Exp23 seed 23 (known replay Δ vs pack seed 0); epochs match pack RG (=8)
TRAIN_SEED = 23
AUG_P = 0.50
PILOT_DELTA = 0.30
LR, WD, BS = 2e-3, 2e-2, 512


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


def sha256_arr(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def load_S_pinned(memo: ExactPairOCFMemo) -> tuple[np.ndarray, str]:
    """Snapshot hybrid+memo overlay once; never write back into this matrix."""
    z = np.load(HYBRID)
    S = z["S" if "S" in z.files else z.files[0]].astype(np.float32).copy()
    G = S.shape[0]
    for (i, j), v in list(memo._dict.items()):
        if i < G and j < G:
            S[i, j] = max(S[i, j], float(v))
    np.fill_diagonal(S, 100.0)
    h = sha256_arr(S)
    pin = OUT / "S_pinned.npz"
    np.savez_compressed(pin, S=S, sha256=np.array(h))
    return S, h


def sinkhorn_pin1(L):
    """PIN1: τ=0.5, 20 iters, col**0.5."""
    log_p = L / max(0.5, 1e-6)
    log_p = log_p - log_p.max(axis=1, keepdims=True)
    P = np.exp(log_p)
    P = P / P.sum(axis=1, keepdims=True).clip(1e-12)
    for _ in range(20):
        col = P.sum(axis=0, keepdims=True).clip(1e-12)
        P = P / (col ** 0.5)
        P = P / P.sum(axis=1, keepdims=True).clip(1e-12)
    return P.astype(np.float32)


def decode_pin1(Zi, classes, S):
    P = sinkhorn_pin1(Zi)
    pred, *_ = mbr_from_support(P, classes, S, P)
    return pred, P


def build_shift_bank(Zw, y, sessions):
    sess_ids = sorted(set(sessions))
    by = {}
    for i, (yi, s) in enumerate(zip(y, sessions)):
        by.setdefault((int(yi), s), []).append(Zw[i])
    means = {k: np.mean(vs, 0) for k, vs in by.items()}
    shifts, meta = [], []
    for i, s1 in enumerate(sess_ids):
        for s2 in sess_ids[i + 1 :]:
            glyphs = set(g for g, s in means if s == s1) & set(g for g, s in means if s == s2)
            if not glyphs:
                continue
            diffs = [means[(g, s2)] - means[(g, s1)] for g in glyphs]
            v = np.median(np.stack(diffs), 0).astype(np.float32)
            if not np.isfinite(v).all() or float(np.linalg.norm(v)) < 1e-8:
                continue
            shifts.append(v)
            shifts.append((-v).astype(np.float32))
            meta.append({"s1": s1, "s2": s2, "n_glyphs": int(len(glyphs)), "norm": float(np.linalg.norm(v))})
    if not shifts:
        return np.zeros((0, Zw.shape[1]), np.float32), meta
    bank = np.stack(shifts)
    if not np.isfinite(bank).all():
        raise RuntimeError("nonfinite shift bank")
    if np.allclose(bank, 0):
        raise RuntimeError("all-zero shift bank")
    return bank, meta


def train_rg_canonical(
    X: np.ndarray,
    y: np.ndarray,
    targets: np.ndarray,
    device: torch.device,
    *,
    shifts: np.ndarray | None,
    aug_p: float,
    tag: str,
    epochs: int = EPOCHS,
    seed: int = TRAIN_SEED,
):
    """Mirror siclink.exp03_model.train_residual_adapter + optional per-epoch shift aug."""
    _ = _seed_all(seed)
    classes = np.unique(y)
    c2i = {int(c): i for i, c in enumerate(classes)}
    yi = np.array([c2i[int(t)] for t in y], np.int64)
    proto = torch.from_numpy(targets[classes]).to(device)
    temb_all = torch.from_numpy(targets.astype(np.float32)).to(device)
    model = ResidualAdapter(in_dim=X.shape[1], d_emb=targets.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1e-5)
    n_params = sum(p.numel() for p in model.parameters())
    # shuffle RNG separate from aug RNG; identical schedule for ctl/aug
    shuf_rng = np.random.default_rng(seed + 17)
    aug_rng = np.random.default_rng(seed + 10007)
    losses = []
    X0 = X.astype(np.float32)
    for ep in range(epochs):
        Xep = X0.copy()
        if shifts is not None and len(shifts) and aug_p > 0:
            mask = aug_rng.random(len(Xep)) < aug_p
            n_m = int(mask.sum())
            if n_m:
                idx = aug_rng.integers(0, len(shifts), size=n_m)
                Xep[mask] = Xep[mask] + shifts[idx]
        perm = shuf_rng.permutation(len(Xep))
        model.train()
        ep_loss = 0.0
        n_b = 0
        # drop_last like canonical when len > bs
        n_use = len(perm) - (len(perm) % BS) if len(perm) > BS else len(perm)
        for i in range(0, n_use, BS):
            idx = perm[i : i + BS]
            xb = torch.from_numpy(Xep[idx]).to(device)
            yb = torch.from_numpy(yi[idx]).to(device)
            yglyph = torch.from_numpy(y[idx].astype(np.int64)).to(device)
            out = model(xb, prototypes=proto)
            temb = temb_all[yglyph]
            cos = 1.0 - (out["z"] * temb).sum(-1).mean()
            ce = F.cross_entropy(out["logits"], yb, label_smoothing=0.05)
            loss = cos + ce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.detach().cpu())
            n_b += 1
        sched.step()
        losses.append(ep_loss / max(n_b, 1))
        log(f"  {tag} ep{ep+1}/{epochs} loss={losses[-1]:.4f} params={n_params} aug={shifts is not None}")
    model.eval()
    if losses[-1] >= losses[0]:
        log(f"  WARN {tag} loss did not decrease ({losses[0]:.4f}→{losses[-1]:.4f})")
    return model, classes, losses, n_params


@torch.no_grad()
def rg_logits(model, Zw, targets, classes, device):
    model.eval()
    proto = torch.from_numpy(targets[classes]).to(device)
    outs = []
    Xt = torch.from_numpy(Zw.astype(np.float32))
    for i in range(0, len(Zw), 256):
        outs.append(model(Xt[i : i + 256].to(device), prototypes=proto)["logits"].cpu().numpy())
    return np.concatenate(outs, 0).astype(np.float32)


def ranks_of_true(logits: np.ndarray, yi: np.ndarray) -> np.ndarray:
    true = logits[np.arange(len(yi)), yi]
    better = (logits > true[:, None]).sum(1)
    ties = (logits == true[:, None]).sum(1) - 1
    return (1 + better + ties).astype(np.int32)


def recall_at(ranks: np.ndarray, k: int = 20) -> float:
    return float((ranks <= k).mean())


def run_cell(fold, mouse, root, bin_pics, S, memo_eval, targets, device):
    key = f"f{fold}_{mouse}"
    proto = build_fold_protocol(root, fold=fold)
    assert (
        sum(1 for it in proto["val_s1"] if it["mouse"] == mouse),
        sum(1 for it in proto["val_s2"] if it["mouse"] == mouse),
        sum(1 for it in proto["val_s3"] if it["mouse"] == mouse),
    ) == (N_S1, N_S2, N_S3)
    fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
    items = [it for it in proto["val_s2"] if it["mouse"] == mouse]
    yt = np.array([int(it["target"]) for it in items], np.int64)
    assert len(items) == N_S2

    arch_path = PIN1_DIR / "slots" / key / "paired_scores.npz"
    assert arch_path.exists(), arch_path
    arch = np.load(arch_path)
    o_arch = arch["o_cand"].astype(np.float64)
    o_pin0 = arch["o_pin0"].astype(np.float64)
    assert len(o_arch) == N_S2 and len(o_pin0) == N_S2
    assert np.array_equal(yt, arch["yt"]), "target order mismatch vs archived PIN1"

    # Fit-boundary: only this mouse's train_fit members enter the shift bank
    fit_keys = set()
    for it in fit:
        for m in it["members"]:
            fit_keys.add(m.block_key)
            assert m.block_key.startswith(mouse + "/")
            assert "session" in m.block_key

    base_raw = {k: load_raw(k, b) for k, b in proto["blocks"].items() if k.startswith(mouse + "/")}
    rc5_raw = {k: load_rc5(k, b) for k, b in proto["blocks"].items() if k.startswith(mouse + "/")}
    pb = build_view_pack(base_raw, fit, targets, torch.device("cpu"))
    pr = build_view_pack(rc5_raw, fit, targets, torch.device("cpu"))
    assert np.array_equal(pb["classes"], pr["classes"])

    Xrg, y, sess = explode_with_session(pb["rg"], fit)
    # assert sessions from fit only
    for s in sess:
        assert any(k.endswith("/" + s) for k in fit_keys) or any(s in k for k in fit_keys)
    Zw_fit = embed_whitened(pb["st"], Xrg).astype(np.float32)
    shifts, shift_meta = build_shift_bank(Zw_fit, y, sess)
    if len(shifts) == 0:
        raise RuntimeError(f"empty shift bank for {key}")
    log(f"  shift_bank n={len(shifts)} pairs={len(shift_meta)} norms={[round(m['norm'],3) for m in shift_meta]}")

    model_aug, classes_a, loss_a, n_params = train_rg_canonical(
        Zw_fit, y, targets, device, shifts=shifts, aug_p=AUG_P, tag=f"{key}/aug"
    )
    model_ctl, classes_c, loss_c, _ = train_rg_canonical(
        Zw_fit, y, targets, device, shifts=None, aug_p=0.0, tag=f"{key}/ctl"
    )
    assert np.array_equal(classes_a, classes_c)
    assert np.array_equal(classes_a, pb["classes"]), "RG class order ≠ pack classes"

    Xr = np.stack([pool(pb["rg"], it, huber=True) for it in items]).astype(np.float32)
    Zw_val = embed_whitened(pb["st"], Xr).astype(np.float32)
    Xc = np.stack([pool(pb["cz"], it, huber=True) for it in items]).astype(np.float32)
    L_cz = adapter_logits(pb["model_cz"], embed_whitened(pb["st_cz"], Xc), pb["p_cz"], torch.device("cpu"))
    L_lda = Zw_val @ pb["st"]["centroids_n"].T
    L_rc5 = logits_for(pr, items, torch.device("cpu"))
    assert L_cz.shape[1] == L_lda.shape[1] == L_rc5.shape[1] == len(pb["classes"])

    c2i = {int(c): i for i, c in enumerate(pb["classes"])}
    yi = np.array([c2i[int(t)] for t in yt], np.int64)

    def fuse_and_score(L_rg):
        L_base = blend([L_rg, L_cz, L_lda], W_3VIEW)
        Zi = (1.0 - ALPHA) * prepare_Zi(L_base) + ALPHA * prepare_Zi(L_rc5)
        pred, P = decode_pin1(Zi, pb["classes"], S)
        o = eval_ocf_closed_bank(pred, yt, bin_pics, memo_eval, n_workers=1).astype(np.float64)
        ranks_fused = ranks_of_true(Zi, yi)
        ranks_rg = ranks_of_true(prepare_Zi(L_rg), yi)
        return o, pred, Zi, P, ranks_fused, ranks_rg

    # replay: pack's already-trained RG (seed 0 recipe inside build_view_pack)
    L_rg_replay = adapter_logits(pb["model_rg"], Zw_val, pb["p_rg"], torch.device("cpu"))
    o_replay, pred_r, Zi_r, _, ranks_r, ranks_rg_r = fuse_and_score(L_rg_replay)

    L_rg_aug = rg_logits(model_aug, Zw_val, targets, classes_a, device)
    L_rg_ctl = rg_logits(model_ctl, Zw_val, targets, classes_c, device)
    o_aug, pred_a, Zi_a, _, ranks_a, ranks_rg_a = fuse_and_score(L_rg_aug)
    o_ctl, pred_c, Zi_c, _, ranks_c, ranks_rg_c = fuse_and_score(L_rg_ctl)

    z_ac = paired_sample_bootstrap_z(o_aug, o_ctl, n_boot=500, seed=TRAIN_SEED + fold)
    z_aa = paired_sample_bootstrap_z(o_aug, o_arch, n_boot=500, seed=TRAIN_SEED + fold + 1)
    z_ap0 = paired_sample_bootstrap_z(o_aug, o_pin0, n_boot=500, seed=TRAIN_SEED + fold + 2)

    slot = OUT / "slots" / key
    slot.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        slot / "paired_scores.npz",
        o_arch=o_arch,
        o_pin0=o_pin0,
        o_replay=o_replay,
        o_aug=o_aug,
        o_ctl=o_ctl,
        yt=yt,
        ranks_aug=ranks_a,
        ranks_ctl=ranks_c,
        ranks_replay=ranks_r,
        ranks_rg_aug=ranks_rg_a,
        ranks_rg_ctl=ranks_rg_c,
        pred_aug=pred_a,
        pred_ctl=pred_c,
        pred_replay=pred_r,
    )
    torch.save(
        {
            "aug": model_aug.state_dict(),
            "ctl": model_ctl.state_dict(),
            "shifts": shifts,
            "meta": shift_meta,
            "loss_aug": loss_a,
            "loss_ctl": loss_c,
        },
        slot / "models.pt",
    )
    row = {
        "fold": fold,
        "mouse": mouse,
        "n": N_S2,
        "arch_pin1_ocf": float(o_arch.mean()),
        "arch_pin0_ocf": float(o_pin0.mean()),
        "replay_ocf": float(o_replay.mean()),
        "ctl_ocf": float(o_ctl.mean()),
        "aug_ocf": float(o_aug.mean()),
        "delta_aug_minus_ctl": float(o_aug.mean() - o_ctl.mean()),
        "delta_aug_minus_arch": float(o_aug.mean() - o_arch.mean()),
        "delta_aug_minus_pin0": float(o_aug.mean() - o_pin0.mean()),
        "delta_ctl_minus_arch": float(o_ctl.mean() - o_arch.mean()),
        "delta_replay_minus_arch": float(o_replay.mean() - o_arch.mean()),
        "delta_ctl_minus_replay": float(o_ctl.mean() - o_replay.mean()),
        "z_aug_ctl": float(z_ac["z"]),
        "z_aug_arch": float(z_aa["z"]),
        "ci95_aug_ctl": z_ac["ci95"],
        "ci95_aug_arch": z_aa["ci95"],
        "r20_fused_aug": recall_at(ranks_a, 20),
        "r20_fused_ctl": recall_at(ranks_c, 20),
        "r20_rg_aug": recall_at(ranks_rg_a, 20),
        "r20_rg_ctl": recall_at(ranks_rg_c, 20),
        "median_rank_aug": float(np.median(ranks_a)),
        "median_rank_ctl": float(np.median(ranks_c)),
        "n_shifts": int(len(shifts)),
        "shift_meta": shift_meta,
        "params": int(n_params),
        "loss_aug": loss_a,
        "loss_ctl": loss_c,
        "clears_pin0_floor": bool(o_aug.mean() > o_pin0.mean()),
    }
    return row


def pilot_pass(row: dict) -> tuple[bool, str]:
    ok = (
        row["delta_aug_minus_ctl"] >= PILOT_DELTA
        and row["delta_aug_minus_arch"] >= PILOT_DELTA
        and row["clears_pin0_floor"]
    )
    reason = (
        f"Δctl={row['delta_aug_minus_ctl']:+.4f} Δarch={row['delta_aug_minus_arch']:+.4f} "
        f"clears_pin0={row['clears_pin0_floor']} "
        f"(replay−arch={row['delta_replay_minus_arch']:+.4f} ctl−replay={row['delta_ctl_minus_replay']:+.4f})"
    )
    return ok, reason


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    ap.add_argument("--force-continue", action="store_true", help="run remaining cells even if pilot fails")
    args = ap.parse_args()

    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    device = pick_device()
    log(f"Exp23 session-shift aug device={device} mode={args.mode} seed={TRAIN_SEED} epochs={EPOCHS}")

    # Eval memo local to this run (do not mutate global memo used to build S)
    memo_eval_path = OUT / "eval_ocf_memo.npz"
    memo_eval = ExactPairOCFMemo(memo_eval_path)
    # Source memo for initial S overlay only
    src_memo_path = ROOT / ".cache_tmp" / "exact_pair_ocf_memo.npz"
    if not src_memo_path.exists():
        src_memo_path = CACHE / "exact_pair_ocf_memo.npz"
    src_memo = ExactPairOCFMemo(src_memo_path)
    S, s_sha = load_S_pinned(src_memo)
    log(f"S_pinned sha256={s_sha[:16]}… shape={S.shape}")

    (OUT / "protocol.json").write_text(
        json.dumps(
            {
                "exp": "exp23_t2_session_shift_aug",
                "codex_preimpl": "GO_WITH_FIXES",
                "codex_thread": "01a21c97-e1a7-7183-9153-aab09a78a082",
                "aug_p": AUG_P,
                "train_seed": TRAIN_SEED,
                "pack_seed_in_build_view_pack": PACK_SEED,
                "epochs": EPOCHS,
                "recipe": "canonical cos+CE + cosine LR + grad clip; only aug hook differs",
                "pilot_gate": "Δ≥+0.30 vs ctl AND vs archived PIN1; clears archived PIN0",
                "S_pinned_sha256": s_sha,
                "allow_kaggle_submit": False,
            },
            indent=2,
        )
    )

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    targets = np.asarray(contour_pca_targets(bin_pics, d=384, device=torch.device("cpu"))[0], np.float32)

    order = [(0, "mice2")]
    if args.mode == "full":
        order = [(0, "mice2"), (0, "mice1"), (1, "mice1"), (1, "mice2")]

    rows = []
    pilot_ok = False
    for i, (fold, mouse) in enumerate(order):
        log(f"=== f{fold}_{mouse} ===")
        row = run_cell(fold, mouse, root, bin_pics, S, memo_eval, targets, device)
        log(
            f"  arch={row['arch_pin1_ocf']:.3f} pin0={row['arch_pin0_ocf']:.3f} "
            f"replay={row['replay_ocf']:.3f} ctl={row['ctl_ocf']:.3f} aug={row['aug_ocf']:.3f} "
            f"Δctl={row['delta_aug_minus_ctl']:+.3f} Δarch={row['delta_aug_minus_arch']:+.3f} "
            f"R@20 aug/ctl={row['r20_fused_aug']:.3f}/{row['r20_fused_ctl']:.3f}"
        )
        rows.append(row)
        memo_eval.save()
        (OUT / "partial_rows.json").write_text(json.dumps(rows, indent=2, default=float))
        if i == 0:
            pilot_ok, reason = pilot_pass(row)
            (OUT / "pilot_result.json").write_text(
                json.dumps({"pass": pilot_ok, "reason": reason, "row": row}, indent=2, default=float)
            )
            log(f"PILOT {'PASS' if pilot_ok else 'FAIL'}: {reason}")
            if args.mode == "pilot":
                break
            if not pilot_ok and not args.force_continue:
                log("STOP: pilot failed; not continuing to other cells")
                break

    full = len(rows) == 4
    if full:
        o_a = np.concatenate([np.load(OUT / "slots" / f"f{r['fold']}_{r['mouse']}" / "paired_scores.npz")["o_aug"] for r in rows])
        o_r = np.concatenate([np.load(OUT / "slots" / f"f{r['fold']}_{r['mouse']}" / "paired_scores.npz")["o_arch"] for r in rows])
        o_c = np.concatenate([np.load(OUT / "slots" / f"f{r['fold']}_{r['mouse']}" / "paired_scores.npz")["o_ctl"] for r in rows])
        z = paired_sample_bootstrap_z(o_a, o_r, n_boot=500, seed=3)
        z_ctl = paired_sample_bootstrap_z(o_a, o_c, n_boot=500, seed=4)
        delta = float(np.mean([r["delta_aug_minus_arch"] for r in rows]))
        delta_ctl = float(np.mean([r["delta_aug_minus_ctl"] for r in rows]))
        per_fold = {f: float(np.mean([r["delta_aug_minus_arch"] for r in rows if r["fold"] == f])) for f in (0, 1)}
        mouse_d = {m: float(np.mean([r["delta_aug_minus_arch"] for r in rows if r["mouse"] == m])) for m in ("mice1", "mice2")}
        gates = {
            "delta_T2_ge_0.30_vs_arch": delta >= 0.30,
            "em_ge_0.10": (delta / 3) >= 0.10,
            "z_ge_2.5": z["z"] >= 2.5,
            "per_fold_positive": all(v > 0 for v in per_fold.values()),
            "no_mouse_regression": all(v >= 0 for v in mouse_d.values()),
            "each_cell_nonneg_vs_arch": all(r["delta_aug_minus_arch"] >= 0 for r in rows),
            "mean_delta_vs_ctl_positive": delta_ctl > 0,
            "f1_mice2_ctl_positive": next(r["delta_aug_minus_ctl"] for r in rows if r["fold"] == 1 and r["mouse"] == "mice2") > 0,
            "full_2fold": True,
        }
        promote = all(gates.values())
        verdict = "PIN_LOCAL" if promote else "KILL"
    else:
        delta = rows[0]["delta_aug_minus_arch"] if rows else None
        delta_ctl = rows[0]["delta_aug_minus_ctl"] if rows else None
        z = {"z": None}
        z_ctl = {"z": None}
        per_fold, mouse_d, gates, promote = {}, {}, {"pilot_pass": pilot_ok}, False
        verdict = "CONTINUE" if pilot_ok else "KILL"

    summary = {
        "exp": "exp23_t2_session_shift_aug",
        "mode": args.mode,
        "rows": rows,
        "pilot_pass": pilot_ok,
        "delta_T2_vs_arch": delta,
        "delta_T2_vs_ctl": delta_ctl,
        "per_fold_delta_arch": per_fold,
        "mouse_delta_arch": mouse_d,
        "pooled_z_vs_arch": z.get("z"),
        "pooled_z_vs_ctl": z_ctl.get("z"),
        "gates": gates,
        "promote": promote,
        "verdict_pre_codex": verdict,
        "S_pinned_sha256": s_sha,
        "train_seed": TRAIN_SEED,
        "epochs": EPOCHS,
        "allow_kaggle_submit": False,
        "pin0_sha": PIN0_SHA,
        "elapsed_s": time.perf_counter() - t0,
        "device": str(device),
        "codex_preimpl_thread": "01a21c97-e1a7-7183-9153-aab09a78a082",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: summary[k] for k in summary if k != "rows"}, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
