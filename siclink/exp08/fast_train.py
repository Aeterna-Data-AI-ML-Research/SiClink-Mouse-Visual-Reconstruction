"""Ultra-fast Forward-V1_v2 MPS trainer: prototypes on-device, full-gallery InfoNCE."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from siclink.exp08.forward_v1_v2 import ForwardV1V2, build_glyph13, extract_fine_cube
from siclink.exp08.session_rg import rank_gauss_apply, rank_gauss_block_own, rank_gauss_fit
from siclink.models.v1_forward import ledoit_wolf_precision
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False

T_BINS = 40  # 20–220 ms @ 5 ms → bins 4..44
FINE_T0, FINE_T1 = 4, 44


def extract_cube40(block):
    fine = extract_fine_cube(block, fine_ms=5, fine_t0=FINE_T0, fine_t1=FINE_T1)
    assert fine.shape[-1] == T_BINS, fine.shape
    return fine


def fit_unit_whitener(Y_ut: np.ndarray, gids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Y (N,U,T) → grand (U,T), W_u (U,U) from LW on time-averaged within-glyph residuals."""
    Y = np.asarray(Y_ut, np.float64)
    grand = Y.mean(0)
    Yc = Y - grand[None]
    rates = Yc.mean(-1)
    resid = []
    for g in np.unique(gids):
        idx = np.where(gids == g)[0]
        if len(idx) < 2:
            continue
        a = rates[idx]
        resid.append(a - a.mean(0, keepdims=True))
    R = np.concatenate(resid, 0) if resid else rates[: min(200, len(rates))]
    if len(R) > 30000:
        R = R[np.random.default_rng(0).choice(len(R), 30000, replace=False)]
    try:
        prec = ledoit_wolf_precision(R)
    except np.linalg.LinAlgError:
        # full-bank / rank-deficient → ridge precision
        cov = np.cov(R, rowvar=False) + 1e-3 * np.eye(R.shape[1])
        prec = np.linalg.pinv(cov)
    evals, evecs = np.linalg.eigh(0.5 * (prec + prec.T))
    evals = np.clip(evals, 1e-8, None)
    W = (evecs * np.sqrt(evals)[None, :]) @ evecs.T
    return grand.astype(np.float32), W.astype(np.float32)


def apply_whiten(Y_ut: np.ndarray, grand: np.ndarray, W: np.ndarray) -> np.ndarray:
    Yc = Y_ut - grand[None]
    # (N,T,U) @ W.T
    out = np.einsum("ntu,uv->ntv", np.transpose(Yc, (0, 2, 1)), W.T, optimize=True)
    return np.transpose(out, (0, 2, 1)).astype(np.float32)


def build_prototypes_for_fold(
    foldp,
    mouse: str,
    seen: np.ndarray,
    train_sess: list[str],
    *,
    use_train_fit: bool = True,
) -> dict:
    """CPU precompute: RG fits, whiteners, P_sess (C,S,U,T), P_all_norm (C, U*T), stability.

    use_train_fit=True (CV): only train_fit members → excludes Val-S3 held-out repeats.
    use_train_fit=False (full-bank refit): all labeled trials in train_sess.
    """
    g2i = {int(g): i for i, g in enumerate(seen)}
    C = len(seen)
    U = foldp["blocks"][f"{mouse}/{train_sess[0]}"].n_units
    n_sess = len(train_sess)
    n_rep = 4
    raw = np.full((C, n_sess, n_rep, U, T_BINS), np.nan, np.float32)
    sess_rows = {s: [] for s in train_sess}
    by_g: dict[tuple[int, int], list] = {}

    cubes = {}
    for block in foldp["blocks"].values():
        if block.mouse != mouse or block.session not in train_sess or block.targets is None:
            continue
        cubes[block.session] = extract_cube40(block)
        sess_rows[block.session].append(cubes[block.session].reshape(len(cubes[block.session]), -1))

    if use_train_fit and foldp.get("train_fit"):
        for it in foldp["train_fit"]:
            if it["mouse"] != mouse or it["session"] not in train_sess:
                continue
            gi = g2i.get(int(it["target"]))
            if gi is None:
                continue
            si = train_sess.index(it["session"])
            cube = cubes[it["session"]]
            for r, m in enumerate(it["members"][:n_rep]):
                by_g.setdefault((gi, si), []).append(cube[m.sample_index])
    else:
        for block in foldp["blocks"].values():
            if block.mouse != mouse or block.session not in train_sess or block.targets is None:
                continue
            si = train_sess.index(block.session)
            cube = cubes[block.session]
            for i, tgt in enumerate(block.targets.astype(np.int64)):
                gi = g2i.get(int(tgt))
                if gi is None:
                    continue
                by_g.setdefault((gi, si), []).append(cube[i])

    for (gi, si), reps in by_g.items():
        for r, row in enumerate(reps[:n_rep]):
            raw[gi, si, r] = row

    for c in range(C):
        for si in range(n_sess):
            good = [raw[c, si, r] for r in range(n_rep) if not np.isnan(raw[c, si, r]).any()]
            for r in range(n_rep):
                if np.isnan(raw[c, si, r]).any():
                    raw[c, si, r] = good[0] if good else 0.0

    rg_fits, whiteners = {}, {}
    P_sess = np.zeros((C, n_sess, U, T_BINS), np.float32)
    for si, s in enumerate(train_sess):
        mat = np.concatenate(sess_rows[s], 0) if sess_rows[s] else raw[:, si].reshape(-1, U * T_BINS)
        rg_fits[s] = rank_gauss_fit(mat)
        flat = raw[:, si].reshape(-1, U * T_BINS)
        rg = rank_gauss_apply(flat, rg_fits[s]).reshape(C, n_rep, U, T_BINS)
        gids = np.repeat(seen, n_rep)
        grand, W = fit_unit_whitener(rg.reshape(-1, U, T_BINS), gids)
        whiteners[s] = {"grand": grand, "W": W}
        whit = apply_whiten(rg.reshape(-1, U, T_BINS), grand, W).reshape(C, n_rep, U, T_BINS)
        P_sess[:, si] = whit.mean(1)  # mean over repeats

    P_all = P_sess.mean(1)  # C,U,T
    flat = P_all.reshape(C, -1)
    P_all_norm = flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-8)

    # Cross-session unit-bin stability: mean pairwise cosine of session prototypes per (u,t)
    # P_sess (C,S,U,T) → for each (u,t), correlate across sessions via mean over glyphs
    stab = np.ones((U, T_BINS), np.float32)
    if n_sess >= 2:
        # per (u,t): cosine between session-mean vectors over glyphs
        scores = []
        for si in range(n_sess):
            for sj in range(si + 1, n_sess):
                a = P_sess[:, si]  # C,U,T
                b = P_sess[:, sj]
                # cosine over glyph axis for each u,t
                num = (a * b).sum(0)  # U,T
                den = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0) + 1e-8
                scores.append(num / den)
        stab = np.clip(np.mean(scores, 0), 0.05, 1.0).astype(np.float32)

    return {
        "U": U,
        "C": C,
        "n_sess": n_sess,
        "train_sess": train_sess,
        "rg_fits": rg_fits,
        "whiteners": whiteners,
        "P_sess": P_sess,
        "P_all": P_all,
        "P_all_norm": P_all_norm.astype(np.float32),
        "stability": stab,
        "seen": seen,
    }


def train_fast_v2(
    X_glyph_mps: torch.Tensor,
    P_sess_mps: torch.Tensor,
    P_all_norm_mps: torch.Tensor,
    *,
    n_units: int,
    n_sess: int,
    n_epochs: int = 45,
    bs: int = 64,
    lr: float = 3e-3,
    device: torch.device,
    log_every: int = 5,
    seed: int = 0,
) -> tuple[ForwardV1V2, list[float], dict]:
    """Returns model, losses, speed_meta. Asserts ep005 wall < 25s and params>=1.1M."""
    torch.manual_seed(seed)
    C = X_glyph_mps.shape[0]
    model = ForwardV1V2(n_units=n_units, n_sess=n_sess, t_bins=T_BINS, width=64).to(device)
    nparam = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert nparam >= 1_100_000, nparam
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)
    sess_ids = torch.arange(n_sess, device=device)
    # Prefer larger microbatch on MPS for occupancy (still full-gallery CE).
    if device.type == "mps" and bs < 128 and C >= 128:
        bs = 128
    # MPS warmup (exclude from ep005 budget)
    model.train()
    with torch.no_grad():
        _ = model.encode_base(X_glyph_mps[: min(bs, C)])
    if device.type == "mps":
        torch.mps.synchronize()
    losses = []
    t_train0 = time.perf_counter()
    t_ep5 = None
    for ep in range(1, n_epochs + 1):
        model.train()
        order = torch.randperm(C, device=device)
        tot_t = torch.zeros((), device=device)
        n = 0
        t_ep = time.perf_counter()
        for s in range(0, C, bs):
            idx = order[s : s + bs]
            B = idx.numel()
            xb = X_glyph_mps[idx]
            h = model.encode_base(xb)  # B,U,T
            gain = model.sess_g(sess_ids).view(1, n_sess, n_units, 1)
            bias = model.sess_b(sess_ids).view(1, n_sess, n_units, 1)
            yhat = h[:, None, :, :] * gain + bias  # B,S,U,T
            tgt = P_sess_mps[idx]
            loss_h = F.smooth_l1_loss(yhat, tgt)
            z = F.normalize(yhat.mean(1).reshape(B, -1), dim=-1)
            logits = (z @ P_all_norm_mps.T) / 0.07  # B,C full-gallery InfoNCE
            loss_nce = F.cross_entropy(logits, idx)
            loss = loss_h + 0.25 * loss_nce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_t = tot_t + loss.detach() * B  # stay on-device — no per-step .item() sync
            n += B
        sched.step()
        # one sync per epoch for logging
        if device.type == "mps":
            torch.mps.synchronize()
        losses.append(float(tot_t.item()) / max(n, 1))
        ep_sec = time.perf_counter() - t_ep
        if ep == 1 or ep % log_every == 0 or ep == n_epochs:
            print(
                f"    ep{ep:03d} loss={losses[-1]:.5f} epoch_sec={ep_sec:.2f} "
                f"elapsed={time.perf_counter()-t_train0:.1f}s bs={bs}",
                flush=True,
            )
        if ep == 5:
            t_ep5 = time.perf_counter() - t_train0
            assert t_ep5 < 25.0, f"ep005 wall {t_ep5:.1f}s >= 25s — too slow"
            assert ep_sec <= 5.0 or t_ep5 / 5 <= 5.0, f"sec/ep too high: last={ep_sec:.2f}"
    assert losses[-1] < losses[0], "loss did not decrease"
    meta = {
        "nparam": nparam,
        "bs": bs,
        "ep005_wall_sec": float(t_ep5) if t_ep5 is not None else None,
        "sec_per_ep_mean": float((time.perf_counter() - t_train0) / n_epochs),
        "train_wall_sec": float(time.perf_counter() - t_train0),
    }
    return model, losses, meta


@torch.no_grad()
def encode_bank(model: ForwardV1V2, X_glyph_mps: torch.Tensor, bs: int = 64) -> np.ndarray:
    model.eval()
    C = X_glyph_mps.shape[0]
    outs = []
    for s in range(0, C, bs):
        h = model.encode_base(X_glyph_mps[s : s + bs])
        preds = [
            model.apply_session(h, torch.full((h.shape[0],), si, device=h.device, dtype=torch.long))
            for si in range(model.n_sess)
        ]
        outs.append(torch.stack(preds, 0).mean(0).cpu().numpy())
    return np.concatenate(outs, 0).astype(np.float32)  # C,U,T
